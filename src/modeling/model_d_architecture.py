"""
model_d_architecture.py
=======================
Extends the validated One Health Heterogeneous Graph Transformer (HGT) for Model D:
- Supports arbitrary ADM1 input dimensionality (20 for baseline/D1, 22 for D2, 25 for D3/D5/D6).
- Preserves exact validated HGT message passing, LayerNorm, GRU temporal recurrence, and skip connections.
- Implements Focal Loss with logits (gamma=2, alpha/pos_weight tuning).
- Provides comprehensive metric calculations, calibration models (Platt and Isotonic), and decision optimization.
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. HETERO RELATION ATTENTION & HGT BLOCK (VALIDATED ARCHITECTURE)
# ==============================================================================

class HeteroRelationAttention(nn.Module):
    """Type-specific multi-head attention over a directed relation r = (src_type, rel_name, dst_type)."""
    def __init__(self, in_dim_src, in_dim_dst, out_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.out_dim = out_dim
        self.d_k = out_dim // num_heads

        self.w_q = nn.Linear(in_dim_dst, out_dim, bias=False)
        self.w_k = nn.Linear(in_dim_src, out_dim, bias=False)
        self.w_v = nn.Linear(in_dim_src, out_dim, bias=False)
        self.w_o = nn.Linear(out_dim, out_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h_src, h_dst, edge_index):
        src_idx = edge_index[0]
        dst_idx = edge_index[1]

        E = edge_index.shape[1]
        N_dst = h_dst.shape[0]

        if E == 0:
            return torch.zeros(N_dst, self.out_dim, device=h_dst.device)

        q = self.w_q(h_dst)
        k = self.w_k(h_src)
        v = self.w_v(h_src)

        q_heads = q.view(-1, self.num_heads, self.d_k)
        k_heads = k.view(-1, self.num_heads, self.d_k)
        v_heads = v.view(-1, self.num_heads, self.d_k)

        q_edge = q_heads[dst_idx]
        k_edge = k_heads[src_idx]
        v_edge = v_heads[src_idx]

        scores = (q_edge * k_edge).sum(dim=-1) / math.sqrt(self.d_k)

        max_scores = torch.full((N_dst, self.num_heads), -1e9, device=h_dst.device)
        max_scores.scatter_reduce_(0, dst_idx.unsqueeze(1).expand(-1, self.num_heads), scores, reduce='amax', include_self=False)
        scores_exp = torch.exp(scores - max_scores[dst_idx])

        sum_exp = torch.zeros(N_dst, self.num_heads, device=h_dst.device)
        sum_exp.scatter_add_(0, dst_idx.unsqueeze(1).expand(-1, self.num_heads), scores_exp)

        attn_weights = scores_exp / (sum_exp[dst_idx] + 1e-8)
        attn_weights = self.dropout(attn_weights)

        msg = attn_weights.unsqueeze(-1) * v_edge
        msg = msg.view(E, self.out_dim)

        out = torch.zeros(N_dst, self.out_dim, device=h_dst.device)
        out.scatter_add_(0, dst_idx.unsqueeze(1).expand(-1, self.out_dim), msg)
        out = self.w_o(out)
        return out


class HGTBlock(nn.Module):
    """Heterogeneous Graph Transformer block with intra-snapshot message passing."""
    def __init__(self, hidden_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.attn_adm1_to_ctry = HeteroRelationAttention(hidden_dim, hidden_dim, hidden_dim, num_heads, dropout)
        self.attn_ctry_to_adm1 = HeteroRelationAttention(hidden_dim, hidden_dim, hidden_dim, num_heads, dropout)

        self.norm_adm1 = nn.LayerNorm(hidden_dim)
        self.norm_ctry = nn.LayerNorm(hidden_dim)

        self.ffn_adm1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        self.ffn_ctry = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        self.norm_ffn_adm1 = nn.LayerNorm(hidden_dim)
        self.norm_ffn_ctry = nn.LayerNorm(hidden_dim)

    def forward(self, h_adm1, h_ctry, edge_adm1_to_ctry, edge_ctry_to_adm1):
        msg_ctry = self.attn_adm1_to_ctry(h_adm1, h_ctry, edge_adm1_to_ctry)
        msg_adm1 = self.attn_ctry_to_adm1(h_ctry, h_adm1, edge_ctry_to_adm1)

        h_ctry_mid = self.norm_ctry(h_ctry + msg_ctry)
        h_adm1_mid = self.norm_adm1(h_adm1 + msg_adm1)

        h_ctry_out = self.norm_ffn_ctry(h_ctry_mid + self.ffn_ctry(h_ctry_mid))
        h_adm1_out = self.norm_ffn_adm1(h_adm1_mid + self.ffn_adm1(h_adm1_mid))

        return h_adm1_out, h_ctry_out


# ==============================================================================
# 2. DYNAMIC HGT MODEL (PARAMETERIZABLE ADM1 INPUT DIMENSION)
# ==============================================================================

class DynamicHGTModel(nn.Module):
    """
    Dynamic Heterogeneous Graph Transformer for chronological outbreak forecasting.
    Includes:
    - Type-specific node projections (adm1_in_dim configurable for D1=20, D2=22, D3=25)
    - Heterogeneous cross-attention across ADM1 <-> Country
    - Temporal GRU recurrent transition
    - Direct residual skip from input encoder to prediction head
    - ADM1 binary classification head
    """
    def __init__(self, adm1_in_dim=20, ctry_in_dim=3, hidden_dim=32, num_heads=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.adm1_in_dim = adm1_in_dim
        self.ctry_in_dim = ctry_in_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.adm1_encoder = nn.Sequential(
            nn.Linear(adm1_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.ctry_encoder = nn.Sequential(
            nn.Linear(ctry_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.layers = nn.ModuleList([
            HGTBlock(hidden_dim, num_heads=num_heads, dropout=dropout)
            for _ in range(num_layers)
        ])

        self.temporal_adm1 = nn.GRUCell(hidden_dim, hidden_dim)
        self.temporal_ctry = nn.GRUCell(hidden_dim, hidden_dim)

        # Prediction head: structural graph representation (32) + local encoder (32) = 64
        self.pred_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, snapshots, initial_states=None):
        all_adm1_logits = []

        state_adm1 = initial_states[0] if initial_states is not None else None
        state_ctry = initial_states[1] if initial_states is not None else None

        for snap in snapshots:
            x_adm1 = snap["x_adm1"]
            x_ctry = snap["x_country"]
            edge_belongs = snap["edge_index_adm1_belongs_to_country"]
            edge_contains = snap["edge_index_country_contains_adm1"]

            h_adm1_raw = self.adm1_encoder(x_adm1)
            h_ctry_raw = self.ctry_encoder(x_ctry)

            if state_adm1 is not None:
                h_adm1 = self.temporal_adm1(h_adm1_raw, state_adm1)
                h_ctry = self.temporal_ctry(h_ctry_raw, state_ctry)
            else:
                h_adm1 = h_adm1_raw
                h_ctry = h_ctry_raw

            for layer in self.layers:
                h_adm1, h_ctry = layer(h_adm1, h_ctry, edge_belongs, edge_contains)

            state_adm1 = h_adm1
            state_ctry = h_ctry

            combined = torch.cat([h_adm1, h_adm1_raw], dim=-1)
            logits_adm1 = self.pred_head(combined)
            all_adm1_logits.append(logits_adm1)

        return all_adm1_logits, (state_adm1, state_ctry)


# ==============================================================================
# 3. FOCAL LOSS WITH LOGITS (D1)
# ==============================================================================

class FocalLossWithLogits(nn.Module):
    """
    Binary Focal Loss computed directly from unnormalized logits.
    
    Formula:
    p = sigmoid(logits)
    p_t = p if y == 1 else (1 - p)
    FL(p_t) = - alpha_t * (1 - p_t)^gamma * log(p_t)
    
    Modes:
    1. 'alpha_balanced': alpha in (0, 1).
       Positive loss weighted by alpha, negative loss weighted by (1 - alpha).
    2. 'pos_weighted': pos_weight >= 1.0.
       Positive loss weighted by pos_weight, negative loss weighted by 1.0.
    """
    def __init__(self, gamma=2.0, alpha=None, pos_weight=None, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.pos_weight = pos_weight
        self.reduction = reduction

    def forward(self, logits, targets):
        p = torch.sigmoid(logits)
        eps = 1e-8
        p = torch.clamp(p, min=eps, max=1.0 - eps)

        bce_pos = -torch.log(p)
        bce_neg = -torch.log(1.0 - p)

        focal_pos = torch.pow(1.0 - p, self.gamma) * bce_pos
        focal_neg = torch.pow(p, self.gamma) * bce_neg

        if self.alpha is not None:
            loss = self.alpha * targets * focal_pos + (1.0 - self.alpha) * (1.0 - targets) * focal_neg
        elif self.pos_weight is not None:
            loss = self.pos_weight * targets * focal_pos + (1.0 - targets) * focal_neg
        else:
            loss = targets * focal_pos + (1.0 - targets) * focal_neg

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


# ==============================================================================
# 4. COMPREHENSIVE METRICS & CALIBRATION UTILITIES
# ==============================================================================

def compute_metrics(y_true, y_prob, threshold=0.5):
    """Computes full classification and ranking metrics."""
    y_pred = [1 if p >= threshold else 0 for p in y_prob]
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    total = len(y_true)

    acc = (tp + tn) / total if total > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    f2 = (5 * prec * rec) / (4 * prec + rec) if (4 * prec + rec) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    youden_j = rec + spec - 1.0

    num_pos = sum(y_true)
    num_neg = total - num_pos

    if num_pos == 0 or num_neg == 0:
        roc_auc = 0.5
        pr_auc = 0.0
    else:
        pairs = sorted(zip(y_prob, y_true), key=lambda x: x[0], reverse=True)
        tps, fps = 0, 0
        roc_points = [(0.0, 0.0)]
        for prob, yt in pairs:
            if yt == 1:
                tps += 1
            else:
                fps += 1
            roc_points.append((fps / num_neg, tps / num_pos))

        roc_auc = 0.0
        for i in range(1, len(roc_points)):
            x_prev, y_prev = roc_points[i-1]
            x_curr, y_curr = roc_points[i]
            roc_auc += (x_curr - x_prev) * (y_prev + y_curr) / 2.0

        tps, fps = 0, 0
        pr_points = [(0.0, 1.0)]
        for prob, yt in pairs:
            if yt == 1:
                tps += 1
            else:
                fps += 1
            pr_points.append((tps / num_pos, tps / (tps + fps)))

        pr_auc = 0.0
        for i in range(1, len(pr_points)):
            r_prev, p_prev = pr_points[i-1]
            r_curr, p_curr = pr_points[i]
            pr_auc += (r_curr - r_prev) * (p_prev + p_curr) / 2.0

    brier = np.mean((np.array(y_prob) - np.array(y_true)) ** 2)
    ece = compute_ece(y_true, y_prob, n_bins=10)

    return {
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "Specificity": spec,
        "F1": f1,
        "F2": f2,
        "Youden_J": youden_j,
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc,
        "Brier": brier,
        "ECE": ece,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn
    }


def compute_ece(y_true, y_prob, n_bins=10):
    """Expected Calibration Error."""
    y_true = np.array(y_true, dtype=float)
    y_prob = np.array(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    N = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i+1])
        if i == n_bins - 1:
            mask = mask | (y_prob == bins[i+1])
        n_b = np.sum(mask)
        if n_b > 0:
            acc_b = np.mean(y_true[mask])
            conf_b = np.mean(y_prob[mask])
            ece += (n_b / N) * np.abs(acc_b - conf_b)
    return float(ece)


# ==============================================================================
# 5. POST-HOC CALIBRATORS (PLATT & ISOTONIC)
# ==============================================================================

class PlattCalibrator:
    """Platt scaling (logistic sigmoid regression over logits)."""
    def __init__(self):
        self.a = 1.0
        self.b = 0.0

    def fit(self, logits, targets, lr=0.01, max_iter=500):
        z = torch.tensor(logits, dtype=torch.float32)
        y = torch.tensor(targets, dtype=torch.float32)
        a = nn.Parameter(torch.tensor(1.0))
        b = nn.Parameter(torch.tensor(0.0))
        optimizer = torch.optim.LBFGS([a, b], lr=lr, max_iter=max_iter)

        def closure():
            optimizer.zero_grad()
            scaled_z = a * z + b
            loss = F.binary_cross_entropy_with_logits(scaled_z, y)
            loss.backward()
            return loss

        optimizer.step(closure)
        self.a = float(a.detach().item())
        self.b = float(b.detach().item())

    def predict_proba(self, logits):
        scaled = self.a * np.array(logits) + self.b
        return 1.0 / (1.0 + np.exp(-np.clip(scaled, -30, 30)))


class IsotonicCalibrator:
    """Pool Adjacent Violators Algorithm (PAVA) for isotonic probability calibration."""
    def __init__(self):
        self.x_vals = None
        self.y_vals = None

    def fit(self, probs, targets):
        pairs = sorted(zip(probs, targets), key=lambda x: x[0])
        x = [p[0] for p in pairs]
        y = [float(p[1]) for p in pairs]
        
        # PAVA block representation: (sum_y, count, x_min, x_max)
        blocks = []
        for xi, yi in zip(x, y):
            blocks.append([yi, 1, xi, xi])
            while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) >= (blocks[-1][0] / blocks[-1][1]):
                b2 = blocks.pop()
                b1 = blocks.pop()
                blocks.append([b1[0] + b2[0], b1[1] + b2[1], b1[2], b2[3]])

        self.x_vals = []
        self.y_vals = []
        for b in blocks:
            self.x_vals.append(b[2])
            self.x_vals.append(b[3])
            val = b[0] / b[1]
            self.y_vals.append(val)
            self.y_vals.append(val)

    def predict_proba(self, probs):
        if self.x_vals is None:
            return np.array(probs)
        return np.interp(probs, self.x_vals, self.y_vals, left=0.0, right=1.0)
