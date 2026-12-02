"""
src/serving/model_d_postprocessor.py

Model D Production Serving & Post-Processing Module:
1. Frozen Country Calibration Parameters (IN:0.34, VN:0.35, USA:0.46, NL:0.45).
2. Piecewise Linear Normalization to [0.00..1.00] with Universal 0.50 Decision Boundary.
3. Categorical Risk Tier Assignment (LOW, MODERATE, HIGH, CRITICAL).
4. Causal 2-Week Momentum Gating (Optional High-Specificity Surveillance Filter).
5. Deterministic Operational Mode Evaluator (Strict 1w, Mode B.2, Mode C.1, Mode C.2, Mode D).
"""

from typing import Dict, List, Tuple, Union, Optional
import numpy as np
import pandas as pd
try:
    from sklearn.metrics import (
        precision_score, recall_score, f1_score,
        roc_auc_score, average_precision_score, confusion_matrix
    )
except ImportError:
    precision_score = recall_score = f1_score = None
    roc_auc_score = average_precision_score = confusion_matrix = None

# Standard Frozen Country Thresholds
DEFAULT_COUNTRY_THRESHOLDS: Dict[str, float] = {
    "IN": 0.3400,
    "VN": 0.3500,
    "USA": 0.4600,
    "NL": 0.4500,
}

# Fine-Tuned Thresholds for Rolling 3-Week Window (Mode B.2)
MODE_B2_THRESHOLDS: Dict[str, float] = {
    "IN": 0.3400,
    "VN": 0.3500,
    "USA": 0.4720,
    "NL": 0.4700,
}

# Empirical Domain Bounds from 5-Seed Control A Ensemble (Snapshots 260..343)
COUNTRY_EMPIRICAL_BOUNDS: Dict[str, Dict[str, float]] = {
    "IN": {"p_min": 0.1827, "p_max": 0.4457},
    "USA": {"p_min": 0.1991, "p_max": 0.5140},
    "VN": {"p_min": 0.1889, "p_max": 0.4806},
    "NL": {"p_min": 0.2406, "p_max": 0.5128},
}

# Standard 4-Tier Public Health Risk Categories
RISK_TIERS: List[Tuple[float, float, str]] = [
    (0.00, 0.30, "LOW"),
    (0.30, 0.50, "MODERATE"),
    (0.50, 0.75, "HIGH"),
    (0.75, 1.0001, "CRITICAL"),
]


class ModelDPostProcessor:
    """
    Standardized, zero-leakage post-processor for Model D avian influenza forecasting.
    """

    def __init__(
        self,
        country_thresholds: Optional[Dict[str, float]] = None,
        country_bounds: Optional[Dict[str, Dict[str, float]]] = None,
        momentum_delta: float = 0.005,
    ):
        self.thresholds = country_thresholds or DEFAULT_COUNTRY_THRESHOLDS.copy()
        self.bounds = country_bounds or COUNTRY_EMPIRICAL_BOUNDS.copy()
        self.momentum_delta = momentum_delta

    def get_country_threshold(self, country: str) -> float:
        """Returns the calibrated decision threshold for the specified country."""
        c = country.upper()
        if c in ["IND", "INDIA"]:
            c = "IN"
        elif c in ["VNM", "VIETNAM"]:
            c = "VN"
        elif c in ["US", "UNITED STATES"]:
            c = "USA"
        elif c in ["NLD", "NETHERLANDS"]:
            c = "NL"
        return self.thresholds.get(c, 0.4500)

    def normalize_probability(
        self,
        prob_raw: Union[float, np.ndarray, pd.Series],
        country: Union[str, List[str], pd.Series],
    ) -> Union[float, np.ndarray, pd.Series]:
        """
        Piecewise linear remapping of raw probabilities into [0.00..1.00]:
        - [p_min, tau_c] maps to [0.00, 0.50]
        - (tau_c, p_max] maps to (0.50, 1.00]
        
        Guarantees:
        1. Universal decision boundary is exactly 0.500 across all countries.
        2. Invariance: (prob_raw >= tau_c) <=> (prob_norm >= 0.500) with 0 mismatches.
        3. Strict monotonic order preservation within each country.
        """
        is_scalar = np.isscalar(prob_raw)
        p_arr = np.atleast_1d(np.asarray(prob_raw, dtype=np.float64))

        if isinstance(country, str):
            c_arr = np.full_like(p_arr, country, dtype=object)
        else:
            c_arr = np.asarray(country, dtype=object)

        p_norm = np.zeros_like(p_arr, dtype=np.float64)

        for c_key in ["IN", "USA", "VN", "NL"]:
            mask = (c_arr == c_key) | (c_arr == c_key.lower())
            if not np.any(mask):
                # Check alternative aliases
                alias_map = {
                    "IN": ["IND", "India", "india"],
                    "USA": ["US", "United States", "usa"],
                    "VN": ["VNM", "Vietnam", "vietnam"],
                    "NL": ["NLD", "Netherlands", "netherlands"],
                }
                for a in alias_map.get(c_key, []):
                    mask = mask | (c_arr == a)
                if not np.any(mask):
                    continue

            tau = self.get_country_threshold(c_key)
            b = self.bounds.get(c_key, {"p_min": 0.18, "p_max": 0.52})
            p_min = b["p_min"]
            p_max = b["p_max"]

            p_sub = p_arr[mask]
            scaled = np.zeros_like(p_sub)

            below_eq = p_sub <= tau
            above = ~below_eq

            denom_low = max(1e-6, tau - p_min)
            scaled[below_eq] = 0.50 * (p_sub[below_eq] - p_min) / denom_low

            denom_high = max(1e-6, p_max - tau)
            scaled[above] = 0.50 + 0.50 * (p_sub[above] - tau) / denom_high

            p_norm[mask] = np.clip(scaled, 0.0, 1.0)

        if is_scalar:
            return float(p_norm[0])
        return p_norm

    @staticmethod
    def assign_risk_tier(
        prob_norm: Union[float, np.ndarray, pd.Series]
    ) -> Union[str, np.ndarray, List[str]]:
        """
        Categorizes normalized risk score into standard operational tiers:
        - LOW: [0.00, 0.30)
        - MODERATE: [0.30, 0.50)
        - HIGH: [0.50, 0.75)
        - CRITICAL: [0.75, 1.00]
        """
        is_scalar = np.isscalar(prob_norm)
        pn = np.atleast_1d(np.asarray(prob_norm, dtype=np.float64))

        tiers = np.full(pn.shape, "LOW", dtype=object)
        tiers[(pn >= 0.30) & (pn < 0.50)] = "MODERATE"
        tiers[(pn >= 0.50) & (pn < 0.75)] = "HIGH"
        tiers[pn >= 0.75] = "CRITICAL"

        if is_scalar:
            return str(tiers[0])
        return tiers

    def apply_momentum_gate(
        self,
        prob_t: np.ndarray,
        prob_t_minus_1: Optional[np.ndarray],
        country: Union[str, np.ndarray, List[str]],
        delta: Optional[float] = None,
    ) -> np.ndarray:
        """
        Causal 2-Week Momentum Gate for high-specificity alerting:
        Alert triggers if:
        1. Current risk clears baseline: prob_t >= tau_c
        2. AND confirmed local persistence: max(prob_t, prob_{t-1}) >= tau_c + delta
        
        Zero future leakage: only consumes t and t-1.
        """
        d = self.momentum_delta if delta is None else delta
        p_t = np.asarray(prob_t, dtype=np.float64)

        if prob_t_minus_1 is None:
            p_prev = p_t
        else:
            p_prev = np.asarray(prob_t_minus_1, dtype=np.float64)

        if isinstance(country, str):
            c_arr = np.full_like(p_t, country, dtype=object)
        else:
            c_arr = np.asarray(country, dtype=object)

        alerts = np.zeros_like(p_t, dtype=np.int32)
        for c_key in ["IN", "USA", "VN", "NL"]:
            mask = (c_arr == c_key) | (c_arr == c_key.lower())
            if not np.any(mask):
                continue
            tau = self.get_country_threshold(c_key)
            c_alert = (p_t[mask] >= tau) & (np.maximum(p_t[mask], p_prev[mask]) >= (tau + d))
            alerts[mask] = c_alert.astype(np.int32)

        return alerts

    def process_dataframe(
        self,
        df: pd.DataFrame,
        prob_col: str = "prob_raw",
        country_col: str = "country",
        region_col: str = "region_id",
        time_col: str = "snapshot_idx",
    ) -> pd.DataFrame:
        """
        Enriches a raw prediction DataFrame with:
        - country_threshold
        - prob_norm_0_1
        - alert_flag_standard (prob_norm_0_1 >= 0.50)
        - alert_flag_momentum_gated
        - risk_tier (LOW / MODERATE / HIGH / CRITICAL)
        """
        out_df = df.copy()

        # 1. Country Threshold
        out_df["country_threshold"] = out_df[country_col].apply(self.get_country_threshold)

        # 2. Normalized Probability [0..1]
        out_df["prob_norm_0_1"] = self.normalize_probability(
            out_df[prob_col].values, out_df[country_col].values
        )

        # 3. Standard Alert Flag (Decision Boundary 0.50)
        out_df["alert_flag_standard"] = (out_df["prob_norm_0_1"] >= 0.50).astype(int)

        # 4. Causal Momentum Gated Alert Flag
        out_df = out_df.sort_values([region_col, time_col]).reset_index(drop=True)
        out_df["prob_t_prev"] = out_df.groupby(region_col)[prob_col].shift(1).fillna(out_df[prob_col])

        out_df["alert_flag_momentum_gated"] = self.apply_momentum_gate(
            prob_t=out_df[prob_col].values,
            prob_t_minus_1=out_df["prob_t_prev"].values,
            country=out_df[country_col].values,
            delta=self.momentum_delta,
        )
        out_df = out_df.drop(columns=["prob_t_prev"])

        # 5. Risk Tier Assignment
        out_df["risk_tier"] = self.assign_risk_tier(out_df["prob_norm_0_1"].values)

        return out_df

    # ==========================================================================
    # Operational Evaluation Engine
    # ==========================================================================

    @staticmethod
    def evaluate_strict(y_mat: np.ndarray, pred_mat: np.ndarray) -> Dict[str, float]:
        """Strict 1-week point matching."""
        y_f = y_mat.flatten()
        p_f = pred_mat.flatten()
        tn, fp, fn, tp = confusion_matrix(y_f, p_f, labels=[0, 1]).ravel()
        prec = precision_score(y_f, p_f, zero_division=0)
        rec = recall_score(y_f, p_f, zero_division=0)
        f1 = f1_score(y_f, p_f, zero_division=0)
        return {
            "Precision_Pct": round(float(prec) * 100, 2),
            "Recall_Pct": round(float(rec) * 100, 2),
            "F1": round(float(f1), 4),
            "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
        }

    @staticmethod
    def evaluate_rolling_window(
        y_mat: np.ndarray,
        p_mat: np.ndarray,
        taus: Dict[str, float],
        node_ctry_iso: List[str],
        window: int = 3,
    ) -> Dict[str, float]:
        """Mode B: Forward rolling window aggregation [t, t+window-1]."""
        T, N = y_mat.shape
        T_roll = T - window + 1
        y_roll = np.zeros((T_roll, N), dtype=int)
        p_roll = np.zeros((T_roll, N), dtype=float)

        for t in range(T_roll):
            y_roll[t] = np.max(y_mat[t : t + window], axis=0)
            p_roll[t] = np.max(p_mat[t : t + window], axis=0)

        pred_roll = np.zeros((T_roll, N), dtype=int)
        for r in range(N):
            pred_roll[:, r] = (p_roll[:, r] >= taus[node_ctry_iso[r]]).astype(int)

        y_f = y_roll.flatten()
        p_f = pred_roll.flatten()
        tn, fp, fn, tp = confusion_matrix(y_f, p_f, labels=[0, 1]).ravel()
        prec = precision_score(y_f, p_f, zero_division=0)
        rec = recall_score(y_f, p_f, zero_division=0)
        f1 = f1_score(y_f, p_f, zero_division=0)
        pr_auc = average_precision_score(y_f, p_roll.flatten())
        roc_auc = roc_auc_score(y_f, p_roll.flatten())

        return {
            "Precision_Pct": round(float(prec) * 100, 2),
            "Recall_Pct": round(float(rec) * 100, 2),
            "F1": round(float(f1), 4),
            "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
            "PR_AUC": round(float(pr_auc), 4), "ROC_AUC": round(float(roc_auc), 4),
        }

    @staticmethod
    def evaluate_window_tolerance(
        y_mat: np.ndarray, pred_mat: np.ndarray, window: int = 1
    ) -> Dict[str, float]:
        """Mode C: Bidirectional reporting tolerance [t-window, t+window]."""
        T, N = y_mat.shape
        total_alerts = int(np.sum(pred_mat))
        tp_alerts = 0

        for t in range(T):
            w_min = max(0, t - window)
            w_max = min(T, t + window + 1)
            sub_y = y_mat[w_min:w_max]
            has_outbreak = (np.sum(sub_y, axis=0) > 0).astype(int)
            tp_alerts += int(np.sum(pred_mat[t] * has_outbreak))

        fp_alerts = total_alerts - tp_alerts

        total_outbreaks = int(np.sum(y_mat))
        tp_outbreaks = 0

        for t in range(T):
            w_min = max(0, t - window)
            w_max = min(T, t + window + 1)
            sub_p = pred_mat[w_min:w_max]
            has_alert = (np.sum(sub_p, axis=0) > 0).astype(int)
            tp_outbreaks += int(np.sum(y_mat[t] * has_alert))

        fn_outbreaks = total_outbreaks - tp_outbreaks

        prec = (tp_alerts / total_alerts) if total_alerts > 0 else 0.0
        rec = (tp_outbreaks / total_outbreaks) if total_outbreaks > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        return {
            "Precision_Pct": round(float(prec) * 100, 2),
            "Recall_Pct": round(float(rec) * 100, 2),
            "F1": round(float(f1), 4),
            "TP": int(tp_alerts), "FP": int(fp_alerts), "FN": int(fn_outbreaks),
        }

    @staticmethod
    def evaluate_episode_detection(
        y_mat: np.ndarray, pred_mat: np.ndarray, max_gap: int = 1
    ) -> Dict[str, float]:
        """Mode D: Regional outbreak episode cluster detection."""
        T, N = y_mat.shape
        total_episodes = 0
        detected_episodes = 0
        lead_times = []

        total_alert_clusters = 0
        true_alert_clusters = 0

        for r in range(N):
            y_r = y_mat[:, r]
            p_r = pred_mat[:, r]

            # True episodes
            episodes = []
            in_ep = False
            ep_s, last_p = 0, 0
            for t in range(T):
                if y_r[t] == 1:
                    if not in_ep:
                        in_ep = True
                        ep_s = t
                    last_p = t
                else:
                    if in_ep and (t - last_p > max_gap):
                        episodes.append((ep_s, last_p))
                        in_ep = False
            if in_ep:
                episodes.append((ep_s, last_p))

            total_episodes += len(episodes)
            for s, e in episodes:
                w_s = max(0, s - 2)
                w_e = min(T, e + 2)
                if np.sum(p_r[w_s:w_e]) > 0:
                    detected_episodes += 1
                    alerts_in_win = np.where(p_r[w_s:w_e] == 1)[0] + w_s
                    lead_times.append(max(0, s - alerts_in_win[0]))

            # Alert clusters
            clusters = []
            in_cl = False
            cl_s, last_c = 0, 0
            for t in range(T):
                if p_r[t] == 1:
                    if not in_cl:
                        in_cl = True
                        cl_s = t
                    last_c = t
                else:
                    if in_cl and (t - last_c > max_gap):
                        clusters.append((cl_s, last_c))
                        in_cl = False
            if in_cl:
                clusters.append((cl_s, last_c))

            total_alert_clusters += len(clusters)
            for s, e in clusters:
                w_s = max(0, s - 1)
                w_e = min(T, e + 2)
                if np.sum(y_r[w_s:w_e]) > 0:
                    true_alert_clusters += 1

        prec = (true_alert_clusters / total_alert_clusters) if total_alert_clusters > 0 else 0.0
        rec = (detected_episodes / total_episodes) if total_episodes > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        mean_lead = np.mean(lead_times) if len(lead_times) > 0 else 0.0

    # ==========================================================================
    # Spatial Spillover & Biosecurity Advisory Engines
    # ==========================================================================

    @staticmethod
    def extract_spatial_adjacency(snapshots) -> Dict[int, List[int]]:
        """Extracts 1-hop spatial neighbor adjacency list from graph snapshots."""
        snap0 = snapshots[0]
        num_nodes = int(snap0["x_adm1"].shape[0])
        adj = {i: [] for i in range(num_nodes)}
        
        edge_key = "edge_index_adm1_spatial_adjacency"
        if edge_key in snap0:
            edge_index = snap0[edge_key]
            src = edge_index[0].numpy()
            dst = edge_index[1].numpy()
            for s, d in zip(src, dst):
                if d not in adj[s]:
                    adj[s].append(int(d))
        return adj

    @staticmethod
    def get_country_biosecurity_protocol(
        country: str,
        risk_tier: str,
        primary_driver: str,
        bordering_regions: Optional[List[str]] = None,
    ) -> Dict[str, str]:
        """
        Generates official regulatory biosecurity directives tailored by:
        1. Country jurisdiction (IN, VN, USA, NL)
        2. Risk tier (HIGH vs CRITICAL)
        3. Primary trigger modality (Outbreak Momentum, Weather/Cold, Wind, Host Density)
        4. 1-Hop Spatial Neighbor Spillover Watchlist
        """
        c = country.upper()
        if c in ["IND", "INDIA"]:
            c = "IN"
        elif c in ["VNM", "VIETNAM"]:
            c = "VN"
        elif c in ["US", "UNITED STATES"]:
            c = "USA"
        elif c in ["NLD", "NETHERLANDS"]:
            c = "NL"

        border_str = ", ".join(bordering_regions) if bordering_regions else "None immediately adjacent"

        if c == "IN":
            framework = "DAHD / NADCP National Action Plan for Avian Influenza"
            if risk_tier == "CRITICAL":
                containment = (
                    "Mandatory 1 km Infected Zone depopulation/culling order; 10 km Surveillance Zone containment; "
                    "immediate closure of all live-bird mandis and poultry weekly markets."
                )
            else:
                containment = (
                    "Heightened surveillance zone activation; restrict inter-district poultry transport; "
                    "intensify clinical inspections at commercial broiler/layer units."
                )
            if "temp" in primary_driver.lower() or "cold" in primary_driver.lower():
                environmental = "Seasonal winter cold snap protocol: enforce thermal insulation and dry litter maintenance in open-sided poultry sheds."
            else:
                environmental = "Wetland buffer surveillance: state forest department deployment for daily wild migratory waterfowl mortality patrols."
            spillover = f"Border checkpoints with {border_str}: inspect poultry transport trucks and spray disinfectant at state boundary crossings."

        elif c == "VN":
            framework = "DAH Circular 07/2016/TT-BNNPTNT & National H5N1 Prevention Plan"
            if risk_tier == "CRITICAL":
                containment = (
                    "Immediate commune-level live poultry market shutdown and Virkon-S disinfection; "
                    "emergency deployment of ring vaccination within 3 km of outbreak epicenter."
                )
            else:
                containment = (
                    "Commune veterinary staff mandatory twice-weekly flock audits; establish daily reporting for backyard duck holdings; "
                    "ban live-bird transfers without provincial veterinary health certificates."
                )
            if "poultry" in primary_driver.lower() or "density" in primary_driver.lower():
                environmental = "High duck/poultry co-habitation alert: strictly ban free-range duck grazing on harvested rice paddy fields."
            else:
                environmental = "Monsoon flooding/drainage biosecurity: elevate flock feeding platforms; disinfect surface water run-off."
            spillover = f"Inter-provincial boundary checkpoints with {border_str}: enforce poultry transport certification and vehicle disinfection."

        elif c == "USA":
            framework = "USDA APHIS Foreign Animal Disease Preparedness & Response (Red Book)"
            if risk_tier == "CRITICAL":
                containment = (
                    "Establish 10 km Control Area (3 km Infected Zone + 7 km Buffer Zone); mandatory EMRS movement permitting; "
                    "commercial flock standstill order within infected zone."
                )
            else:
                containment = (
                    "Targeted surveillance zone notification; mandatory 24-hr pre-movement PCR testing for commercial turkeys and layers; "
                    "heightened biosecurity audit of all NPIP-participating premises."
                )
            if "wind" in primary_driver.lower() or "pressure" in primary_driver.lower():
                environmental = "Aerosol risk advisory: activate negative-pressure air filtration; inspect barn exhaust baffles; eliminate outdoor flock access."
            else:
                environmental = "Flyway migration alert: enforce bird-proof netting over retention ponds; eliminate standing water accessible to wild waterfowl."
            spillover = f"Contiguous county coordination with {border_str}: alert state veterinarians and commercial poultry federations to cross-border risk."

        elif c == "NL":
            framework = "NVWA / Rijksoverheid Avian Influenza Directive & Ophokplicht Protocol"
            if risk_tier == "CRITICAL":
                containment = (
                    "Enact national/regional indoor confinement mandate (ophokplicht); 10 km restriction zone with 72-hour poultry transport freeze; "
                    "mandatory double-barrier bootwash and visitor logs at all commercial egg facilities."
                )
            else:
                containment = (
                    "Provincial biosecurity alert level 2: mandatory indoor housing for commercial layers; heightened passive surveillance on duck and turkey farms; "
                    "daily dead-bird reporting via NVWA portal."
                )
            if "wind" in primary_driver.lower():
                environmental = "High coastal wind advisory: inspect air intake filters on ventilated barns; prevent aerosol dander exchange between adjacent farms."
            else:
                environmental = "Coastal wetland flyway alert: intensify dead bird carcass collection along Wadden Sea and IJsselmeer dykes."
            spillover = f"Inter-provincial coordination with {border_str}: align regional transport exemptions and maintain continuous liaison with German/Belgian border authorities."

        else:
            framework = "WOAH Terrestrial Animal Health Code Standard Protocol"
            containment = "Standard quarantine and movement restrictions; clinical inspection of poultry facilities."
            environmental = "Wild bird flyway surveillance and surface water protection."
            spillover = f"Adjacent region alert for {border_str}."

        return {
            "regulatory_framework": framework,
            "containment_directive": containment,
            "environmental_directive": environmental,
            "spatial_spillover_directive": spillover,
        }

