"""
Rolling one-week-ahead backtest for Model D's persistence-input scenario.

For each historical origin t:
  1. Update each checkpoint's GRU state using observed snapshots through t.
  2. Forecast t+1 using a copy of snapshot t's model inputs (persistence scenario).
  3. Compare the forecast with snapshot t+1's observed target labels.

The future inputs are intentionally NOT taken from snapshot t+1. Only its labels
are used for evaluation. This is a retrospective scenario backtest, not evidence
that the model is operationally calibrated.
"""
from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.modeling.model_d_architecture import DynamicHGTModel

GRAPH = ROOT / "data/processed/model_d/model_d_graph.pt"
CKPTS = ROOT / "data/processed/model_d/experimental/temporal_ablation/checkpoints/Control_A_Full_Spatiotemporal"


def make_model(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = DynamicHGTModel(
        adm1_in_dim=20, ctry_in_dim=3, hidden_dim=32,
        num_heads=4, num_layers=2, dropout=0.1
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model


def auc_roc(y, score):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    pos = y == 1
    neg = y == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    ranks = pd.Series(score).rank(method="average").to_numpy()
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2)
                 / (pos.sum() * neg.sum()))


def auc_pr(y, score):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    positives = int(y.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-score, kind="stable")
    ys = y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / positives
    # Average precision (step-wise), common summary for imbalanced labels.
    return float(np.sum((recall - np.r_[0.0, recall[:-1]]) * precision))


def metrics(y, score, threshold=0.5):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    pred = score >= threshold
    tp = int(((y == 1) & pred).sum())
    fp = int(((y == 0) & pred).sum())
    fn = int(((y == 1) & ~pred).sum())
    return {
        "n": int(len(y)),
        "positive_rate": float(y.mean()) if len(y) else float("nan"),
        "brier_score": float(np.mean((score - y) ** 2)),
        "roc_auc": auc_roc(y, score),
        "average_precision": auc_pr(y, score),
        "precision_at_0_5": tp / (tp + fp) if tp + fp else 0.0,
        "recall_at_0_5": tp / (tp + fn) if tp + fn else 0.0,
        "predicted_positive_rate_at_0_5": float(pred.mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weeks", type=int, default=52,
                    help="Number of final target weeks to evaluate (default 52).")
    ap.add_argument("--output-dir", type=Path,
                    default=ROOT / "outputs/model_d/backtest")
    args = ap.parse_args()

    graph = torch.load(GRAPH, map_location="cpu", weights_only=False)
    raw = graph["snapshots"]
    if len(raw) < 3:
        raise ValueError("Need at least 3 snapshots for one-step backtesting.")
    if args.weeks < 1:
        raise ValueError("--weeks must be >= 1")

    snaps = []
    for src in raw:
        s = dict(src)
        s["x_adm1"] = src["x_adm1"][:, :20].clone()
        snaps.append(s)

    ckpt_paths = sorted(CKPTS.glob("seed_*_best.pt"))
    if not ckpt_paths:
        raise FileNotFoundError(f"No seed checkpoints found in {CKPTS}")

    n = len(snaps)
    first_target = max(1, n - min(args.weeks, n - 1))
    target_dates = [pd.to_datetime(snaps[i]["week_start"]) for i in range(first_target, n)]
    region_ids = graph["metadata"]["adm1_node_order"]
    country_order = graph["metadata"]["country_node_order"]
    edge = snaps[0]["edge_index_adm1_belongs_to_country"]
    country_by_region = {}
    for adm1_i, country_i in zip(edge[0].tolist(), edge[1].tolist()):
        country_by_region[adm1_i] = country_order[country_i]

    member_forecasts = []
    for cp in ckpt_paths:
        model = make_model(cp)
        state = None
        member_rows = []
        with torch.inference_mode():
            for t in range(n - 1):
                # Consume observed snapshot t to update state.
                _, state = model([snaps[t]], initial_states=state)

                if t + 1 < first_target:
                    continue

                # Persistence: next week's input values equal the latest
                # observed snapshot t; do NOT use next week's feature tensors.
                future_input = {
                    "x_adm1": snaps[t]["x_adm1"],
                    "x_country": snaps[t]["x_country"],
                    "edge_index_adm1_belongs_to_country":
                        snaps[t]["edge_index_adm1_belongs_to_country"],
                    "edge_index_country_contains_adm1":
                        snaps[t]["edge_index_country_contains_adm1"],
                }
                logits, _ = model([future_input], initial_states=state)
                prob = torch.sigmoid(logits[0].squeeze(-1)).cpu().numpy()
                observed = snaps[t + 1]["y_adm1"].squeeze(-1).cpu().numpy()
                for i, rid in enumerate(region_ids):
                    member_rows.append({
                        "origin_week": str(snaps[t]["week_start"]),
                        "target_week": str(snaps[t + 1]["week_start"]),
                        "region_id": rid,
                        "country": country_by_region.get(i, "UNKNOWN"),
                        "y_true": int(observed[i]),
                        "member_probability": float(prob[i]),
                        "checkpoint": cp.stem,
                    })
        member_forecasts.append(pd.DataFrame(member_rows))
        print(f"Processed {cp.name}: {len(member_rows)} region-week predictions")

    members = pd.concat(member_forecasts, ignore_index=True)
    keys = ["origin_week", "target_week", "region_id", "country", "y_true"]
    ensemble = (
        members.groupby(keys, as_index=False)
        .agg(
            prob_raw_generated=("member_probability", "mean"),
            ensemble_disagreement_std=("member_probability", "std"),
            ensemble_members=("checkpoint", "nunique"),
        )
    )
    ensemble["ensemble_disagreement_std"] = ensemble["ensemble_disagreement_std"].fillna(0.0)
    ensemble["scenario_type"] = "persistence_input_backtest"

    # Simple, leakage-safe baselines:
    # - prevalence baseline: target score equals positive rate before target week.
    # - persistence-label baseline: last observed label is used as a 0/1 score.
    prev_rates = {}
    persistence_scores = []
    for _, row in ensemble.iterrows():
        target_dt = pd.to_datetime(row["target_week"])
        past_labels = []
        last_label = 0
        for j in range(n):
            dt = pd.to_datetime(snaps[j]["week_start"])
            if dt < target_dt:
                vals = snaps[j]["y_adm1"].squeeze(-1).cpu().numpy()
                past_labels.extend(vals.astype(int).tolist())
        prevalence = float(np.mean(past_labels)) if past_labels else 0.0
        # For each region, find the label at the forecast origin.
        origin_idx = next(i for i, s in enumerate(snaps)
                          if str(s["week_start"]) == row["origin_week"])
        rid_idx = region_ids.index(row["region_id"])
        last_label = int(snaps[origin_idx]["y_adm1"][rid_idx, 0].item())
        prev_rates[(row["origin_week"], row["region_id"])] = prevalence
        persistence_scores.append((prevalence, last_label))
    ensemble["historical_prevalence_baseline"] = [x[0] for x in persistence_scores]
    ensemble["last_label_persistence_baseline"] = [x[1] for x in persistence_scores]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pred_path = args.output_dir / "rolling_one_week_predictions.csv"
    ensemble.to_csv(pred_path, index=False)

    y = ensemble["y_true"].to_numpy(dtype=int)
    report = {
        "evaluation": "rolling_origin_one_week_ahead_persistence_input_scenario",
        "first_target_week": str(ensemble["target_week"].min()),
        "last_target_week": str(ensemble["target_week"].max()),
        "target_weeks": int(ensemble["target_week"].nunique()),
        "region_week_rows": int(len(ensemble)),
        "ensemble_members": int(ensemble["ensemble_members"].min()),
        "positive_rate": float(y.mean()),
        "model": metrics(y, ensemble["prob_raw_generated"].to_numpy()),
        "historical_prevalence_baseline": metrics(
            y, ensemble["historical_prevalence_baseline"].to_numpy()
        ),
        "last_label_persistence_baseline": metrics(
            y, ensemble["last_label_persistence_baseline"].to_numpy()
        ),
        "warning": (
            "Retrospective scenario backtest only. Future covariates are held "
            "at origin values; results do not validate current-date forecasts."
        ),
    }
    report_path = args.output_dir / "metrics_summary.json"
    import json
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nPredictions: {pred_path}")
    print(f"Metrics: {report_path}")
    print("\nModel metrics:")
    for k, v in report["model"].items():
        print(f"  {k}: {v}")
    print("\nHistorical prevalence baseline:")
    for k, v in report["historical_prevalence_baseline"].items():
        print(f"  {k}: {v}")
    print("\nLast-label persistence baseline:")
    for k, v in report["last_label_persistence_baseline"].items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
