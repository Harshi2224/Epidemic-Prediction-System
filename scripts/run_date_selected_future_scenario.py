"""
Date-selectable Model D future scenario inference.

Forecast strategy: persistence-input scenario. For every week after the graph cutoff,
the last observed model inputs are reused. This is a baseline scenario only, not a
validated real-world forecast. Outputs are raw sigmoid scores, not calibrated
probabilities. The script deliberately rejects dates at/before the cutoff.
"""
from pathlib import Path
import argparse
import sys
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.modeling.model_d_architecture import DynamicHGTModel

GRAPH = ROOT / "data/processed/model_d/model_d_graph.pt"
CKPTS = ROOT / "data/processed/model_d/experimental/temporal_ablation/checkpoints/Control_A_Full_Spatiotemporal"

def load_model(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = DynamicHGTModel(adm1_in_dim=20, ctry_in_dim=3, hidden_dim=32,
                            num_heads=4, num_layers=2, dropout=0.1)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True, help="Target week start, YYYY-MM-DD (Monday recommended)")
    ap.add_argument("--output", type=Path, default=ROOT / "outputs/model_d/date_selected_future_scenario.csv")
    args = ap.parse_args()
    if not GRAPH.exists(): raise FileNotFoundError(GRAPH)
    graph = torch.load(GRAPH, map_location="cpu", weights_only=False)
    source = graph["snapshots"]
    if not source: raise ValueError("Graph has no snapshots")
    cutoff = pd.to_datetime(source[-1]["week_start"]).normalize()
    target = pd.Timestamp(args.date).normalize()
    if target <= cutoff:
        raise ValueError(f"Target date must be after graph cutoff {cutoff.date()}")
    if target.dayofweek != 0:
        raise ValueError("Choose a Monday week-start date to align with the weekly graph.")
    delta_days = (target - cutoff).days
    if delta_days % 7:
        raise ValueError("Target date must be an integer number of weeks after the graph cutoff.")
    horizon = delta_days // 7
    # Preserve original snapshots but expose only the 20 features used by checkpoints.
    history = []
    for s in source:
        item = dict(s)
        item["x_adm1"] = s["x_adm1"][:, :20].clone()
        history.append(item)
    last = history[-1]
    future = dict(last)
    future["snapshot_id"] = int(last.get("snapshot_id", len(history)-1)) + horizon
    future["week_start"] = target.strftime("%Y-%m-%d")
    future["iso_week"] = int(target.isocalendar().week)
    future["x_adm1"] = last["x_adm1"].clone()
    future["x_country"] = last["x_country"].clone()
    future.pop("y_adm1", None)
    meta = graph["metadata"]
    region_ids = meta["adm1_node_order"]
    edge_keys = ("edge_index_adm1_belongs_to_country", "edge_index_country_contains_adm1")
    edges = {k: future[k] for k in edge_keys}
    country_by_region = {}
    edge = future["edge_index_adm1_belongs_to_country"]
    for a, c in zip(edge[0].tolist(), edge[1].tolist()):
        if 0 <= a < len(region_ids):
            country_by_region[a] = meta["country_node_order"][c]
    paths = sorted(CKPTS.glob("seed_*_best.pt"))
    if not paths: raise FileNotFoundError(f"No checkpoints in {CKPTS}")
    member = []
    for path in paths:
        model = load_model(path)
        with torch.inference_mode():
            _, states = model(history)
            logits, _ = model([{"x_adm1": future["x_adm1"], "x_country": future["x_country"], **edges}],
                              initial_states=states)
            probs = torch.sigmoid(logits[0].squeeze(-1))
        if len(probs) != len(region_ids) or not torch.isfinite(probs).all():
            raise RuntimeError(f"Invalid output from {path.name}")
        member.append(probs)
    stack = torch.stack(member)
    rows = []
    for i, rid in enumerate(region_ids):
        rows.append({
            "forecast_week": target.strftime("%Y-%m-%d"),
            "forecast_horizon_weeks": horizon,
            "region_id": rid,
            "country": country_by_region.get(i, "UNKNOWN"),
            "scenario_type": "persistence_input_unvalidated",
            "prob_raw_generated": float(stack.mean(0)[i]),
            "ensemble_disagreement_std": float(stack.std(0, unbiased=False)[i]),
            "ensemble_members": len(paths),
            "input_cutoff_week": cutoff.strftime("%Y-%m-%d"),
            "weather_assumption": "last_observed_values_persisted",
            "country_feature_assumption": "last_observed_values_persisted",
            "validation_status": "not_yet_backtested",
        })
    out = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"Wrote {len(out)} rows: {args.output}")
    print(f"Cutoff={cutoff.date()} target={target.date()} horizon={horizon} week(s)")
    print("WARNING: persistence-input scenario, not a validated/calibrated forecast.")

if __name__ == "__main__":
    main()
