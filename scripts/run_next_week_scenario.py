"""
Scenario-based one-step-ahead inference for Model D.

IMPORTANT:
- This is a persistence-input scenario, not a validated operational forecast.
- The frozen checkpoints consume the first 20 normalized ADM1 features and
  3 normalized country features. Seasonal columns (20-21) and neighbor-lag
  columns (22-24) are not passed to these checkpoints.
- Weather, population, poultry and veterinary lag inputs are held at the
  last observed graph snapshot because no future feature builder/forecast feed
  was found in the inspected repository.
- Do not describe sigmoid outputs as calibrated probabilities without a
  separate temporal calibration/validation assessment.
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
CKPTS = (
    ROOT
    / "data/processed/model_d/experimental/temporal_ablation/checkpoints/"
      "Control_A_Full_Spatiotemporal"
)


def load_model(checkpoint_path):
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    model = DynamicHGTModel(
        adm1_in_dim=20,
        ctry_in_dim=3,
        hidden_dim=32,
        num_heads=4,
        num_layers=2,
        dropout=0.1,
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(
        description="Generate a one-week persistence-input scenario with Model D."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs/model_d/next_week_scenario.csv",
    )
    args = parser.parse_args()

    if not GRAPH.exists():
        raise FileNotFoundError(f"Graph not found: {GRAPH}")
    if not CKPTS.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {CKPTS}")

    graph = torch.load(GRAPH, map_location="cpu", weights_only=False)
    source_snapshots = graph["snapshots"]
    if not source_snapshots:
        raise ValueError("Graph contains no snapshots.")

    # Match the exact 20-feature input schema used by the frozen checkpoints.
    history = []
    for source in source_snapshots:
        snap = dict(source)
        snap["x_adm1"] = source["x_adm1"][:, :20].clone()
        history.append(snap)

    last_source = source_snapshots[-1]
    last_date = pd.to_datetime(last_source["week_start"])
    future_date = last_date + pd.Timedelta(days=7)

    # Persistence scenario: hold all model inputs at their latest available
    # values. Copy the graph edges and replace only the snapshot metadata.
    future = dict(history[-1])
    future["snapshot_id"] = int(last_source.get("snapshot_id", len(history) - 1)) + 1
    future["week_start"] = future_date.strftime("%Y-%m-%d")
    future["iso_week"] = int(future_date.isocalendar().week)
    future["x_adm1"] = history[-1]["x_adm1"].clone()
    future["x_country"] = history[-1]["x_country"].clone()
    # y_adm1 is deliberately not used to construct inputs or score the future.
    # It is omitted from the future snapshot because no future labels exist.
    future.pop("y_adm1", None)

    checkpoint_paths = sorted(CKPTS.glob("seed_*_best.pt"))
    if not checkpoint_paths:
        raise FileNotFoundError(f"No seed_*_best.pt files found in {CKPTS}")

    metadata = graph["metadata"]
    region_ids = metadata["adm1_node_order"]
    country_edges = {
        key: future[key]
        for key in (
            "edge_index_adm1_belongs_to_country",
            "edge_index_country_contains_adm1",
        )
    }

    member_probs = []
    for checkpoint_path in checkpoint_paths:
        model = load_model(checkpoint_path)
        with torch.inference_mode():
            # Process all observed history to get the temporal state, then one
            # future scenario snapshot using that state.
            _, states = model(history)
            future_input = {
                "x_adm1": future["x_adm1"],
                "x_country": future["x_country"],
                **country_edges,
            }
            future_logits, _ = model([future_input], initial_states=states)
            probs = torch.sigmoid(future_logits[0].squeeze(-1))
        if probs.shape[0] != len(region_ids):
            raise RuntimeError(
                f"Expected {len(region_ids)} predictions, got {probs.shape[0]}"
            )
        if not torch.isfinite(probs).all():
            raise RuntimeError(f"Non-finite predictions from {checkpoint_path.name}")
        member_probs.append(probs)

    stacked = torch.stack(member_probs, dim=0)
    mean_probs = stacked.mean(dim=0)
    std_probs = stacked.std(dim=0, unbiased=False)

    country_by_region = {}
    # edge_index_adm1_belongs_to_country maps ADM1 indices to country indices.
    edge = future["edge_index_adm1_belongs_to_country"]
    for adm1_idx, country_idx in zip(edge[0].tolist(), edge[1].tolist()):
        if 0 <= adm1_idx < len(region_ids):
            country_by_region[adm1_idx] = metadata["country_node_order"][country_idx]

    rows = []
    for i, region_id in enumerate(region_ids):
        rows.append({
            "forecast_week": future_date.strftime("%Y-%m-%d"),
            "forecast_horizon_weeks": 1,
            "region_id": region_id,
            "country": country_by_region.get(i, "UNKNOWN"),
            "scenario_type": "persistence_input_unvalidated",
            "prob_raw_generated": float(mean_probs[i]),
            "ensemble_disagreement_std": float(std_probs[i]),
            "ensemble_members": len(checkpoint_paths),
            "input_cutoff_week": last_date.strftime("%Y-%m-%d"),
            "weather_assumption": "last_observed_values_persisted",
            "country_feature_assumption": "last_observed_values_persisted",
            "validation_status": "not_yet_backtested",
        })

    out = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"Wrote {len(out)} rows to: {args.output}")
    print(f"Input cutoff: {last_date.date()}")
    print(f"Scenario week: {future_date.date()}")
    print(
        "Raw output range: "
        f"{out['prob_raw_generated'].min():.6f}.."
        f"{out['prob_raw_generated'].max():.6f}"
    )
    print(
        "NOTE: persistence-input scenario only; not a validated or calibrated "
        "real-world forecast."
    )


if __name__ == "__main__":
    main()
