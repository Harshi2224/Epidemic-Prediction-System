"""Run the frozen five-seed Model D ensemble on its packaged graph."""
from pathlib import Path
import argparse
import sys
import torch
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.modeling.model_d_architecture import DynamicHGTModel

GRAPH = ROOT / "data/processed/model_d/model_d_graph.pt"
CKPTS = ROOT / "data/processed/model_d/experimental/temporal_ablation/checkpoints/Control_A_Full_Spatiotemporal"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/model_d/generated_checkpoint_inference.csv")
    args = parser.parse_args()
    graph = torch.load(GRAPH, map_location="cpu", weights_only=False)
    snapshots = []
    for source in graph["snapshots"]:
        snap = dict(source)
        # Frozen Control A state dictionaries declare a 20-feature ADM1 encoder.
        snap["x_adm1"] = source["x_adm1"][:, :20]
        snapshots.append(snap)
    member_probs = []
    for path in sorted(CKPTS.glob("seed_*_best.pt")):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model = DynamicHGTModel(adm1_in_dim=20, ctry_in_dim=3, hidden_dim=32, num_heads=4, num_layers=2, dropout=0.1)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()
        with torch.inference_mode():
            logits, _ = model(snapshots)
        member_probs.append(torch.sigmoid(torch.cat(logits, dim=0).squeeze(1)))
    stacked = torch.stack(member_probs)
    metadata = graph["metadata"]
    rows = []
    for t, snap in enumerate(snapshots):
        for i, region_id in enumerate(metadata["adm1_node_order"]):
            rows.append({"snapshot_idx": snap["snapshot_id"], "week_date": snap["week_start"], "region_id": region_id,
                         "y_true": float(snap["y_adm1"][i, 0]), "prob_raw_generated": float(stacked[:, t * 168 + i].mean()),
                         "uncertainty_sigma_generated": float(stacked[:, t * 168 + i].std(unbiased=False))})
    out = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"wrote {len(out)} rows to {args.output}")
    print(f"range={out.prob_raw_generated.min():.8f}..{out.prob_raw_generated.max():.8f}; finite={out.prob_raw_generated.notna().all()}")

if __name__ == "__main__":
    main()
