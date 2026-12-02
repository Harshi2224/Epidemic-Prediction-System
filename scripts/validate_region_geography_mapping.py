"""Create and validate the verified prediction-to-ADM1 geography mapping."""
from pathlib import Path
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "data/processed/model_d/model_d_test_predictions_calibrated_master.csv"
REFERENCE = ROOT / "data/preprocessed/adm1/adm1_reference.csv"
GRAPH = ROOT / "data/processed/model_d/model_d_graph.pt"
OUTPUT = ROOT / "data/processed/model_d/region_geography_mapping.csv"


def main() -> None:
    predictions = pd.read_csv(PREDICTIONS, dtype={"region_id": "string", "region_name": "string"})
    reference = pd.read_csv(REFERENCE, dtype={"adm1_id": "string"})
    graph = torch.load(GRAPH, map_location="cpu", weights_only=False)

    required = {"region_id", "region_name", "country"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Prediction CSV is missing: {sorted(missing)}")
    mapping = predictions[["region_id", "region_name", "country"]].drop_duplicates().copy()
    if len(mapping) != 168 or mapping.region_id.nunique() != 168 or mapping.region_name.nunique() != 168:
        raise ValueError("Prediction identifiers are not a one-to-one set of 168 regions.")
    if mapping.groupby("region_id").region_name.nunique().ne(1).any():
        raise ValueError("A prediction region_id maps to multiple opaque node IDs.")

    # The stored region_name is the opaque graph node ID and directly equals adm1_id.
    geography = mapping.merge(
        reference.rename(columns={"country": "reference_country"}),
        left_on="region_name",
        right_on="adm1_id",
        how="left",
        validate="one_to_one",
    )
    if geography.adm1_id.isna().any():
        unresolved = geography.loc[geography.adm1_id.isna(), "region_name"].tolist()
        raise ValueError(f"Unresolved graph node IDs: {unresolved[:5]}")
    if not geography.region_name.eq(geography.adm1_id).all():
        raise ValueError("The opaque node ID does not equal the reference adm1_id.")
    if not geography.country.eq(geography.country_iso3).all():
        raise ValueError("Prediction and reference country ISO codes disagree.")
    if not geography.centroid_lat.between(-90, 90).all() or not geography.centroid_lon.between(-180, 180).all():
        raise ValueError("Invalid reference centroid coordinates.")
    graph_ids = set(graph["metadata"]["adm1_node_order"])
    if set(geography.adm1_id) != graph_ids:
        raise ValueError("Reference-mapped IDs and frozen graph node IDs differ.")

    # The prediction CSV's country column holds ISO codes. The mapping carries the
    # full country name from the reference in `country` and the ISO code in `country_iso3`.
    geography = geography.assign(country=geography["reference_country"])
    geography = geography[["region_id", "adm1_id", "adm1_name", "country", "country_iso3", "centroid_lat", "centroid_lon", "area_km2"]]
    geography = geography.assign(_numeric_region_id=geography.region_id.astype(int)).sort_values("_numeric_region_id").drop(columns="_numeric_region_id")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    geography.to_csv(OUTPUT, index=False)
    print(f"Validated {len(geography)} regions and wrote {OUTPUT}")


if __name__ == "__main__":
    main()
