"""Deep content-level verification of the Model D region -> ADM1 geography mapping.

Beyond ID-string equality, this script proves the positional node mapping using data
content, not labels alone:

  1. Graph metadata sanity: 168 ADM1 nodes, adm1_node_order unique.
  2. Master prediction CSV: region_id i <-> region_name == adm1_node_order[i]
     for every unique (region_id, region_name) pair (no position guessing).
  3. Snapshot date alignment: master week_date per snapshot_idx equals the graph
     snapshot's week_start (test window 260..343 only).
  4. Label alignment: master y_true[snapshot_idx, region_id] equals
     graph snapshots[snapshot_idx]["y_adm1"][int(region_id), 0] for every row.
     This is the strongest proof: labels travel with the node row index.
  5. Reference join: every adm1_node_order entry resolves to exactly one row in
     adm1_reference.csv (zero unresolved, zero duplicates).
  6. Country consistency: prediction CSV country == reference country_iso3 per
     adm1_id, for every prediction row.
  7. Feature-table cross-check: hgt_adm1_model_features.csv must attribute the
     same country/area/centroids to each adm1_id as adm1_reference.csv.
  8. Geographic plausibility: graph spatial neighbours must be physically close
     (median neighbour distance small vs. a shuffled-node baseline).

Exit code 1 on any violation. Run:  .venv\\Scripts\\python.exe scripts/verify_mapping_deep.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "data/processed/model_d/model_d_test_predictions_calibrated_master.csv"
REFERENCE = ROOT / "data/preprocessed/adm1/adm1_reference.csv"
FEATURES = ROOT / "data/preprocessed/model_ready/hgt_adm1_model_features.csv"
GRAPH = ROOT / "data/processed/model_d/model_d_graph.pt"
MAPPING = ROOT / "data/processed/model_d/region_geography_mapping.csv"

failures: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {label}" + (f" -- {detail}" if detail else ""))
    if not ok:
        failures.append(f"{label}: {detail}")


def main() -> int:
    predictions = pd.read_csv(PREDICTIONS, dtype={"region_id": "string", "region_name": "string"})
    reference = pd.read_csv(REFERENCE, dtype={"adm1_id": "string"})
    features = pd.read_csv(FEATURES, dtype={"adm1_id": "string"})
    graph = torch.load(GRAPH, map_location="cpu", weights_only=False)
    md = graph["metadata"]
    order = list(md["adm1_node_order"])
    snapshots = graph["snapshots"]

    # 1. Graph metadata sanity -------------------------------------------------
    check("1a. graph has 168 ADM1 nodes", md["num_adm1_nodes"] == 168 and len(order) == 168,
          f"num_adm1_nodes={md['num_adm1_nodes']}, len(order)={len(order)}")
    check("1b. adm1_node_order values unique", len(set(order)) == len(order))

    # 2. region_id <-> region_name <-> node order ------------------------------
    pairs = predictions[["region_id", "region_name"]].drop_duplicates()
    check("2a. prediction region_id unique", pairs.region_id.nunique() == 168,
          f"{pairs.region_id.nunique()} unique region_id")
    pairs = pairs.assign(_i=pairs.region_id.astype(int)).sort_values("_i")
    check("2b. region_id set is exactly 0..167",
          sorted(pairs._i.tolist()) == list(range(168)))
    check("2c. region_id i -> region_name == adm1_node_order[i] (all 168)",
          pairs.region_name.tolist() == order)

    # 3. Snapshot date alignment ----------------------------------------------
    snap_week = {int(s["snapshot_id"]): pd.Timestamp(s["week_start"]) for s in snapshots}
    pred_weeks = predictions[["snapshot_idx", "week_date"]].drop_duplicates().copy()
    pred_weeks["week_date"] = pd.to_datetime(pred_weeks["week_date"])
    pred_weeks["_snap"] = pred_weeks.snapshot_idx.astype(int)
    graph_weeks = pd.DataFrame({"_snap": list(snap_week), "graph_week": list(snap_week.values())})
    merged = pred_weeks.merge(graph_weeks, on="_snap", how="left")
    check("3a. master week_date == graph snapshot week_start (per snapshot_idx)",
          bool((merged.week_date == merged.graph_week).all()))
    check("3b. master covers exactly test snapshots 260..343",
          bool(merged._snap.between(260, 343).all()),
          f"range={merged._snap.min()}..{merged._snap.max()}")

    # 4. Label alignment: y_true vs graph y_adm1 (content proof of node order) --
    mism = 0
    checked = 0
    for (sid, rid), grp in predictions.assign(
        _i=predictions.region_id.astype(int)
    ).groupby(["snapshot_idx", "_i"]):
        gt = float(snapshots[int(sid)]["y_adm1"][int(rid), 0])
        checked += len(grp)
        mism += int(any(abs(float(v) - gt) > 1e-9 for v in grp.y_true))
    check("4. master y_true == snapshots[idx].y_adm1[region_id] for all rows",
          mism == 0 and checked == len(predictions), f"{mism} mismatches over {checked} rows")

    # 5. Reference join (value-based, one-to-one) ------------------------------
    check("5a. reference adm1_id unique", bool(reference.adm1_id.is_unique))
    unresolved = sorted(set(order) - set(reference.adm1_id))
    check("5b. every graph node ID resolves in reference", not unresolved,
          f"unresolved={unresolved[:5]}")
    check("5c. reference has exactly 168 rows", len(reference) == 168, f"rows={len(reference)}")

    # 6. Country consistency (prediction rows vs reference) --------------------
    geo_ix = reference.set_index("adm1_id")
    ok_country = (predictions.region_name.map(geo_ix.country_iso3) == predictions.country).all()
    check("6. prediction country == reference country_iso3 per adm1_id (all rows)",
          bool(ok_country))

    # 7. Feature-table cross-check vs reference --------------------------------
    fs = features[["adm1_id", "country_iso3", "adm1_name", "area_km2",
                   "centroid_lat", "centroid_lon"]].drop_duplicates("adm1_id").set_index("adm1_id")
    check("7a. features table has one static row per adm1_id",
          len(fs) == 168 and features.adm1_id.nunique() == 168, f"rows={len(fs)}")
    shared = geo_ix.index.intersection(fs.index)
    same_country = bool((fs.loc[shared, "country_iso3"] == geo_ix.loc[shared, "country_iso3"]).all())
    same_area = bool(np.allclose(fs.loc[shared, "area_km2"].astype(float),
                                 geo_ix.loc[shared, "area_km2"].astype(float)))
    same_geo = bool(np.allclose(fs.loc[shared, "centroid_lat"].astype(float),
                                geo_ix.loc[shared, "centroid_lat"].astype(float))
                    and np.allclose(fs.loc[shared, "centroid_lon"].astype(float),
                                    geo_ix.loc[shared, "centroid_lon"].astype(float)))
    # Reference names are canonical; the features table carries a trailing tab on
    # one name ("Hà Nội"), so compare whitespace-stripped values.
    same_name = bool((fs.loc[shared, "adm1_name"].str.strip()
                      == geo_ix.loc[shared, "adm1_name"].str.strip()).all())
    check("7b. features vs reference: country_iso3 identical", same_country)
    check("7c. features vs reference: area_km2 identical", same_area)
    check("7d. features vs reference: centroid lat/lon identical", same_geo)
    check("7e. features vs reference: adm1_name identical", same_name)

    # 8. Geographic plausibility of graph spatial neighbours -------------------
    nmap = md["spatial_neighbors_map"]
    lat = geo_ix.loc[order, "centroid_lat"].astype(float).to_numpy()
    lon = geo_ix.loc[order, "centroid_lon"].astype(float).to_numpy()

    def hav(i: int, j: int) -> float:
        p1, p2 = np.radians(lat[i]), np.radians(lat[j])
        dp, dl = p2 - p1, np.radians(lon[j] - lon[i])
        a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
        return float(2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1))))

    id_to_idx = {nid: i for i, nid in enumerate(order)}
    missing_neigh = sorted({j for neigh in nmap.values() for j in neigh if j not in id_to_idx})
    check("8a. every spatial neighbour resolves to a node index", not missing_neigh,
          f"missing={missing_neigh[:5]}")
    dists = np.array([
        hav(id_to_idx[src], id_to_idx[j])
        for src, neigh in nmap.items() if src in id_to_idx
        for j in neigh if j in id_to_idx
    ])
    rng = np.random.default_rng(0)
    shuffled = np.array([hav(i, int(rng.integers(0, len(order)))) for i in range(len(order))])
    med, p95 = float(np.median(dists)), float(np.percentile(dists, 95))
    med_rand = float(np.median(shuffled))
    check("8. graph spatial neighbours are geographically close",
          med < 500 and med < med_rand / 4,
          f"median={med:.1f} km, p95={p95:.1f} km, shuffled-baseline median={med_rand:.1f} km")

    # Mapping artifact consistency (if present) --------------------------------
    if MAPPING.exists():
        mapping = pd.read_csv(MAPPING, dtype={"region_id": "string", "adm1_id": "string"})
        check("M1. mapping CSV has 168 rows", len(mapping) == 168, f"rows={len(mapping)}")
        check("M2. mapping region_id unique and == 0..167",
              mapping.region_id.nunique() == 168
              and sorted(mapping.region_id.astype(int)) == list(range(168)))
        pos_ok = mapping.assign(_i=mapping.region_id.astype(int)).sort_values("_i").adm1_id.tolist() == order
        check("M3. mapping region_id i -> adm1_id == adm1_node_order[i]", pos_ok)
        joined = mapping.merge(reference, on="adm1_id", how="left", suffixes=("", "_ref"),
                               validate="one_to_one")
        check("M4. mapping adm1_id resolves one-to-one in reference",
              bool(joined.adm1_name_ref.notna().all()))
        ok_all = (bool((joined.adm1_name == joined.adm1_name_ref).all())
                  and bool((joined.country == joined.country_ref).all())
                  and bool((joined.country_iso3 == joined.country_iso3_ref).all())
                  and bool(np.allclose(joined.centroid_lat.astype(float),
                                       joined.centroid_lat_ref.astype(float)))
                  and bool(np.allclose(joined.centroid_lon.astype(float),
                                       joined.centroid_lon_ref.astype(float)))
                  and bool(np.allclose(joined.area_km2.astype(float),
                                       joined.area_km2_ref.astype(float))))
        check("M5. mapping adm1_name/country/centroids/area == reference", ok_all)
        check("M6. mapping coordinates valid",
              bool(joined.centroid_lat.between(-90, 90).all()
                   and joined.centroid_lon.between(-180, 180).all()))
    else:
        check("M0. mapping CSV exists", False, f"missing: {MAPPING}")

    print()
    if failures:
        print(f"DEEP VERIFICATION FAILED -- {len(failures)} violation(s):")
        for f_ in failures:
            print(f"  - {f_}")
        return 1
    print("DEEP VERIFICATION PASSED -- mapping is content-verified end to end.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
