"""
tests/test_region_geography_mapping.py

Validation tests for the Model D region → ADM1 geography mapping.

Verified invariants (all must hold simultaneously):
  1. adm1_node_order in graph metadata has exactly 168 entries.
  2. Every entry in adm1_node_order matches the adm1_id column in adm1_reference.csv
     when joined on the same value (zero unresolved IDs).
  3. The mapping CSV region_geography_mapping.csv has exactly 168 unique region_ids
     (0..167) and zero null coordinate rows.
  4. region_id i in the mapping CSV corresponds to adm1_node_order[i] — i.e. the
     positional assignment is consistent with the graph and not a CSV-row-order guess.
  5. The prediction CSV's region_name column equals adm1_node_order[region_id] for
     every row — confirming the production output is stamped with the correct adm1_id.
  6. All centroid latitudes are in [-90, 90] and longitudes in [-180, 180].
  7. Country distribution matches the expected 4-country split.

Run with:
    .venv\\Scripts\\python.exe -m pytest tests/test_region_geography_mapping.py -v
"""

import unittest
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

GRAPH_PT       = REPO_ROOT / "data" / "processed"    / "model_d"  / "model_d_graph.pt"
ADM1_REF       = REPO_ROOT / "data" / "preprocessed" / "adm1"     / "adm1_reference.csv"
MAPPING_CSV    = REPO_ROOT / "data" / "processed"    / "model_d"  / "region_geography_mapping.csv"
PRED_CSV       = REPO_ROOT / "data" / "processed"    / "model_d"  / "model_d_test_predictions_calibrated_master.csv"

EXPECTED_REGIONS = 168
EXPECTED_COUNTRY_COUNTS = {"VN": 64, "USA": 56, "IN": 36, "NL": 12}


class TestRegionGeographyMapping(unittest.TestCase):

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @classmethod
    def _load_graph_node_order(cls):
        """Load adm1_node_order from the saved graph. Requires torch."""
        try:
            import torch  # noqa: F401 — only imported here to isolate the dependency
        except ImportError:
            raise ImportError(
                "PyTorch is required to load the graph. "
                "Activate the project venv and re-run."
            )
        import torch as _torch
        graph = _torch.load(GRAPH_PT, map_location="cpu", weights_only=False)
        return graph["metadata"]["adm1_node_order"]

    # ------------------------------------------------------------------
    # Tests that only need the mapping CSV (fast, no torch)
    # ------------------------------------------------------------------

    def test_01_mapping_csv_exists(self):
        """Mapping CSV must be present."""
        self.assertTrue(
            MAPPING_CSV.exists(),
            f"Mapping file not found: {MAPPING_CSV}\n"
            "Run: .venv\\Scripts\\python.exe scripts/validate_region_geography_mapping.py",
        )

    def test_02_mapping_csv_has_168_rows(self):
        """Mapping CSV must contain exactly 168 rows (one per ADM1 region)."""
        df = pd.read_csv(MAPPING_CSV)
        self.assertEqual(
            len(df), EXPECTED_REGIONS,
            f"Expected {EXPECTED_REGIONS} rows, got {len(df)}.",
        )

    def test_03_region_ids_are_0_to_167(self):
        """region_id column must be contiguous integers 0..167 with no gaps."""
        df = pd.read_csv(MAPPING_CSV)
        ids = sorted(df["region_id"].tolist())
        self.assertEqual(
            ids, list(range(EXPECTED_REGIONS)),
            f"region_id values are not exactly 0..{EXPECTED_REGIONS - 1}.",
        )

    def test_04_no_null_coordinates(self):
        """No centroid latitude or longitude may be null."""
        df = pd.read_csv(MAPPING_CSV)
        null_lat = df["centroid_lat"].isna().sum()
        null_lon = df["centroid_lon"].isna().sum()
        self.assertEqual(null_lat, 0, f"{null_lat} null centroid_lat values found.")
        self.assertEqual(null_lon, 0, f"{null_lon} null centroid_lon values found.")

    def test_05_coordinates_in_valid_range(self):
        """Latitudes must be in [-90, 90] and longitudes in [-180, 180]."""
        df = pd.read_csv(MAPPING_CSV)
        bad_lat = (~df["centroid_lat"].between(-90, 90)).sum()
        bad_lon = (~df["centroid_lon"].between(-180, 180)).sum()
        self.assertEqual(bad_lat, 0, f"{bad_lat} centroid_lat values outside [-90, 90].")
        self.assertEqual(bad_lon, 0, f"{bad_lon} centroid_lon values outside [-180, 180].")

    def test_06_country_distribution(self):
        """Country distribution must match expected VN:64, USA:56, IN:36, NL:12."""
        df = pd.read_csv(MAPPING_CSV)
        counts = df["country_iso3"].value_counts().to_dict()
        for iso, expected in EXPECTED_COUNTRY_COUNTS.items():
            actual = counts.get(iso, 0)
            self.assertEqual(
                actual, expected,
                f"Country {iso}: expected {expected} regions, got {actual}.",
            )

    def test_07_unique_adm1_ids(self):
        """Every adm1_id in the mapping must be unique (no duplicate nodes)."""
        df = pd.read_csv(MAPPING_CSV)
        dupes = df["adm1_id"].duplicated().sum()
        self.assertEqual(dupes, 0, f"Found {dupes} duplicate adm1_id values in mapping.")

    def test_08_mapping_adm1_ids_match_reference(self):
        """Every adm1_id in the mapping must appear in adm1_reference.csv."""
        mapping = pd.read_csv(MAPPING_CSV)
        ref = pd.read_csv(ADM1_REF)
        ref_ids = set(ref["adm1_id"].tolist())
        mapping_ids = set(mapping["adm1_id"].tolist())
        missing_from_ref = mapping_ids - ref_ids
        self.assertEqual(
            len(missing_from_ref), 0,
            f"{len(missing_from_ref)} adm1_ids in mapping not found in reference: "
            f"{sorted(missing_from_ref)[:5]}...",
        )

    # ------------------------------------------------------------------
    # Tests that verify the mapping against the graph (requires torch)
    # ------------------------------------------------------------------

    def test_09_node_order_length(self):
        """Graph metadata adm1_node_order must have exactly 168 entries."""
        if not GRAPH_PT.exists():
            self.skipTest(f"Graph file not found: {GRAPH_PT}")
        order = self._load_graph_node_order()
        self.assertEqual(
            len(order), EXPECTED_REGIONS,
            f"adm1_node_order has {len(order)} entries, expected {EXPECTED_REGIONS}.",
        )

    def test_10_mapping_region_id_matches_node_order_position(self):
        """
        For every row in the mapping CSV, mapping[region_id] must equal
        adm1_node_order[region_id].

        This is the core invariant: region_id is the positional index into the graph
        node list, NOT a guess based on CSV row order.
        """
        if not GRAPH_PT.exists():
            self.skipTest(f"Graph file not found: {GRAPH_PT}")
        order = self._load_graph_node_order()
        mapping = pd.read_csv(MAPPING_CSV).sort_values("region_id").reset_index(drop=True)
        mismatches = []
        for _, row in mapping.iterrows():
            idx = int(row["region_id"])
            expected_adm1 = order[idx]
            actual_adm1 = row["adm1_id"]
            if expected_adm1 != actual_adm1:
                mismatches.append(
                    f"region_id={idx}: node_order={expected_adm1!r}, "
                    f"mapping={actual_adm1!r}"
                )
        self.assertEqual(
            len(mismatches), 0,
            f"Found {len(mismatches)} region_id ↔ node_order mismatches:\n"
            + "\n".join(mismatches[:10]),
        )

    # ------------------------------------------------------------------
    # Tests that verify the prediction CSV is consistent (fast, no torch)
    # ------------------------------------------------------------------

    def test_11_prediction_region_name_matches_mapping_adm1_id(self):
        """
        In the prediction CSV, region_name must equal the adm1_id for the
        corresponding region_id in the mapping.  This confirms the production
        output is stamped with the correct ADM1 identifier.
        """
        if not PRED_CSV.exists():
            self.skipTest(f"Prediction CSV not found: {PRED_CSV}")
        if not MAPPING_CSV.exists():
            self.skipTest(f"Mapping CSV not found: {MAPPING_CSV}")

        pred = pd.read_csv(PRED_CSV)
        mapping = pd.read_csv(MAPPING_CSV)[["region_id", "adm1_id"]]

        # One unique (region_id, region_name) per region
        pred_unique = (
            pred[["region_id", "region_name"]]
            .drop_duplicates()
            .sort_values("region_id")
            .reset_index(drop=True)
        )

        merged = pred_unique.merge(mapping, on="region_id", how="outer")
        mismatches = merged[merged["region_name"] != merged["adm1_id"]]
        self.assertEqual(
            len(mismatches), 0,
            f"Found {len(mismatches)} mismatches between prediction region_name and "
            f"mapping adm1_id:\n{mismatches.head(5).to_string()}",
        )

    def test_12_all_prediction_region_ids_have_geography(self):
        """Every region_id that appears in the prediction CSV must have a mapping row."""
        if not PRED_CSV.exists():
            self.skipTest(f"Prediction CSV not found: {PRED_CSV}")
        if not MAPPING_CSV.exists():
            self.skipTest(f"Mapping CSV not found: {MAPPING_CSV}")

        pred_ids = set(pd.read_csv(PRED_CSV)["region_id"].unique())
        mapped_ids = set(pd.read_csv(MAPPING_CSV)["region_id"].unique())
        unmapped = pred_ids - mapped_ids
        self.assertEqual(
            len(unmapped), 0,
            f"{len(unmapped)} prediction region_ids have no geography entry: "
            f"{sorted(unmapped)[:10]}",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
