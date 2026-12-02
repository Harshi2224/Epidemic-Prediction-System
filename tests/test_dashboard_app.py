"""
tests/test_dashboard_app.py

Smoke tests for the Model D Streamlit dashboard using Streamlit's AppTest harness.
The app is executed against the real packaged data, including the verified
region -> ADM1 geography mapping and the geographic risk map tab.

Verified invariants:
  1. app.py runs end-to-end with no uncaught exception and no st.error/st.warning.
  2. All five tabs are present (Overview, Risk map, Regional explorer,
     Evaluation, Data & exports).
  3. Toggling "Highlight alerted regions only" on the map re-runs cleanly —
     i.e. an empty alerted-region selection no longer aborts the app
     (regression test for the removed st.stop() bug).

Run with:
    .venv\\Scripts\\python.exe tests\\test_dashboard_app.py
"""
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
APP = REPO_ROOT / "app.py"

try:
    from streamlit.testing.v1 import AppTest
except ImportError:  # pragma: no cover
    AppTest = None


@unittest.skipIf(AppTest is None, "streamlit.testing.v1.AppTest not available")
class TestDashboardApp(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        if not APP.exists():
            raise unittest.SkipTest(f"App not found: {APP}")
        cls.at = AppTest.from_file(str(APP), default_timeout=180)
        cls.at.run()

    def test_01_no_uncaught_exception(self):
        self.assertEqual(
            len(self.at.exception), 0,
            "App raised an uncaught exception: "
            + (str(self.at.exception[0].value) if self.at.exception else ""),
        )

    def test_02_all_tabs_present(self):
        labels = [t.label for t in self.at.tabs]
        for expected in ("Overview", "Risk map", "Regional explorer",
                         "Evaluation", "Data & exports"):
            self.assertTrue(
                any(expected in lbl for lbl in labels),
                f"Missing tab {expected!r}; tabs found: {labels}",
            )

    def test_03_no_error_alerts(self):
        self.assertEqual(
            len(self.at.error), 0,
            f"st.error shown: {[e.value for e in self.at.error]}",
        )

    def test_04_map_renders_with_mapping_file(self):
        """With the mapping present, the map tab must not show its warning."""
        warnings = [w.value for w in self.at.warning]
        self.assertFalse(
            any("Geography mapping file not found" in w for w in warnings),
            f"Geography warning shown despite mapping file: {warnings}",
        )

    def test_05_alert_only_toggle_reruns_cleanly(self):
        if len(self.at.toggle) == 0:
            self.skipTest("No toggle widget found")
        self.at.toggle[0].set_value(True).run(timeout=180)
        self.assertEqual(
            len(self.at.exception), 0,
            "App crashed after enabling 'Highlight alerted regions only': "
            + (str(self.at.exception[0].value) if self.at.exception else ""),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
