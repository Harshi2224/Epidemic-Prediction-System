"""
Smoke and integration test suite covering all professional user-facing pages of the
One Health Epidemic Prediction Dashboard.
"""
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
APP = REPO_ROOT / "app.py"

from streamlit.testing.v1 import AppTest

class TestIntegratedDashboard(unittest.TestCase):

    def _assert_page_clean(self, page_name: str):
        at = AppTest.from_file(str(APP), default_timeout=60)
        at.session_state["active_page"] = page_name
        at.run()
        self.assertEqual(len(at.exception), 0, f"Exception on {page_name}: {at.exception}")

    def test_01_home_page_renders_cleanly(self):
        at = AppTest.from_file(str(APP), default_timeout=60)
        at.run()
        self.assertEqual(len(at.exception), 0, f"Exception on Home: {at.exception}")

    def test_02_geographic_map_page_renders_cleanly(self):
        self._assert_page_clean("Geographic outbreak map")

    def test_03_regional_risk_page_renders_cleanly(self):
        self._assert_page_clean("Regional risk & assessment")

    def test_04_stakeholder_guidance_page_renders_cleanly(self):
        self._assert_page_clean("Stakeholder decision support")

    def test_05_what_if_scenario_analysis_renders_cleanly(self):
        self._assert_page_clean("What-if scenario analysis")

    def test_06_disease_guidance_library_renders_cleanly(self):
        self._assert_page_clean("Disease guidance library")

    def test_07_reports_and_research_renders_cleanly(self):
        self._assert_page_clean("Reports & research")

if __name__ == '__main__':
    unittest.main(verbosity=2)
