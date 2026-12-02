"""Task 2/3 patch A: imports/paths, guarded post-processor import, sidebar
inference trigger, loader unpack."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app.py"


def patch(path: Path, replacements, label: str) -> None:
    t = path.read_text(encoding="utf-8")
    for i, (old, new) in enumerate(replacements):
        assert old in t, f"{label}: anchor {i} not found"
        assert t.count(old) == 1, f"{label}: anchor {i} not unique"
        t = t.replace(old, new)
    path.write_text(t, encoding="utf-8")
    print(f"patched {label} ({len(replacements)} edits)")


patch(APP, [
    # P1: stdlib imports
    (
        '''from pathlib import Path
import io
import numpy as np''',
        '''from pathlib import Path
import datetime
import io
import subprocess
import sys
import numpy as np''',
    ),
    # P2: paths + guarded post-processor import (used by the tolerance section)
    (
        '''GEO_MAPPING_CSV = ROOT / "data" / "processed" / "model_d" / "region_geography_mapping.csv"''',
        '''GEO_MAPPING_CSV = ROOT / "data" / "processed" / "model_d" / "region_geography_mapping.csv"
GEN_INFER_CSV = ROOT / "outputs" / "model_d" / "dashboard_generated_inference.csv"
INFERENCE_SCRIPT = ROOT / "scripts" / "run_checkpoint_inference.py"

# The evaluation tab reuses the project's own validated tolerance protocol
# (ModelDPostProcessor.evaluate_window_tolerance); degrade gracefully if the
# src package cannot be imported in this environment.
sys.path.insert(0, str(ROOT))
try:
    from src.serving.model_d_postprocessor import ModelDPostProcessor
    _POSTPROCESSOR_IMPORT_OK = True
except Exception:  # pragma: no cover - keeps the dashboard usable
    ModelDPostProcessor = None
    _POSTPROCESSOR_IMPORT_OK = False''',
    ),
    # P4: unpack (df, reason) from the loader
    (
        '''# Load geography mapping (may be None if file missing)
geo = load_geo_mapping()''',
        '''# Load geography mapping (may be None if file missing or invalid)
geo, geo_error = load_geo_mapping()''',
    ),
    # P5: sidebar caption reflects the new optional workflow
    (
        '''    st.caption("Current version uses saved predictions; it does not silently retrain or run inference.")''',
        '''    st.caption("Saved master predictions are used by default. Inference runs only when you explicitly trigger it below; nothing is retrained.")''',
    ),
    # P6: optional fresh-inference trigger in the sidebar (explicit action only)
    (
        '''    alert_mode = st.selectbox("Alert definition", ["Standard", "Momentum-gated"])
alert_col = "alert_flag_standard" if alert_mode == "Standard" else "alert_flag_momentum_gated"''',
        '''    alert_mode = st.selectbox("Alert definition", ["Standard", "Momentum-gated"])
    st.divider()
    st.subheader("Optional fresh inference")
    st.caption(
        "Runs scripts/run_checkpoint_inference.py (frozen five-seed Control A ensemble, CPU, "
        "~37 s measured on this machine) and writes outputs/model_d/dashboard_generated_inference.csv. "
        "Results appear only in the 'Fresh inference' tab; stored master predictions stay the default everywhere."
    )
    if st.button("Run checkpoint inference now", key="run_inference_btn"):
        with st.spinner("Running frozen five-seed checkpoint inference (~37 s measured on this machine)..."):
            _proc = subprocess.run(
                [sys.executable, str(INFERENCE_SCRIPT), "--output", str(GEN_INFER_CSV)],
                cwd=str(ROOT), capture_output=True, text=True, timeout=3600,
            )
        if _proc.returncode != 0:
            st.session_state["gen_status"] = "failed"
            st.session_state["gen_error"] = (_proc.stderr or _proc.stdout or "").strip()[-2000:]
            st.error("Inference failed - stored master predictions remain in use. See the 'Fresh inference' tab.")
        else:
            st.session_state["gen_status"] = "done"
            st.session_state.pop("gen_error", None)

alert_col = "alert_flag_standard" if alert_mode == "Standard" else "alert_flag_momentum_gated"''',
    ),
], "app.py task2/3 part A")

print("PATCH T2A COMPLETE")
