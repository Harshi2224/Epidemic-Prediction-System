"""
Integrates the Ground-Truth Verification and Model Calibration Engine into app.py.
"""
from pathlib import Path
import re

APP_PATH = Path("app.py")

with open(APP_PATH, "r", encoding="utf-8") as f:
    text = f.read()

# 1. Add import
import_stmt = """from src.serving.verification_engine import (
    load_verification_ledger,
    record_verification_outcome,
    compute_calibration_metrics
)"""

if "compute_calibration_metrics" not in text:
    text = text.replace(
        "from src.serving.scenario_engine import (",
        f"{import_stmt}\nfrom src.serving.scenario_engine import ("
    )

# 2. Add verification module inside Reports & research before Interpretation safeguards
verification_code = '''        # =========================================================================
        # GROUND-TRUTH VERIFICATION & MODEL CALIBRATION ENGINE
        # =========================================================================
        st.subheader("Ground-truth verification & model calibration")
        st.caption("Continuous evaluation of model calibration and operational accuracy against verified laboratory outcomes.")

        ledger_df = load_verification_ledger()
        cal_metrics = compute_calibration_metrics(ledger_df)

        vk1, vk2, vk3, vk4 = st.columns(4)
        vk1.metric("Brier Calibration Score", f"{cal_metrics['brier_score']:.4f}", help="Lower is better (0.0 = perfect probabilistic calibration)")
        vk2.metric("Empirical Accuracy", f"{(cal_metrics['accuracy'] * 100):.1f}%")
        vk3.metric("Model Precision", f"{(cal_metrics['precision'] * 100):.1f}%", help="True positives over all alerted cases")
        vk4.metric("Model Recall (Sensitivity)", f"{(cal_metrics['recall'] * 100):.1f}%", help="Proportion of actual outbreaks correctly alerted")

        st.markdown("#### Probability Calibration & Reliability Bins")
        bin_df = pd.DataFrame(cal_metrics["bins"])
        if not bin_df.empty:
            st.dataframe(bin_df.rename(columns={
                "range": "Predicted Probability Range",
                "count": "Sample Count",
                "mean_predicted_prob": "Mean Predicted Probability",
                "empirical_outbreak_frequency": "Observed Confirmation Frequency"
            }), width="stretch", hide_index=True)

        st.markdown("#### Verified Surveillance Outcome Ledger")
        st.dataframe(ledger_df[["surveillance_week", "country", "region_name", "predicted_risk_index", "risk_tier", "observed_confirmed_outbreak", "reporting_authority", "verification_status"]], width="stretch", hide_index=True)

        with st.expander("✍️ Record New Laboratory Verification Outcome"):
            st.caption("Add post-prediction confirmed laboratory findings to update the continuous calibration ledger.")
            with st.form("form_record_verification"):
                f_c1, f_c2 = st.columns(2)
                v_week = f_c1.text_input("Surveillance Week (YYYY-MM-DD)", value="2026-10-26")
                v_country = f_c1.selectbox("Country", ["USA", "NL", "IN", "VN"])
                v_region = f_c2.text_input("Region / Territory Name", value="North Dakota")
                v_score = f_c2.number_input("Predicted Risk Index (0-100)", value=94.2, min_value=0.0, max_value=100.0)

                f_c3, f_c4 = st.columns(2)
                v_prob = f_c3.number_input("Calibrated Probability", value=0.51, min_value=0.0, max_value=1.0)
                v_tier = f_c3.selectbox("Risk Category", ["LOW", "MODERATE", "HIGH", "CRITICAL"])
                v_outcome_opt = f_c4.selectbox("Confirmed Laboratory Finding", ["Confirmed Incursion (Positive)", "No Incursion (Negative)"])
                v_outcome = 1 if "Positive" in v_outcome_opt else 0
                v_auth = f_c4.text_input("Verifying Authority / Reference Lab", value="USDA APHIS NVSL Ames")

                v_submit = st.form_submit_button("Record Official Finding in Ledger", type="primary", width="stretch")
                if v_submit:
                    record_verification_outcome(
                        surveillance_week=v_week,
                        country=v_country,
                        region_name=v_region,
                        predicted_risk_index=v_score,
                        calibrated_prob=v_prob,
                        risk_tier=v_tier,
                        observed_confirmed_outbreak=v_outcome,
                        verification_date=datetime.now().strftime("%Y-%m-%d"),
                        reporting_authority=v_auth,
                        verification_status="CONFIRMED_POSITIVE" if v_outcome == 1 else "CONFIRMED_NEGATIVE"
                    )
                    st.success(f"Verification outcome recorded for {v_region} ({v_country})! Calibration metrics updated.")
                    st.rerun()

        st.subheader("Interpretation safeguards")'''

text = text.replace('st.subheader("Interpretation safeguards")', verification_code, 1)

with open(APP_PATH, "w", encoding="utf-8") as f:
    f.write(text)

print("Verification engine integrated successfully into app.py!")
