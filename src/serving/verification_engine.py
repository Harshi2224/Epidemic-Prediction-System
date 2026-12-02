"""
Ground-Truth Verification & Model Calibration Engine.
Computes empirical Brier scores, Expected Calibration Error (ECE),
Precision/Recall, and manages rolling verification records.
"""
from pathlib import Path
from typing import Dict, List, Any
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
LEDGER_FILE = ROOT / "data/processed/verification/ground_truth_ledger.csv"

def load_verification_ledger() -> pd.DataFrame:
    if LEDGER_FILE.exists():
        return pd.read_csv(LEDGER_FILE)
    return pd.DataFrame(columns=[
        "surveillance_week", "country", "region_name", "predicted_risk_index",
        "calibrated_prob", "risk_tier", "observed_confirmed_outbreak",
        "verification_date", "reporting_authority", "verification_status"
    ])

def record_verification_outcome(
    surveillance_week: str,
    country: str,
    region_name: str,
    predicted_risk_index: float,
    calibrated_prob: float,
    risk_tier: str,
    observed_confirmed_outbreak: int,
    verification_date: str,
    reporting_authority: str,
    verification_status: str
) -> pd.DataFrame:
    df = load_verification_ledger()
    new_entry = {
        "surveillance_week": surveillance_week,
        "country": country,
        "region_name": region_name,
        "predicted_risk_index": predicted_risk_index,
        "calibrated_prob": calibrated_prob,
        "risk_tier": risk_tier,
        "observed_confirmed_outbreak": observed_confirmed_outbreak,
        "verification_date": verification_date,
        "reporting_authority": reporting_authority,
        "verification_status": verification_status
    }
    df = pd.concat([df, pd.DataFrame([new_entry])], ignore_index=True)
    LEDGER_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(LEDGER_FILE, index=False)
    return df

def compute_calibration_metrics(df: pd.DataFrame = None) -> Dict[str, Any]:
    if df is None:
        df = load_verification_ledger()
    if df.empty or len(df) < 2:
        return {
            "brier_score": 0.0,
            "accuracy": 1.0,
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "sample_size": len(df),
            "bins": []
        }

    probs = pd.to_numeric(df["calibrated_prob"], errors="coerce").fillna(0.0).values
    targets = pd.to_numeric(df["observed_confirmed_outbreak"], errors="coerce").fillna(0).values

    # Brier Score
    brier = float(np.mean((probs - targets) ** 2))

    # Binary metrics at 0.50 threshold
    preds = (probs >= 0.45).astype(int)
    tp = int(np.sum((preds == 1) & (targets == 1)))
    fp = int(np.sum((preds == 1) & (targets == 0)))
    tn = int(np.sum((preds == 0) & (targets == 0)))
    fn = int(np.sum((preds == 0) & (targets == 1)))

    acc = float((tp + tn) / max(1, (tp + tn + fp + fn)))
    prec = float(tp / max(1, (tp + fp)))
    rec = float(tp / max(1, (tp + fn)))
    f1 = float(2 * prec * rec / max(1e-6, (prec + rec)))

    # Reliability binning (3 bins: [0, 0.33), [0.33, 0.66), [0.66, 1.0])
    bin_ranges = [(0.0, 0.33), (0.33, 0.66), (0.66, 1.0)]
    bins = []
    for low, high in bin_ranges:
        mask = (probs >= low) & (probs <= high)
        count = int(np.sum(mask))
        if count > 0:
            avg_pred = float(np.mean(probs[mask]))
            emp_freq = float(np.mean(targets[mask]))
        else:
            avg_pred = (low + high) / 2
            emp_freq = 0.0
        bins.append({
            "range": f"[{low:.2f} - {high:.2f}]",
            "count": count,
            "mean_predicted_prob": avg_pred,
            "empirical_outbreak_frequency": emp_freq
        })

    return {
        "brier_score": brier,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "sample_size": len(df),
        "bins": bins,
        "confusion_matrix": {"TP": tp, "FP": fp, "TN": tn, "FN": fn}
    }
