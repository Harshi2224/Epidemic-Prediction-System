#!/usr/bin/env python3
"""
OneHealth-LLM: Final Dynamic Early-Warning System Terminal Demonstration
Upgraded & Synchronized with ModelDPostProcessor & 5-Seed Control A Ensemble.
"""

import sys
from pathlib import Path
import pandas as pd

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parent.parent
MASTER_CSV = REPO_ROOT / "data" / "processed" / "model_d" / "model_d_test_predictions_calibrated_master.csv"
DECISION_CSV = REPO_ROOT / "data" / "processed" / "decision_intelligence" / "decision_evidence_bundles_calibrated.csv"

def main():
    print('=' * 75)
    print('   ONEHEALTH-LLM: FINAL DYNAMIC EARLY-WARNING & DECISION SUPPORT SYSTEM')
    print('   Target Architecture: Spatiotemporal HGT + Latent GRU (5-Seed Control A)')
    print('   Decision Engine: Country-Calibrated Post-Processor (Universal tau* = 0.50)')
    print('=' * 75)

    if not MASTER_CSV.exists() or not DECISION_CSV.exists():
        print('[ERROR] Master calibrated artifacts not found.')
        return

    df_m = pd.read_csv(MASTER_CSV)
    df_d = pd.read_csv(DECISION_CSV)

    print(f'\n[System Status]:')
    print(f'  Total Prospective Test Observations: {len(df_m):,} region-weeks (168 regions x 84 weeks)')
    print(f'  Universal Decision Boundary:         0.500 across all 4 countries')
    print(f'  Calibrated Alerts Cleared:           {len(df_d):,} actionable warnings (HIGH/CRITICAL)')

    print('\n' + '-' * 75)
    print('REPRESENTATIVE ACTIONABLE EARLY-WARNING ALERTS ACROSS ALL 4 COUNTRIES')
    print('-' * 75)

    for c in ['IN', 'VN', 'USA', 'NL']: 
        sub = df_d[df_d['country'] == c]
        if sub.empty:
            continue
        row = sub.sort_values('prob_norm_0_1', ascending=False).iloc[0]
        print(f'\n>> COUNTRY: {row["country"]} | REGION: {row["region_name"]} ({row["week_date"]})')
        print(f'   Risk Score:      {row["prob_norm_0_1"]:.4f} [{row["risk_tier"]}] (Raw Prob: {row["prob_raw"]:.4f})')
        print(f'   Uncertainty:     σ = {row["uncertainty_sigma"]:.4f} ({row["confidence_rating"]})')
        print(f'   Primary Driver:  {row["primary_driver"]} (Attribution: {row["primary_driver_attr"]:+.4f})')
        print(f'   Env. Trigger:    {row["environmental_trigger"]} (Attribution: {row["environmental_trigger_attr"]:+.4f})')
        spill = str(row["bordering_spillover_regions"]) if pd.notna(row["bordering_spillover_regions"]) else "None immediately adjacent"
        print(f'   Spillover Watch: Bordering checkpoints with {spill[:60]}...')
        print(f'   Regulatory Body: {row["regulatory_framework"]}')
        print(f'   Directive:       {str(row["containment_directive"])[:95]}...')

    print('\n' + '=' * 75)
    print('END OF SYNCHRONIZED DEMONSTRATION')
    print('=' * 75)

if __name__ == '__main__':
    main()