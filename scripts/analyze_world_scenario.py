import pandas as pd

df = pd.read_csv('outputs/model_d/dynamic_inference_results.csv')
print("=== RISK TIER BREAKDOWN BY COUNTRY ===")
print(pd.crosstab(df['country'], df['risk_tier']))

print("\n=== HIGHEST RISK REGIONS (TOP 12) ===")
cols = ['country', 'region_name', 'prob_raw', 'prob_norm_0_1', 'risk_tier', 'uncertainty_sigma', 'primary_driver', 'environmental_trigger']
top = df.sort_values('prob_norm_0_1', ascending=False).head(12)
print(top[cols].to_string(index=False))

print("\n=== HIGH / CRITICAL ALERTS COUNT PER COUNTRY ===")
for c, sub in df.groupby('country'):
    alerts = (sub['alert_flag'] == True).sum()
    crit = (sub['risk_tier'] == 'CRITICAL').sum()
    high = (sub['risk_tier'] == 'HIGH').sum()
    print(f"{c}: {alerts}/{len(sub)} alerts (Critical={crit}, High={high})")
    print(f"   Top drivers: {sub['primary_driver'].value_counts().head(2).to_dict()}")
    print(f"   Top env triggers: {sub['environmental_trigger'].value_counts().head(2).to_dict()}")
