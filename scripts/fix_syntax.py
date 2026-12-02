"""Fixes the multi-line string escaping in app.py"""
with open('app.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()

new_lines = []
skip = False

for i, line in enumerate(lines):
    if "sec1 = f\"**1. What is the current estimated risk?**" in line:
        # replace lines from here up to full_nl_report
        replacement = '''                        sec1 = (
                            f"**1. What is the current estimated risk?**\\n"
                            f"For **{rep_area} ({rep_country})** during the observation week of **{rep_period}**, the calibrated epidemic risk index is **{rep_score:.1f}/100** (calibrated probability: **{rep_raw:.3f}**, risk category: **{rep_risk_tier}**). "
                            f"This represents an operational indicator for secondary avian-to-avian poultry incursion and spatial spillover."
                        )
                        sec2 = (
                            f"**2. What changed compared with baseline?**\\n"
                            f"Telemetry indicates shifts in key environmental and surveillance indicators: primary temporal momentum is governed by `{rep_p_driver}`, accompanied by environmental conditions flagged by `{rep_e_trigger}`. Observed meteorological measurements have been cross-checked against the 1991–2020 ERA5 climatological baseline."
                        )
                        sec3 = (
                            f"**3. Why did the model flag this area?**\\n"
                            f"The 5-seed Control A GNN ensemble flagged this surveillance unit primarily due to **{rep_p_driver}** (temporal memory and regional transmission) and **{rep_e_trigger}** (atmospheric transport and aerosol stability). "
                            f"*Critical scientific distinction:* These attributions reflect input gradient saliency (Input × Gradient) of the neural network and describe statistical association. They do not constitute biological proof of causality."
                        )
                        sec4 = (
                            f"**4. What is uncertain?**\\n"
                            f"Epistemic model uncertainty across independent ensemble seeds is $\\\\sigma = \\\\pm {rep_sigma:.4f}$ (95% CI: [{max(0, rep_raw - 1.96*rep_sigma):.3f}, {min(1, rep_raw + 1.96*rep_sigma):.3f}]). Data coverage for this observation is 100% for meteorological reanalysis; wild bird telemetry and backyard flock reporting carry standard operational latency."
                        )
                        sec5 = (
                            f"**5. What should happen next?**\\n"
                            f"Under **{rep_framework}**, the recommended action priority is **`{prio}`**.\\n"
                            f"- *Mandated Directive:* {rep_directive}\\n"
                            f"- Contact the designated district veterinary officer or national authority prior to imposing statutory public-health restrictions."
                        )
                        sec6 = (
                            f"**6. Where did the information come from?**\\n"
                            f"- Meteorological data: Open-Meteo ERA5 Reanalysis & High-Resolution Numerical Weather Prediction.\\n"
                            f"- Surveillance records: Official national veterinary bulletins & FAO EMPRES-i registry.\\n"
                            f"- Model engine: 5-seed Heterogeneous Graph Transformer (Model D Control A, checkpoint v1.0).\\n"
                            f"- Report generation timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S UTC')}."
                        )
                        full_nl_report = f"{sec1}\\n\\n{sec2}\\n\\n{sec3}\\n\\n{sec4}\\n\\n{sec5}\\n\\n{sec6}"
'''
        new_lines.append(replacement)
        skip = True
    elif skip:
        if 'st.markdown(full_nl_report)' in line:
            new_lines.append(line)
            skip = False
    else:
        new_lines.append(line)

with open('app.py', 'w', encoding='utf-8') as f:
    f.writelines(new_lines)

print("Fixed syntax in app.py successfully!")
