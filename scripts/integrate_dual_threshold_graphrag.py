"""
Integrates the Dual-Threshold Alerts & GraphRAG action plan card into app.py.
"""
from pathlib import Path
import re

APP_PATH = Path("app.py")

with open(APP_PATH, "r", encoding="utf-8") as f:
    text = f.read()

# 1. Add import
if "retrieve_graphrag_action_plan" not in text:
    text = text.replace(
        "from src.serving.verification_engine import (",
        "from src.serving.graph_rag_engine import (\n    evaluate_dual_threshold_alert,\n    retrieve_graphrag_action_plan\n)\nfrom src.serving.verification_engine import ("
    )

# 2. Insert the Dual-Threshold Alerts & GraphRAG card in Regional risk & assessment
target_block = """                if is_alert:
                    st.error(
                        f"🚨 **ACTIONABLE EARLY-WARNING ALERT CLEARED** — Risk score ({score:.1f}/100) crosses the operational decision threshold. "
                        f"Mandatory biosecurity directive: {row.get('containment_directive', 'Escalate veterinary surveillance and apply authorized biosecurity measures.')}"
                    )
                if spill:
                    st.warning(
                        f"⚠️ **Spatial Spillover Watch**: Adjacent 1-hop border region has an active warning. "
                        f"Directive: {row.get('spatial_spillover_directive', 'Inspect inter-district transport at boundary crossings.')}"
                    )"""

card_code = """                # =====================================================================
                # DUAL-THRESHOLD ALERTS & GRAPHRAG RETRIEVAL (WHO & WOAH MANUALS)
                # =====================================================================
                p_driver = clean_text(row.get("primary_driver"), "vet_outbreak_lag1w")
                e_trigger = clean_text(row.get("environmental_trigger"), "wind_speed_mean_ms")
                graphrag_data = retrieve_graphrag_action_plan(
                    risk_score=score,
                    country=selected_country,
                    region_name=clean_text(row.get("display_region")),
                    primary_driver=p_driver,
                    env_trigger=e_trigger
                )
                dt_alert = graphrag_data["alert"]

                actions_html = "".join([
                    f"<div style='background:#111827; padding:8px 12px; border-radius:6px; border:1px solid #1e293b; margin-top:6px;'>"
                    f"<span style='color:#38bdf8; font-weight:bold; font-size:0.82rem;'>[{act['priority']}]</span> "
                    f"<b style='color:#f8fafc; font-size:0.9rem;'>{act['action']}</b> "
                    f"<span style='color:#64748b; font-size:0.78rem;'>({act['authority']})</span>"
                    f"<div style='color:#94a3b8; font-size:0.84rem; margin-top:2px;'>{act['details']}</div>"
                    f"</div>"
                    for act in graphrag_data["actions"]
                ])

                st.markdown(
                    f\"\"\"
                    <div class="section-card" style="border-left: 5px solid {'#ef4444' if dt_alert['tier_code'] == 'CONTAINMENT' else ('#f59e0b' if dt_alert['tier_code'] == 'EARLY_WARNING' else '#10b981')}; margin: 1rem 0;">
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                            <div style="font-size:1.1rem; font-weight:700; color:#f8fafc;">
                                {dt_alert['status_icon']} Dual-Threshold Alert: {dt_alert['tier_name']} (Threshold: {dt_alert['threshold']})
                            </div>
                            <span class="badge {dt_alert['badge_class']}">{dt_alert['tier_name']}</span>
                        </div>
                        <p style="margin:0 0 10px 0; color:#cbd5e1; font-size:0.92rem;">
                            {dt_alert['summary']}
                        </p>
                        <div style="background:rgba(56, 189, 248, 0.06); padding:12px 14px; border-radius:8px; border:1px solid rgba(56, 189, 248, 0.2);">
                            <div style="font-weight:700; color:#38bdf8; font-size:0.82rem; text-transform:uppercase; letter-spacing:0.05em; margin-bottom:4px;">
                                🤖 GraphRAG Instant Action Plan (Retrieved from WHO & WOAH Safety Manuals)
                            </div>
                            <div style="font-size:0.85rem; color:#94a3b8; margin-bottom:6px;">
                                Automatically searched official <b>World Health Organization (WHO)</b> and <b>WOAH Terrestrial Manuals</b> mapped to regional graph entities:
                            </div>
                            {actions_html}
                        </div>
                    </div>
                    \"\"\",
                    unsafe_allow_html=True
                )

                if spill:
                    st.warning(
                        f"⚠️ **Spatial Spillover Watch**: Adjacent 1-hop border region has an active warning. "
                        f"Directive: {row.get('spatial_spillover_directive', 'Inspect inter-district transport at boundary crossings.')}"
                    )"""

if target_block in text:
    text = text.replace(target_block, card_code, 1)
    with open(APP_PATH, "w", encoding="utf-8") as f:
        f.write(text)
    print("Dual-Threshold & GraphRAG card integrated successfully into app.py!")
else:
    print("Target block not found exactly in text.")
