"""
Removes backend AI jargon (GraphRAG, knowledge graph traversal labels) from the UI.
Replaces it with a clean, professional operational alert banner suitable for
field clinicians, veterinarians, and emergency coordinators.
"""
from pathlib import Path
import re

APP_PATH = Path("app.py")

with open(APP_PATH, "r", encoding="utf-8") as f:
    text = f.read()

old_block = """                # =====================================================================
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
                )"""

clean_alert_banner = """                # =====================================================================
                # OPERATIONAL ALERT STATUS (20% EARLY WARNING / 50% CONTAINMENT)
                # =====================================================================
                if score >= 50.0:
                    st.error(
                        f"🚨 **HIGH-STAKES CONTAINMENT ALERT (≥ 50% Threshold)** — Regional risk score is {score:.1f}/100. "
                        f"Immediate statutory containment and 10 km poultry movement freeze active. "
                        f"Mandated Directive: {row.get('containment_directive', 'Activate emergency veterinary containment protocols.')}"
                    )
                elif score >= 20.0:
                    st.warning(
                        f"🟡 **EARLY WARNING ALERT (≥ 20% Threshold)** — Regional risk score is {score:.1f}/100. "
                        f"Pre-emptive surveillance zone active. Intensify clinical inspections, wild bird monitoring, and farm biosecurity."
                    )
                else:
                    st.success(
                        f"🟢 **ROUTINE SURVEILLANCE (< 20% Threshold)** — Regional risk score is {score:.1f}/100. "
                        f"No active movement restrictions. Maintain standard passive flock health reporting."
                    )"""

if old_block in text:
    text = text.replace(old_block, clean_alert_banner, 1)
    with open(APP_PATH, "w", encoding="utf-8") as f:
        f.write(text)
    print("Replaced backend GraphRAG jargon with clean operational alert banners!")
else:
    print("old_block not found exactly.")
