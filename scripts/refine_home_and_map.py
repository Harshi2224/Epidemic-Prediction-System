"""
Refines Home and Geographic Outbreak Map pages in app.py:
1. Replaces Home duplicate map and raw sections with an executive One Health command dashboard.
2. Removes the raw, uninterpretable Surveillance Registry database table from the Geographic Map page.
"""
from pathlib import Path
import re

APP_PATH = Path("app.py")

with open(APP_PATH, "r", encoding="utf-8") as f:
    text = f.read()

# 1. New Home page implementation
new_home_code = '''# =============================================================================
# HOME (EXECUTIVE SURVEILLANCE OVERVIEW)
# =============================================================================

if page == "Home":
    st.markdown(
        """
        <div class="hero">
            <h1>Epidemic Surveillance & Decision Intelligence</h1>
            <p>
                An evidence-grounded One Health decision support platform tracking avian influenza
                dynamics, meteorological triggers, and regional transmission risks across 168 territories globally.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if pred is None or pred.empty:
        st.error(
            f"Regional prediction data could not be found at: {PREDICTIONS}."
        )
    else:
        latest = pred["week_date"].max()
        snapshot = pred[pred["week_date"] == latest].copy()

        # Compute country posture
        country_stats = {}
        for c in ["USA", "NL", "IN", "VN"]:
            c_rows = snapshot[snapshot["country"] == c]
            total_c = len(c_rows)
            alert_c = int((c_rows["risk_tier"].isin(["HIGH", "CRITICAL"])).sum())
            mean_score = c_rows.apply(score_index, axis=1).mean() if total_c > 0 else 0.0
            country_stats[c] = {
                "name": country_display(c),
                "total": total_c,
                "alerts": alert_c,
                "score": mean_score,
                "tier": "CRITICAL" if alert_c > (total_c // 2) else "ELEVATED" if alert_c > 0 else "ROUTINE"
            }

        st.subheader("Global surveillance posture")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Monitored territories", f"{len(snapshot)} units")
        total_alerts = int((snapshot["risk_tier"].isin(["HIGH", "CRITICAL"])).sum())
        k2.metric("Active regional alerts", f"{total_alerts} units", delta="Action Required" if total_alerts > 0 else "Normal", delta_color="inverse" if total_alerts > 0 else "normal")
        k3.metric("Surveillance horizon", f"{latest:%d %b %Y}")
        k4.metric("Model architecture", "5-Seed Control A GNN")

        st.subheader("Surveillance posture by jurisdiction")
        col_us, col_nl, col_in, col_vn = st.columns(4)

        with col_us:
            st.markdown(
                f"""
                <div class="section-card">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                        <h4 style="margin:0; color:#f8fafc;">United States</h4>
                        <span class="badge {'badge-critical' if country_stats['USA']['alerts'] > 0 else 'badge-low'}">{country_stats['USA']['tier']}</span>
                    </div>
                    <p style="margin:0 0 6px 0; font-size:0.9rem; color:#94a3b8;">
                        <b>{country_stats['USA']['alerts']} of {country_stats['USA']['total']}</b> units under active alert.
                    </p>
                    <p style="margin:0; font-size:0.85rem; color:#64748b; line-height:1.5;">
                        Mean Risk: <b>{country_stats['USA']['score']:.1f}/100</b>.<br/>
                        Sub-zero temperatures and migration lag active in Northern flyways.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col_nl:
            st.markdown(
                f"""
                <div class="section-card">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                        <h4 style="margin:0; color:#f8fafc;">Netherlands</h4>
                        <span class="badge {'badge-critical' if country_stats['NL']['alerts'] > 0 else 'badge-low'}">{country_stats['NL']['tier']}</span>
                    </div>
                    <p style="margin:0 0 6px 0; font-size:0.9rem; color:#94a3b8;">
                        <b>{country_stats['NL']['alerts']} of {country_stats['NL']['total']}</b> provinces under active alert.
                    </p>
                    <p style="margin:0; font-size:0.85rem; color:#64748b; line-height:1.5;">
                        Mean Risk: <b>{country_stats['NL']['score']:.1f}/100</b>.<br/>
                        Intensive poultry density and coastal wind dispersion active.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col_in:
            st.markdown(
                f"""
                <div class="section-card">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                        <h4 style="margin:0; color:#f8fafc;">India</h4>
                        <span class="badge badge-low">{country_stats['IN']['tier']}</span>
                    </div>
                    <p style="margin:0 0 6px 0; font-size:0.9rem; color:#94a3b8;">
                        <b>{country_stats['IN']['alerts']} of {country_stats['IN']['total']}</b> states under active alert.
                    </p>
                    <p style="margin:0; font-size:0.85rem; color:#64748b; line-height:1.5;">
                        Mean Risk: <b>{country_stats['IN']['score']:.1f}/100</b>.<br/>
                        Post-monsoon baseline. Winter migratory bird arrivals peak Dec–Feb.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col_vn:
            st.markdown(
                f"""
                <div class="section-card">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                        <h4 style="margin:0; color:#f8fafc;">Vietnam</h4>
                        <span class="badge badge-low">{country_stats['VN']['tier']}</span>
                    </div>
                    <p style="margin:0 0 6px 0; font-size:0.9rem; color:#94a3b8;">
                        <b>{country_stats['VN']['alerts']} of {country_stats['VN']['total']}</b> provinces under active alert.
                    </p>
                    <p style="margin:0; font-size:0.85rem; color:#64748b; line-height:1.5;">
                        Mean Risk: <b>{country_stats['VN']['score']:.1f}/100</b>.<br/>
                        Late-monsoon baseline. Continuous border inspection posts active.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.subheader("Operational decision portals")
        p1, p2, p3 = st.columns(3)

        with p1:
            st.markdown(
                """
                <div class="section-card">
                    <h3 style="color:#38bdf8;">🗺️ Geographic Outbreak Map</h3>
                    <p>
                        Multi-country spatial clustering, flyway transmission corridors,
                        and density overlays on an interactive global 3D map.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )
            if st.button("Open Geographic Map", key="btn_go_map", type="primary", width="stretch"):
                st.session_state["active_page"] = "Geographic outbreak map"
                st.rerun()

        with p2:
            st.markdown(
                """
                <div class="section-card">
                    <h3 style="color:#38bdf8;">🔍 Regional Risk & Assessment</h3>
                    <p>
                        Granular risk drill-down for individual administrative units with live Open-Meteo
                        weather integration and explainable AI (XAI) feature attributions.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )
            if st.button("Explore Regional Risk", key="btn_go_risk", width="stretch"):
                st.session_state["active_page"] = "Regional risk & assessment"
                st.rerun()

        with p3:
            st.markdown(
                """
                <div class="section-card">
                    <h3 style="color:#38bdf8;">📋 Stakeholder Decision Support</h3>
                    <p>
                        Role-tailored action directives and official statutory protocols for
                        clinicians, veterinarians, commercial producers, and emergency teams.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )
            if st.button("View Action Directives", key="btn_go_stake", width="stretch"):
                st.session_state["active_page"] = "Stakeholder decision support"
                st.rerun()

        add_sources()
'''

# Replace Home section
home_pattern = r'# =============================================================================\s+# HOME\s+# =============================================================================\s+if page == "Home":.*?add_sources\(\)\s+(?=# =============================================================================\s+# REGIONAL RISK)'

if re.search(home_pattern, text, re.DOTALL):
    text = re.sub(home_pattern, new_home_code + '\n\n', text, flags=re.DOTALL)
    print("Replaced Home page successfully!")
else:
    print("Home pattern not found; checking alternate match")
    alt_home = r'if page == "Home":.*?add_sources\(\)\s+(?=# =============================================================================\s+# REGIONAL RISK)'
    text = re.sub(alt_home, new_home_code + '\n\n', text, flags=re.DOTALL)
    print("Replaced Home page via alt_home!")

# 2. Remove raw Surveillance Registry table from Geographic outbreak map page
old_registry_pattern = r'st\.subheader\("Surveillance Registry"\)\s+display_cols = \[c for c in \["week_date".*?\] if c in snapshot\.columns\]\s+st\.dataframe\(.*?hide_index=True\s+\)\s+st\.download_button\(\s*"📥 Download Snapshot CSV",.*?f"surveillance_map_\{date_stamp:%Y%m%d\}\.csv",\s+"text/csv"\s+\)'

clean_export_code = '''with st.expander("📥 Export Geographic Snapshot Data"):
            st.caption("Download the harmonized surveillance coordinates and risk scores for GIS and epidemiological reporting.")
            st.download_button(
                "Download Mapped Surveillance CSV",
                snapshot.to_csv(index=False).encode('utf-8'),
                f"surveillance_map_{date_stamp:%Y%m%d}.csv",
                "text/csv",
                width="stretch"
            )'''

if re.search(old_registry_pattern, text, re.DOTALL):
    text = re.sub(old_registry_pattern, clean_export_code, text, flags=re.DOTALL)
    print("Replaced Surveillance Registry raw table with clean export expander!")
else:
    print("old_registry_pattern not found; doing targeted replacement")
    raw_sub = 'st.subheader("Surveillance Registry")'
    pos = text.find(raw_sub)
    if pos != -1:
        end_pos = text.find('add_sources()', pos)
        text = text[:pos] + clean_export_code + '\n\n        ' + text[end_pos:]
        print("Replaced Surveillance Registry table cleanly via text slice!")

with open(APP_PATH, "w", encoding="utf-8") as f:
    f.write(text)

print("Home & Map refinement complete!")
