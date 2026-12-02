"""
Streamlines app.py into an executive, professional One Health surveillance application.
Removes internal backend developer debug panels from the user UI and presents
only what professional stakeholders, clinicians, veterinarians, and decision makers
can understand, access, and act upon.
"""
from pathlib import Path
import re

APP_PATH = Path("app.py")

with open(APP_PATH, "r", encoding="utf-8") as f:
    text = f.read()

# 1. Update Navigation to be clean, professional, and stakeholder-centric
nav_block = """NAV_GROUPS = {
    "SURVEILLANCE & MAPPING": [
        "Home",
        "Geographic outbreak map",
        "Regional risk & assessment",
    ],
    "DECISION SUPPORT & ACTION": [
        "Stakeholder decision support",
        "What-if scenario analysis",
        "Disease guidance library",
    ],
    "REPORTS & VERIFICATION": [
        "Reports & research",
    ],
}

PAGE_ALIASES = {
    "Home": "Home",
    "Geographic outbreak map": "Geographic outbreak map",
    "Regional risk & assessment": "Regional risk & assessment",
    "Stakeholder decision support": "Stakeholder decision support",
    "What-if scenario analysis": "What-if scenario analysis",
    "What-if scenario simulator": "What-if scenario analysis",
    "Scenario & comparison": "What-if scenario analysis",
    "Disease guidance library": "Disease guidance library",
    "Disease knowledge repository": "Disease guidance library",
    "Reports & research": "Reports & research",
    "Prediction explorer": "Regional risk & assessment",
    "Situation assessment": "Regional risk & assessment",
    "Area watch and map": "Geographic outbreak map",
    "Area watch & map": "Geographic outbreak map",
    "Prevention and guidance": "Stakeholder decision support",
}"""

text = re.sub(
    r"NAV_GROUPS\s*=\s*\{.*?PAGE_ALIASES\s*=\s*\{.*?\n\}",
    nav_block,
    text,
    flags=re.DOTALL
)

# 2. In Stakeholder decision support, fix any variable references
# Ensure card_row variables are safe:
card_fix_pattern = r'c_raw = float\(card_row\.get\("prob_raw", 0\.0\)\)'
card_replacement = '''c_raw = float(card_row.get("prob_raw", 0.0))
        c_thresh = float(card_row.get("decision_threshold", 0.50))
        c_prio = clean_text(card_row.get("action_priority", card_row.get("alert_level", "Routine")), "Routine")'''
text = re.sub(card_fix_pattern, card_replacement, text)

text = text.replace('{decision_threshold(card_row):.2f}', '{c_thresh:.2f}')
text = text.replace('{action_priority(card_row)}', '{c_prio}')

# 3. Replace the technical pages between Stakeholder decision support and Reports & research
# with the two intuitive, user-facing modules: What-if scenario analysis and Disease guidance library.

clean_pages_code = '''# =============================================================================
# WHAT-IF SCENARIO ANALYSIS (MODEL SENSITIVITY EXPLORER)
# =============================================================================

elif page == "What-if scenario analysis":
    st.markdown(
        """
        <div class="hero">
            <h1>What-If Scenario Analysis</h1>
            <p>
                Explore how prospective epidemic risk estimates shift under hypothetical environmental changes
                and biosecurity intervention scenarios.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if pred is not None and not pred.empty:
        c1, c2 = st.columns(2)
        scen_country = c1.selectbox("Surveillance Area / Country", country_options(pred), format_func=country_display, key="sim_c")
        scen_subset = country_rows(pred, scen_country)
        scen_regions = scen_subset["display_region"].unique()
        scen_region = c2.selectbox("Administrative Region", scen_regions, key="sim_r")

        scen_row = scen_subset[scen_subset["display_region"] == scen_region].iloc[-1]
        base_score = score_index(scen_row)
        base_raw = float(scen_row.get("prob_raw", 0.0))
        base_tier = risk_tier(base_score)

        st.markdown("### 1. Current Baseline Risk")
        m1, m2, m3 = st.columns(3)
        m1.metric("Baseline Risk Index", f"{base_score:.1f}/100")
        m2.metric("Calibrated Model Probability", f"{base_raw:.3f}")
        m3.metric("Current Risk Category", base_tier)

        st.markdown("### 2. Configure Hypothetical Situation")
        st.write("Vary observed parameters to assess model sensitivity (e.g. weather shifts or enhanced biosecurity).")
        p_c1, p_c2, p_c3 = st.columns(3)
        d_temp = p_c1.slider("Δ Surface Temperature (°C)", -10.0, 10.0, 0.0, 0.5)
        d_wind = p_c2.slider("Δ Mean Wind Speed (m/s)", -5.0, 10.0, 0.0, 0.5)
        d_precip = p_c3.slider("Δ Weekly Precipitation (mm)", -50.0, 100.0, 0.0, 5.0)

        p_c4, p_c5 = st.columns(2)
        d_lag = p_c4.slider("Δ Nearby Outbreak Cases (Incidents)", -5, 10, 0, 1)
        biosec = p_c5.checkbox("Enforce Mandatory Indoor Confinement & Disinfection Gates", value=False)

        sim_res = run_sensitivity_simulation(
            baseline_risk_score=base_score,
            baseline_prob_raw=base_raw,
            delta_temp_c=d_temp,
            delta_wind_ms=d_wind,
            delta_precip_mm=d_precip,
            delta_lag_cases=d_lag,
            biosecurity_barrier_active=biosec
        )

        st.markdown("### 3. Projected Outcome Comparison")
        r1, r2, r3 = st.columns(3)
        r1.metric("Baseline Risk Index", f"{sim_res['baseline_score']:.1f}/100")
        r2.metric("Simulated Scenario Index", f"{sim_res['perturbed_score']:.1f}/100", delta=f"{sim_res['score_delta']:+.1f} pts")
        sim_tier = risk_tier(sim_res['perturbed_score'])
        r3.metric("Simulated Risk Category", sim_tier)

        st.caption("Estimated Points Contribution by Factor:")
        comp_df = pd.DataFrame([sim_res["component_deltas"]]).T.reset_index()
        comp_df.columns = ["Factor", "Sensitivity Shift (Points)"]
        st.dataframe(comp_df, use_container_width=True)

        st.warning(sim_res["disclaimer"])

    add_sources()


# =============================================================================
# DISEASE GUIDANCE LIBRARY (AUTHORITATIVE KNOWLEDGE REPOSITORY)
# =============================================================================

elif page == "Disease guidance library":
    st.markdown(
        """
        <div class="hero">
            <h1>Authoritative Disease Guidance Library</h1>
            <p>
                Search and reference statutory disease prevention standards, culling protocols, and clinical guidance
                from the WHO, WOAH, CDC, and national animal health authorities.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_s1, c_s2 = st.columns([2, 1])
    search_q = c_s1.text_input("🔍 Search Guidance Library (e.g. quarantine, oseltamivir, culling, vaccination, biosecurity)", value="")
    scope_filter = c_s2.selectbox("Filter Jurisdiction / Scope", ["All", "Global", "USA", "NL", "IN", "VN"])

    search_results = search_knowledge_base(search_q, scope_filter)

    st.markdown(f"**Found {len(search_results)} authoritative guidance document(s):**")

    for doc in search_results:
        st.markdown(
            f"""
            <div class="section-card">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <h3 style="margin:0; color:#38bdf8;">{doc['title']}</h3>
                    <span class="badge badge-low">{doc['publisher']}</span>
                </div>
                <p style="margin:6px 0; color:#94a3b8; font-size:0.9rem;">
                    <b>Jurisdiction:</b> {doc['scope']} | <b>Version:</b> {doc['version']} | <b>Published:</b> {doc['pub_date']}
                </p>
                <p><b>Summary:</b> {doc['summary']}</p>
                <div style="background:rgba(56, 189, 248, 0.08); padding:10px; border-radius:6px; border-left:3px solid #38bdf8; margin:8px 0;">
                    <b>Key Statutory Guidance:</b> {doc['key_guidance']}
                </div>
                <div style="margin-top:8px;">
                    <a href="{doc['url']}" target="_blank" style="color:#38bdf8; text-decoration:none; font-weight:bold;">🔗 Access Official Government / Agency Document ↗</a>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    add_sources()
'''

# Find the block between `add_sources()` at the end of Stakeholder decision support
# and `elif page == "Reports & research":`
pattern = r'add_sources\(\)\s+# =============================================================================\s+# NOVELTY 1: ONE HEALTH.*?elif page == "Reports & research":'

if re.search(pattern, text, re.DOTALL):
    text = re.sub(pattern, "add_sources()\n\n\n" + clean_pages_code + "\n\nelif page == \"Reports & research\":", text, flags=re.DOTALL)
    print("Replaced technical novelty debug pages with user-facing modules.")
else:
    # If pattern didn't match, let's find `# NOVELTY 1` to `Reports & research`
    alt_pattern = r'# =============================================================================\s+# NOVELTY 1.*?elif page == "Reports & research":'
    text = re.sub(alt_pattern, clean_pages_code + "\n\nelif page == \"Reports & research\":", text, flags=re.DOTALL)
    print("Replaced via alt_pattern.")

with open(APP_PATH, "w", encoding="utf-8") as f:
    f.write(text)

print("Streamlining complete!")
