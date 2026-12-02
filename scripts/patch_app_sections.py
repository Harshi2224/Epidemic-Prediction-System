#!/usr/bin/env python3
"""Patch app.py to integrate:
1. Unified Regional Risk & Factor Assessment (combines Prediction Explorer + Situation Assessment).
2. Global & Multi-Country Geographic Outbreak Map.
3. Multi-Stakeholder Decision Support System.
"""

from pathlib import Path
import re

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"

NEW_SECTIONS = '''# =============================================================================
# REGIONAL RISK & FACTOR ASSESSMENT (INTEGRATED SSOT)
# =============================================================================

elif page == "Regional risk & assessment":
    st.markdown(
        """
        <div class="hero">
            <h1>Regional Risk & Factor Assessment</h1>
            <p>
                Integrated spatiotemporal risk evaluation, live meteorological drivers, 
                gradient feature attributions (XAI), and multi-stakeholder action directives.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if pred is None or pred.empty:
        st.error("Regional prediction data is unavailable.")
    else:
        latest_date = pred["week_date"].max()
        st.caption(
            f"Latest surveillance horizon in Single Source of Truth: **{latest_date:%d %b %Y}**"
        )

        c1, c2, c3 = st.columns([1, 1.25, 1.25])
        countries = country_options(pred)

        selected_country = c1.selectbox(
            "Country",
            countries,
            format_func=country_display,
            key="reg_country",
        )
        country_pred = country_rows(pred, selected_country).copy()

        if country_pred.empty:
            st.warning("No records available for this country.")
        else:
            country_regions = country_pred[
                ["region_id", "display_region", "region_name"]
            ].drop_duplicates("region_id").copy()
            country_regions["region_id"] = norm_id(country_regions["region_id"])
            country_regions["display_region"] = country_regions[
                "display_region"
            ].fillna(country_regions["region_name"]).astype(str)
            country_regions = country_regions.sort_values(
                "display_region", key=lambda col: col.astype(str).str.casefold()
            )

            region_label_to_id = {}
            for record in country_regions.itertuples(index=False):
                name = clean_text(record.display_region, "Administrative area name unavailable")
                region_label_to_id[f"{name} · {record.region_id}"] = str(record.region_id)

            selected_region_label = c2.selectbox(
                "Administrative area",
                list(region_label_to_id.keys()),
                key="reg_region",
            )
            selected_region_id = region_label_to_id[selected_region_label]

            available_dates = sorted(country_pred["week_date"].dropna().unique())
            selected_week = c3.selectbox(
                "Observation / Forecast week",
                available_dates,
                index=len(available_dates) - 1,
                format_func=lambda value: (
                    f"{pd.Timestamp(value):%d %b %Y} [LIVE PROSPECTIVE FORECAST]"
                    if pd.Timestamp(value) == latest_date and pd.Timestamp(value) >= pd.Timestamp("2026-10-25")
                    else f"{pd.Timestamp(value):%d %b %Y}"
                ),
                key="reg_date",
            )

            date_stamp = pd.Timestamp(selected_week)
            selected_rows = country_pred[
                (country_pred["week_date"] == date_stamp)
                & (country_pred["region_id"].astype(str) == selected_region_id)
            ]

            if selected_rows.empty:
                st.warning("No prediction row found for this area and week.")
            else:
                row = selected_rows.iloc[-1]
                score = score_index(row)
                raw_prob = pd.to_numeric(row.get("prob_raw"), errors="coerce")
                norm_prob = pd.to_numeric(row.get("prob_norm_0_1"), errors="coerce")
                tier = clean_text(row.get("risk_tier"), "UNKNOWN").upper()
                sigma = pd.to_numeric(row.get("uncertainty_sigma", row.get("epistemic_sigma")), errors="coerce")
                is_alert = bool(row.get("alert_flag", False) or (pd.notna(norm_prob) and norm_prob >= 0.50))
                spill = bool(row.get("spatial_spillover", False))

                st.divider()

                # Top Metrics
                m1, m2, m3, m4 = st.columns(4)
                m1.metric(
                    "Calibrated Risk Index",
                    f"{score:.1f} / 100" if score is not None else "N/A",
                    help="Piecewise linear normalized risk score [0..100] with universal 50.0 boundary"
                )
                m2.metric(
                    "Risk Tier",
                    tier_label(tier),
                    delta="Actionable Alert" if is_alert else "Routine Signal",
                    delta_color="inverse" if is_alert else "normal"
                )
                thresh = float(row.get("decision_threshold", 0.50))
                m3.metric(
                    "Raw Model Output",
                    f"{raw_prob:.4f}" if pd.notna(raw_prob) else "N/A",
                    f"Threshold: {row.get('country_threshold', thresh):.4f}"
                )
                conf = clean_text(row.get("confidence_rating"), "Moderate").replace("_", " ").title()
                m4.metric(
                    "Ensemble Uncertainty (σ)",
                    f"{sigma:.4f}" if pd.notna(sigma) else "N/A",
                    f"Confidence: {conf}"
                )

                if is_alert:
                    st.error(
                        f"🚨 **ACTIONABLE EARLY-WARNING ALERT CLEARED** — Risk score ({score:.1f}/100) crosses the operational decision threshold. "
                        f"Mandatory biosecurity directive: {row.get('containment_directive', 'Escalate veterinary surveillance and apply authorized biosecurity measures.')}"
                    )
                if spill:
                    st.warning(
                        f"⚠️ **Spatial Spillover Watch**: Adjacent 1-hop border region has an active warning. "
                        f"Directive: {row.get('spatial_spillover_directive', 'Inspect inter-district transport at boundary crossings.')}"
                    )

                # Tabs
                tab_xai, tab_trend, tab_geo = st.tabs([
                    "📊 Factor Explanations (XAI) & Triggers",
                    "📈 Historical Trajectory & Trend",
                    "🗺️ Geographic Context & Neighbors"
                ])

                with tab_xai:
                    col_l, col_r = st.columns([1.2, 1])
                    with col_l:
                        st.subheader("Why this area was flagged")
                        top_features = []
                        for i in range(1, 4):
                            feat = clean_text(row.get(f"top{i}_overall_feature"), "")
                            attr = pd.to_numeric(row.get(f"top{i}_overall_attr_mean"), errors="coerce")
                            if feat and pd.notna(attr):
                                top_features.append({
                                    "Feature Signal": feat.replace("_", " ").title(),
                                    "Attribution (Gradient × Input)": float(attr),
                                    "Rank": f"#{i}"
                                })

                        if top_features:
                            f_df = pd.DataFrame(top_features)
                            fig = px.bar(
                                f_df,
                                x="Attribution (Gradient × Input)",
                                y="Feature Signal",
                                orientation="h",
                                color="Attribution (Gradient × Input)",
                                color_continuous_scale="Tealgrn" if not is_alert else "Reds",
                                title="Primary Feature Attribution Drivers"
                            )
                            fig.update_layout(height=260, margin={"l": 0, "r": 0, "t": 40, "b": 0})
                            st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.info("Feature gradient attributions are unavailable for this specific historical snapshot.")

                    with col_r:
                        st.subheader("Key Evidence Modalities")
                        p_driver = clean_text(row.get("primary_driver"), "Not available")
                        p_attr = pd.to_numeric(row.get("primary_driver_attr"), errors="coerce")
                        e_trigger = clean_text(row.get("environmental_trigger"), "Not available")
                        e_attr = pd.to_numeric(row.get("environmental_trigger_attr"), errors="coerce")

                        st.markdown(
                            f"""
                            <div class="section-card">
                                <h4 style="color:#38bdf8;margin:0 0 8px 0;">Primary Risk Driver</h4>
                                <p style="font-size:1.1rem;margin:0 0 4px 0;"><b>{p_driver.replace('_', ' ').title()}</b></p>
                                <span class="small-note">Model attribution: {f"{p_attr:+.4f}" if pd.notna(p_attr) else "N/A"}</span>
                                <hr style="border-color:#334155;margin:12px 0;"/>
                                <h4 style="color:#4ade80;margin:0 0 8px 0;">Environmental / Weather Trigger</h4>
                                <p style="font-size:1.1rem;margin:0 0 4px 0;"><b>{e_trigger.replace('_', ' ').title()}</b></p>
                                <span class="small-note">Weather attribution: {f"{e_attr:+.4f}" if pd.notna(e_attr) else "N/A"}</span>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                        st.caption(
                            "Attributions are calculated via Input × Gradient across the 5-seed Control A ensemble. "
                            "They identify which inputs influenced the model's logits, not biological causality."
                        )

                with tab_trend:
                    st.subheader("Historical Risk Evolution")
                    region_history = country_pred[
                        country_pred["region_id"].astype(str) == selected_region_id
                    ].sort_values("week_date").copy()

                    if not region_history.empty:
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(
                            x=region_history["week_date"],
                            y=region_history["prob_raw"],
                            mode="lines",
                            name="Raw Model Probability",
                            line=dict(color="#38bdf8", width=2)
                        ))
                        if "prob_norm_0_1" in region_history:
                            fig.add_trace(go.Scatter(
                                x=region_history["week_date"],
                                y=region_history["prob_norm_0_1"],
                                mode="lines",
                                name="Calibrated Risk Index",
                                line=dict(color="#f59e0b", width=2)
                            ))
                        c_thresh = region_history["country_threshold"].iloc[0] if "country_threshold" in region_history else 0.45
                        fig.add_trace(go.Scatter(
                            x=region_history["week_date"],
                            y=[c_thresh] * len(region_history),
                            mode="lines",
                            name=f"Country Threshold ({c_thresh:.2f})",
                            line=dict(color="#ef4444", dash="dash")
                        ))
                        positives = region_history[region_history["y_true"] == 1]
                        if not positives.empty:
                            fig.add_trace(go.Scatter(
                                x=positives["week_date"],
                                y=positives["prob_raw"],
                                mode="markers",
                                name="Observed Outbreak (Positive)",
                                marker=dict(color="#dc2626", size=10, symbol="x")
                            ))
                        fig.update_layout(
                            xaxis_title="Surveillance Week",
                            yaxis_title="Score / Probability",
                            yaxis=dict(range=[0, 1.05]),
                            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                            height=350,
                            margin=dict(l=0, r=0, t=30, b=0)
                        )
                        st.plotly_chart(fig, use_container_width=True)

                with tab_geo:
                    st.subheader("Geographical Context")
                    draw_map(
                        selected_rows,
                        f"Area Context · {row.get('display_region', selected_region_label)}",
                        selected_region=row.get("display_region")
                    )
                    st.markdown(f"**Regulatory Framework:** `{row.get('regulatory_framework', 'Competent Veterinary Authority')}`")
                    st.markdown(f"**Containment Protocol:** {row.get('containment_directive', 'Routine surveillance.')}")
                    if pd.notna(row.get("environmental_directive")):
                        st.markdown(f"**Environmental Directive:** {row.get('environmental_directive')}")

                # Integrated Decision Support Card
                st.divider()
                st.subheader("Stakeholder Incident Assessment & Directives")
                with st.expander("📋 Log an incident observation or retrieve role directives", expanded=False):
                    d1, d2, d3 = st.columns(3)
                    role = d1.selectbox("Your Role", ROLE_OPTIONS, key="reg_role")
                    obs = d2.selectbox(
                        "Clinical / Field Observation",
                        [
                            "No specific incident — routine surveillance",
                            "Sick poultry or unusual poultry deaths",
                            "Sudden deaths across a commercial flock",
                            "Multiple dead wild waterfowl / migratory birds",
                            "Person with respiratory/conjunctivitis symptoms after animal contact"
                        ],
                        key="reg_obs"
                    )
                    exp_status = d3.selectbox("Exposure / Biosecurity Status", ["No direct unprotected exposure", "Direct contact with sick/dead bird", "PPE breached during culling/handling"], key="reg_exp")

                    prio, acts = urgent_guidance(obs, "Yes" if "Direct" in exp_status or "breached" in exp_status else "No", "Yes" if "Person" in obs else "No")
                    if is_alert and prio == "Routine review":
                        prio = "Priority regional verification"
                        acts.insert(0, f"Escalate field verification in {clean_text(row.get('display_region'))}: regional score is {tier} ({score:.1f}/100).")

                    st.markdown(f"**Action Priority:** `{prio}`")
                    for a_idx, act in enumerate(acts, 1):
                        st.markdown(f"- **Directive {a_idx}:** {act}")

                    # Export incident report
                    report_dict = {
                        "area": clean_text(row.get("display_region")),
                        "country": country_display(selected_country),
                        "week": date_stamp.strftime("%Y-%m-%d"),
                        "risk_index": score,
                        "risk_tier": tier,
                        "primary_driver": p_driver,
                        "environmental_trigger": e_trigger,
                        "priority": prio,
                        "regulatory_framework": row.get("regulatory_framework"),
                        "containment_directive": row.get("containment_directive"),
                    }
                    report_csv = pd.DataFrame([report_dict]).to_csv(index=False).encode('utf-8')
                    st.download_button(
                        "📥 Download Location Risk & Decision Report (CSV)",
                        report_csv,
                        f"risk_report_{selected_region_id}_{date_stamp:%Y%m%d}.csv",
                        "text/csv"
                    )

        add_sources()


# =============================================================================
# GEOGRAPHIC OUTBREAK & RISK MAP (MULTI-COUNTRY & GLOBAL)
# =============================================================================

elif page == "Geographic outbreak map":
    st.markdown(
        """
        <div class="hero">
            <h1>Geographical Outbreak & Risk Map</h1>
            <p>
                Multi-country spatial visualization of avian influenza surveillance units 
                across India, Vietnam, the United States, and the Netherlands.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if pred is None or pred.empty:
        st.error("Regional prediction data is unavailable.")
    else:
        latest_date = pred["week_date"].max()
        st.caption(f"Latest surveillance horizon: **{latest_date:%d %b %Y}**")

        c1, c2, c3 = st.columns([1, 1, 1])
        all_country_option = "All Countries (Global View)"
        country_choices = [all_country_option] + country_options(pred)

        chosen_country = c1.selectbox(
            "Geographic scope",
            country_choices,
            format_func=lambda c: "All Countries (Global 168 Units)" if c == all_country_option else country_display(c),
            key="map_country_choice"
        )

        all_dates = sorted(pred["week_date"].dropna().unique())
        chosen_date = c2.selectbox(
            "Surveillance week",
            all_dates,
            index=len(all_dates) - 1,
            format_func=lambda value: (
                f"{pd.Timestamp(value):%d %b %Y} [LIVE PROSPECTIVE FORECAST]"
                if pd.Timestamp(value) == latest_date and pd.Timestamp(value) >= pd.Timestamp("2026-10-25")
                else f"{pd.Timestamp(value):%d %b %Y}"
            ),
            key="map_date_choice"
        )

        tier_filter = c3.multiselect(
            "Risk tier filter",
            ["LOW", "MODERATE", "HIGH", "CRITICAL"],
            default=["LOW", "MODERATE", "HIGH", "CRITICAL"],
            key="map_tier_filter"
        )

        date_stamp = pd.Timestamp(chosen_date)
        if chosen_country == all_country_option:
            snapshot = pred[(pred["week_date"] == date_stamp) & (pred["risk_tier"].isin(tier_filter))].copy()
        else:
            c_rows = country_rows(pred, chosen_country)
            snapshot = c_rows[(c_rows["week_date"] == date_stamp) & (c_rows["risk_tier"].isin(tier_filter))].copy()

        # KPI row
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Surveillance Units Mapped", len(snapshot))
        elevated = int((snapshot["risk_tier"].isin(["HIGH", "CRITICAL"])).sum())
        k2.metric("High / Critical Risk Units", elevated, delta="Alerts Cleared" if elevated > 0 else "Normal", delta_color="inverse" if elevated > 0 else "normal")
        spill_count = int(snapshot.get("spatial_spillover", pd.Series([False])).sum()) if "spatial_spillover" in snapshot else 0
        k3.metric("Spillover Watch Units", spill_count)
        avg_score = snapshot.apply(score_index, axis=1).mean() if not snapshot.empty else 0.0
        k4.metric("Mean Regional Index", f"{avg_score:.1f}/100")

        # Map display
        draw_map(
            snapshot,
            f"Global Surveillance Map · {date_stamp:%d %b %Y}"
        )

        st.subheader("Surveillance Registry")
        display_cols = [c for c in ["week_date", "country", "display_region", "prob_raw", "prob_norm_0_1", "risk_tier", "primary_driver", "environmental_trigger", "alert_flag", "spatial_spillover"] if c in snapshot.columns]
        st.dataframe(
            snapshot[display_cols].sort_values("prob_raw", ascending=False),
            use_container_width=True,
            hide_index=True
        )
        st.download_button(
            "📥 Download Snapshot CSV",
            snapshot.to_csv(index=False).encode('utf-8'),
            f"surveillance_map_{date_stamp:%Y%m%d}.csv",
            "text/csv"
        )

        add_sources()


# =============================================================================
# STAKEHOLDER DECISION SUPPORT SYSTEM
# =============================================================================

elif page == "Stakeholder decision support":
    st.markdown(
        """
        <div class="hero">
            <h1>Stakeholder Decision Support System</h1>
            <p>
                Targeted, location-aware decision directives and risk guidance customized 
                for healthcare professionals, field veterinarians, poultry producers, the general public, and researchers.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    t_doc, t_vet, t_farm, t_pub, t_res = st.tabs([
        "🩺 Doctors & Clinicians",
        "🔬 Veterinarians & Field Officers",
        "🚜 Poultry Producers & Farmers",
        "👤 Common Man & General Public",
        "📊 Researchers & Analysts"
    ])

    with t_doc:
        st.subheader("Clinical Triage & Infection Control Protocol")
        st.write(
            "Guidance for general practitioners, emergency physicians, and hospital infection preventionists "
            "evaluating individuals presenting with acute respiratory illness, severe influenza-like illness (ILI), "
            "or conjunctivitis following potential zoonotic animal exposure."
        )
        c_l, c_r = st.columns([1.2, 1])
        with c_l:
            st.markdown(
                """
                ### 1. Clinical Exposure History
                - **Direct Avian Contact:** Inquire about handling sick, dying, or dead poultry, game birds, or wild waterfowl within the past 14 days.
                - **Environmental Exposure:** Visiting live-bird mandis, wet markets, commercial poultry housing, or processing facilities.
                - **Raw Product Exposure:** Consumption or handling of unpasteurized milk, untreated surface water, or uncooked poultry products.

                ### 2. Diagnostic Testing & Precautions
                - **Isolation & PPE:** Immediately place symptomatic patient in a private airborne/droplet isolation room; healthcare workers must wear fit-tested **N95 respirator, eye protection (goggles/face shield), gloves, and gown**.
                - **PCR Sampling:** Collect combined nasopharyngeal swab and throat swab in viral transport medium; label for specific **Influenza A(H5N1) RT-PCR** at designated public-health reference laboratories.
                - **Avoid Rapid Antigen Tests:** Standard rapid influenza diagnostic tests (RIDTs) have low sensitivity for novel influenza A viruses.

                ### 3. Antiviral Chemoprophylaxis
                - **Initiate Early Oseltamivir:** Start oral **Oseltamivir (75 mg twice daily for 5 days)** as soon as possible without waiting for laboratory confirmation if clinical suspicion is elevated.
                - **Post-Exposure Prophylaxis (PEP):** For high-risk unprotected exposure (e.g. culling without PPE), administer oseltamivir (75 mg once daily for 10 days).
                """
            )
        with c_r:
            st.markdown(
                """
                <div class="section-card">
                    <h4 style="color:#38bdf8;">Statutory Notification Pathways</h4>
                    <p><b>India:</b> Integrated Disease Surveillance Programme (IDSP) District Surveillance Officer (DSO).</p>
                    <p><b>Vietnam:</b> General Department of Preventive Medicine (GDPM) / Pasteur Institute.</p>
                    <p><b>USA:</b> State/local Public Health Department & CDC Emergency Operations Center (770-488-7100).</p>
                    <p><b>Netherlands:</b> Municipal Health Service (GGD) infectious disease department.</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    with t_vet:
        st.subheader("Veterinary Containment & Biosecurity Protocol")
        st.write(
            "Operational guidance for official veterinary officers, animal health technicians, and livestock inspectors "
            "executing containment, surveillance zoning, and epidemiological investigation under national animal health legislation."
        )
        st.markdown(
            """
            ### 1. Containment Zones & Culling Mandates
            - **1 km Infected Zone:** Complete depopulation/humane culling of all susceptible birds within 1 km radius of confirmed index premise; safe on-site disposal via deep burial with quicklime or incineration.
            - **10 km Surveillance Zone:** Intensive clinical surveillance, prohibition of live bird transportation, closure of weekly livestock markets.
            - **72-Hour Movement Standstill:** Immediate freeze on all inter-farm poultry, hatching egg, and manure transport in designated restriction area.

            ### 2. Clinical Sampling & Ring Vaccination
            - **Tracheal & Cloacal Swabs:** Collect pooled samples (5 birds per pool) from suspect flocks using sterile Dacron swabs; transport at 4°C with viral transport medium.
            - **Ring Vaccination (where authorized):** In endemic zones (e.g. Vietnam DAH Circular 07/2016), deploy authorized bivalent H5N1/H5N6 ring vaccination outside the culling perimeter.
            """
        )

    with t_farm:
        st.subheader("Commercial Poultry & Flock Management Biosecurity")
        st.write(
            "Practical instructions for commercial broiler/layer managers, turkey growers, and hatchery operators "
            "to prevent introduction of avian influenza virus into housed flocks."
        )
        st.markdown(
            """
            ### 1. Mandatory Indoor Confinement (*Ophokplicht*)
            - House all commercial poultry strictly indoors; install bird-proof netting (< 2.5 cm mesh) over all open ventilation louvers and air inlets.
            - Eliminate standing water, retention ponds, or wild bird attractants within 200 meters of poultry barns.

            ### 2. Bio-Exclusion & Farm Access
            - **Sanitary Barrier:** Dedicated barn-specific boots and coveralls; double-barrier changing room at barn entrance.
            - **Disinfection Footbaths:** Maintain active disinfectant (Virkon-S or bleach solution); replace minimum twice weekly or when organic soil accumulates.
            - **Vehicle Wheel Wash:** High-pressure spray disinfection of delivery truck tires at farm gate before entry.
            - **Aerosol Filtration:** In high-wind areas, inspect negative-pressure barn exhaust dampers to prevent cross-facility dust transmission.
            """
        )

    with t_pub:
        st.subheader("General Public & Backyard Poultry Safety Guide")
        st.write(
            "Clear, actionable safety guidance for citizens, backyard chicken owners, pet owners, and outdoor recreational users."
        )
        p1, p2 = st.columns(2)
        with p1:
            st.markdown(
                """
                ### 🛑 What NOT to Do
                - **NEVER touch sick or dying wild birds** (ducks, geese, swans, gulls, raptors).
                - **Do not bring wild birds home** to rescue or care for them.
                - **Keep domestic pets (dogs and cats) on a leash** near lakes, ponds, or rivers where dead waterfowl may be present.
                - **Do not consume eggs with cracked shells** or uninspected poultry products.
                """
            )
        with p2:
            st.markdown(
                """
                ### ✅ Safe Practices & Food Safety
                - **Cook Poultry Thoroughly:** Cook all chicken, duck, turkey, and eggs to an internal temperature of at least **74°C (165°F)**. Heat destroys the avian influenza virus completely.
                - **Hand Hygiene:** Wash hands with warm soap and water for 20 seconds after handling raw poultry or eggs.
                - **Protect Backyard Flocks:** Keep backyard chickens in a fully enclosed, covered run to prevent contact with wild bird droppings.
                - **Report Dead Birds Immediately:** Contact your local animal health officer or wildlife conservation hotline.
                """
            )

    with t_res:
        st.subheader("Research & Epidemiological Evidence Engine")
        st.write(
            "Methodological documentation, uncertainty quantification, and model attribution provenance "
            "for data scientists and researchers evaluating Model D."
        )
        st.markdown(
            """
            ### 1. Dynamic Spatiotemporal Architecture
            - **Spatial Cross-Attention:** Heterogeneous Graph Transformer (HGT) cross-attention between 168 ADM1 nodes and 4 country nodes.
            - **Temporal Recurrence:** Hidden state propagated across contiguous ISO weekly snapshots using Gated Recurrent Units (GRU).
            - **Loss Formulation:** Focal Loss (gamma = 2.0, calibrated positive weighting) to combat severe epidemiological class imbalance (< 2% positive weeks).

            ### 2. Uncertainty Quantification & Attribution
            - **5-Seed Control A Ensemble:** Seeds `[42, 123, 2024, 7, 99]` trained independently on chronologically partitioned historical snapshots.
            - **Epistemic Uncertainty (σ):** Standard deviation across the 5 ensemble seeds provides a direct measure of model disagreement.
            - **Feature Attributions:** Computed via Input × Gradient saliency (x ⊙ ∇x logit). Feature gradients reflect local model sensitivity, not causal biological determinants.
            """
        )

    add_sources()

'''

def main():
    content = APP_PATH.read_text(encoding="utf-8")
    
    # Locate start of PREDICTION EXPLORER and start of SCENARIO AND COMPARISON
    start_pat = re.compile(r"# =+\s*\n# PREDICTION EXPLORER\s*\n# =+\s*\n\s*elif page == \"Prediction explorer\":")
    end_pat = re.compile(r"# =+\s*\n# SCENARIO AND COMPARISON\s*\n# =+\s*\n\s*elif page == \"Scenario & comparison\":")
    
    m_start = start_pat.search(content)
    m_end = end_pat.search(content)
    
    if not m_start or not m_end:
        print("[ERROR] Could not find start or end pattern in app.py")
        print(f"Start match: {bool(m_start)}, End match: {bool(m_end)}")
        return
    
    start_idx = m_start.start()
    end_idx = m_end.start()
    
    updated_content = content[:start_idx] + NEW_SECTIONS + "\n\n" + content[end_idx:]
    APP_PATH.write_text(updated_content, encoding="utf-8")
    print(f"[SUCCESS] Patched app.py successfully! Replaced lines from index {start_idx} to {end_idx}.")

if __name__ == '__main__':
    main()
