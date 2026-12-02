#!/usr/bin/env python3
from pathlib import Path

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"

OLD_BLOCK = """        c1, c2, c3 = st.columns([1, 1.25, 1.25])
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
                st.warning("No prediction row found for this area and week.")"""

NEW_BLOCK = """        surv_mode = st.radio(
            "Surveillance Mode",
            [
                "⚡ Live Real-Time Forecast (Fetch Open-Meteo API & Score Location)",
                "📚 Historical Archive Analysis (Trained Observations through Aug 2026)"
            ],
            horizontal=True,
            key="surv_mode"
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

            is_live_mode = "Live Real-Time Forecast" in surv_mode

            if is_live_mode:
                default_target = date(2026, 10, 26)
                chosen_target = c3.date_input(
                    "Forecast horizon (Monday)",
                    value=default_target,
                    min_value=date(2026, 8, 10),
                    max_value=date(2027, 12, 27),
                    key="live_gen_date",
                    help="Model D operates on Monday-aligned weekly graph snapshots."
                )
                date_stamp = pd.Timestamp(chosen_target)

                # Prominent Action Button for live generation
                gen_col1, gen_col2 = st.columns([1.5, 2])
                with gen_col1:
                    btn_run_live = st.button(
                        f"⚡ Fetch Live Weather & Generate Prediction",
                        type="primary",
                        use_container_width=True,
                        key="btn_run_live_on_page"
                    )

                if btn_run_live:
                    if chosen_target.weekday() != 0:
                        st.error("Target date must be a Monday (weekly snapshot alignment).")
                    else:
                        with st.status(f"Generating live forecast for {selected_region_label}...", expanded=True) as status:
                            st.write(f"1. Fetching live 7-day weather forecast from Open-Meteo for {selected_region_label}...")
                            st.write(f"2. Propagating spatiotemporal graph state across all 168 surveillance units...")
                            st.write(f"3. Running 5-seed Control A ensemble inference...")
                            st.write(f"4. Computing Input × Gradient factor attributions (XAI)...")
                            py_exe = ROOT / ".venv_model/Scripts/python.exe"
                            pipe_script = ROOT / "scripts/run_live_ingestion_pipeline.py"
                            proc = subprocess.run(
                                [str(py_exe), str(pipe_script), "--target-date", chosen_target.isoformat()],
                                cwd=str(ROOT), capture_output=True, text=True
                            )
                            if proc.returncode == 0:
                                status.update(label=f"Live forecast generated for {chosen_target:%d %b %Y}!", state="complete")
                                st.cache_data.clear()
                                st.cache_resource.clear()
                                st.rerun()
                            else:
                                status.update(label="Inference execution failed", state="error")
                                st.error(proc.stderr[-1000:] if proc.stderr else proc.stdout[-1000:])
            else:
                hist_dates = sorted([d for d in country_pred["week_date"].dropna().unique() if pd.Timestamp(d) <= pd.Timestamp("2026-08-03")])
                selected_week = c3.selectbox(
                    "Historical observation week",
                    hist_dates,
                    index=len(hist_dates) - 1,
                    format_func=lambda value: pd.Timestamp(value).strftime("%d %b %Y"),
                    key="reg_date_hist",
                )
                date_stamp = pd.Timestamp(selected_week)

            selected_rows = country_pred[
                (country_pred["week_date"] == date_stamp)
                & (country_pred["region_id"].astype(str) == selected_region_id)
            ]

            if selected_rows.empty:
                if is_live_mode:
                    st.info(
                        f"Prospective forecast for **{selected_region_label}** on **{date_stamp:%d %b %Y}** "
                        f"has not been generated yet. Click the **⚡ Fetch Live Weather & Generate Prediction** button above to run the live model pipeline."
                    )
                else:
                    st.warning("No historical prediction row found for this area and week.")"""

def main():
    content = APP_PATH.read_text(encoding="utf-8")
    norm_content = content.replace("\r\n", "\n")
    norm_old = OLD_BLOCK.replace("\r\n", "\n")
    norm_new = NEW_BLOCK.replace("\r\n", "\n")

    if norm_old not in norm_content:
        print("[ERROR] OLD_BLOCK not found in app.py")
        return

    updated = norm_content.replace(norm_old, norm_new, 1)
    APP_PATH.write_text(updated, encoding="utf-8")
    print("[SUCCESS] Successfully patched interactive location selection & live generator into app.py!")

if __name__ == '__main__':
    main()
