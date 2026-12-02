
r"""Epidemic Prediction System — One Health decision support.

Run:
    .venv\Scripts\python.exe -m streamlit run app.py

Regional signals are historical model-derived indicators, not confirmed
outbreaks or a live official surveillance feed.
"""
from pathlib import Path
from datetime import datetime, date, timedelta
import json
import re
import subprocess

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

try:
    import pydeck as pdk
except ImportError:
    pdk = None


# =============================================================================
# Configuration
# =============================================================================

st.set_page_config(
    page_title="Epidemic Prediction System | One Health",
    page_icon=None,
    layout="wide",
)

ROOT = Path(__file__).resolve().parent

PREDICTIONS = ROOT / "data/processed/model_d/model_d_test_predictions_calibrated_master.csv"
GEO = ROOT / "data/processed/model_d/region_geography_mapping.csv"
GEO_REF = ROOT / "data/preprocessed/adm1/adm1_reference.csv"
XAI = ROOT / "data/processed/model_d_xai/model_d_xai_attributions_calibrated.csv"
DECISION = ROOT / "data/processed/decision_intelligence/decision_evidence_bundles_calibrated.csv"

WHO_FACT = "https://www.who.int/en/news-room/fact-sheets/detail/influenza-%28avian-and-other-zoonotic%29"
WHO_QA = "https://www.who.int/news-room/questions-and-answers/item/influenza-avian"
CDC_PREVENT = "https://www.cdc.gov/bird-flu/prevention/index.html"
CDC_EXPOSURE = "https://www.cdc.gov/bird-flu/caring/index.html"
WOAH = "https://www.woah.org/en/disease/avian-influenza/"
FAO = "https://www.fao.org/animal-health/situation-updates/avian-influenza/en"


# =============================================================================
# Application styling
# =============================================================================

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.15rem;
        padding-bottom: 2rem;
        max-width: 1500px;
    }

    .hero {
        padding: 1.5rem 1.7rem;
        border-radius: 18px;
        background: linear-gradient(120deg, #e8f4f1, #eef3fb);
        color: #163c42;
        margin-bottom: 1rem;
    }

    .hero h1 {
        font-size: 2.15rem;
        margin: 0 0 .45rem 0;
    }

    .hero p {
        font-size: 1.03rem;
        line-height: 1.55;
        margin: 0;
    }

    .section-card {
        border: 1px solid #303946;
        border-radius: 14px;
        padding: 1.1rem 1.2rem;
        min-height: 145px;
        background: #171c24;
    }

    .section-card h3 {
        margin-top: 0;
        color: #f3f6fa;
    }

    .section-card p {
        color: #c4ccd6;
        line-height: 1.6;
    }

    /* Keep metric cards readable with Streamlit's dark theme. */
    [data-testid="stMetric"],
    [data-testid="stMetric"] > div,
    [data-testid="stMetric"] [data-testid="stMetricContent"] {
        background: #171c24 !important;
        color: #f3f6fa !important;
    }

    [data-testid="stMetric"] {
        padding: 1rem 1.1rem !important;
        border-radius: 12px !important;
        border: 1px solid #303946 !important;
        min-height: 105px;
    }

    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p {
        color: #b8c4d3 !important;
    }

    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] div {
        color: #f3f6fa !important;
    }

    [data-testid="stMetricDelta"] {
        color: #a7f3d0 !important;
    }

    .nav-section-title {
        color: #9ca3af;
        font-size: .72rem;
        font-weight: 700;
        letter-spacing: .08em;
        margin: .9rem 0 .45rem 0;
    }

    section[data-testid="stSidebar"] div.stButton > button {
        text-align: left;
        justify-content: flex-start;
        border-radius: 8px;
        min-height: 2.55rem;
        font-weight: 500;
    }

    section[data-testid="stSidebar"] div.stButton > button[kind="primary"] {
        border-left: 3px solid #60a5fa;
    }

    .muted-note {
        color: #9ca3af;
        font-size: .88rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# Data helpers
# =============================================================================

@st.cache_data(show_spinner=False)
def load_csv(path):
    return pd.read_csv(path, low_memory=False)


def norm_id(series):
    return (
        series.astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )


def clean_text(value, default="Not available"):
    if pd.isna(value):
        return default
    value = str(value).strip()
    if value.lower() in {"", "nan", "none", "null", "n/a"}:
        return default
    return value


COUNTRY_ALIASES = {
    "INDIA": {"IN", "IND", "INDIA"},
    "VIETNAM": {"VN", "VNM", "VIETNAM", "VIET NAM"},
    "UNITED STATES": {"US", "USA", "UNITED STATES", "UNITED STATES OF AMERICA"},
    "NETHERLANDS": {"NL", "NLD", "NETHERLANDS", "THE NETHERLANDS"},
}

COUNTRY_DISPLAY = {
    "IN": "India", "IND": "India", "INDIA": "India",
    "VN": "Vietnam", "VNM": "Vietnam", "VIETNAM": "Vietnam", "VIET NAM": "Vietnam",
    "US": "United States", "USA": "United States",
    "UNITED STATES": "United States", "UNITED STATES OF AMERICA": "United States",
    "NL": "Netherlands", "NLD": "Netherlands", "NETHERLANDS": "Netherlands",
    "THE NETHERLANDS": "Netherlands",
}


def country_display(value):
    text = clean_text(value, "Unknown country")
    return COUNTRY_DISPLAY.get(text.strip().upper(), text)


def country_aliases(value):
    key = clean_text(value, "").strip().upper()
    for canonical, aliases in COUNTRY_ALIASES.items():
        if key in aliases or key == canonical:
            return aliases
    return {key}


def country_rows(frame, value):
    """Select rows by country code/name aliases without mixing countries."""
    if frame is None or frame.empty or "country" not in frame.columns:
        return frame.iloc[0:0].copy() if frame is not None else pd.DataFrame()
    aliases = country_aliases(value)
    keys = frame["country"].astype(str).str.strip().str.upper()
    return frame.loc[keys.isin(aliases)].copy()


def country_options(frame):
    """Return one representative stored country value per real country."""
    values = frame["country"].dropna().astype(str).str.strip().unique().tolist()
    groups = {}
    for value in values:
        display = country_display(value)
        groups.setdefault(display, []).append(value)
    return [sorted(groups[name], key=lambda x: (len(x), x))[0]
            for name in sorted(groups, key=str.casefold)]


def load_all():
    """Load prediction, geographic, explanation and decision-support files."""
    if not PREDICTIONS.exists():
        return None, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    pred = load_csv(str(PREDICTIONS)).copy()

    required = {"week_date", "region_id", "country"}
    missing = required.difference(pred.columns)
    if missing:
        raise ValueError(
            "Prediction file is missing required columns: "
            + ", ".join(sorted(missing))
        )

    pred["week_date"] = pd.to_datetime(
        pred["week_date"], errors="coerce"
    )

    for col in ["region_id", "region_name", "country"]:
        if col in pred:
            if col == "region_id":
                pred[col] = norm_id(pred[col])
            else:
                pred[col] = pred[col].astype(str).str.strip()

    for col in ["prob_raw", "prob_norm_0_1", "y_true"]:
        if col in pred:
            pred[col] = pd.to_numeric(pred[col], errors="coerce")

    if "risk_tier" not in pred:
        pred["risk_tier"] = "UNKNOWN"
    else:
        pred["risk_tier"] = pred["risk_tier"].astype(str).str.upper()

    pred = pred.dropna(subset=["week_date", "region_id"])

    # Join the canonical administrative-area ID using both country and ADM1 ID.
    # region_id is an internal row identifier and is not a geographic ID.
    ref = load_csv(str(GEO_REF)) if GEO_REF.exists() else pd.DataFrame()
    ref_lookup = pd.DataFrame()

    if not ref.empty and {"adm1_id", "adm1_name"}.issubset(ref.columns):
        ref = ref.copy()
        ref["_ref_adm1_key"] = norm_id(ref["adm1_id"])

        ref_country_col = (
            "country_iso3" if "country_iso3" in ref.columns else "country"
        )
        ref["_ref_country_key"] = (
            ref[ref_country_col].astype(str).str.strip().str.upper()
        )

        pred["_adm1_key"] = norm_id(
            pred.get("region_name", pred["region_id"])
        )
        pred["_country_key"] = (
            pred["country"].astype(str).str.strip().str.upper()
        )

        ref_cols = [
            "_ref_country_key",
            "_ref_adm1_key",
            "adm1_name",
        ]

        for col in [
            "centroid_lat",
            "centroid_lon",
            "area_km2",
            "country",
        ]:
            if col in ref.columns:
                ref_cols.append(col)

        ref_lookup = (
            ref[ref_cols]
            .drop_duplicates(
                subset=["_ref_country_key", "_ref_adm1_key"]
            )
            .rename(
                columns={
                    "adm1_name": "_ref_adm1_name",
                    "centroid_lat": "_ref_lat",
                    "centroid_lon": "_ref_lon",
                    "area_km2": "_ref_area_km2",
                    "country": "_ref_country_name",
                }
            )
        )

        pred = pred.merge(
            ref_lookup,
            left_on=["_country_key", "_adm1_key"],
            right_on=["_ref_country_key", "_ref_adm1_key"],
            how="left",
            validate="many_to_one",
        )

        matched = (
            pred["_ref_adm1_name"].notna()
            & pred["_ref_adm1_name"].astype(str).str.strip().ne("")
        )

        pred["display_region"] = pred["_ref_adm1_name"].where(
            matched,
            pred.get("region_name", pred["region_id"]).astype(str),
        )

        pred["latitude"] = pd.to_numeric(
            pred.get("_ref_lat"), errors="coerce"
        )
        pred["longitude"] = pd.to_numeric(
            pred.get("_ref_lon"), errors="coerce"
        )

        if "_ref_country_name" in pred:
            pred["display_country"] = (
                pred["_ref_country_name"]
                .fillna(pred["country"])
                .astype(str)
            )
        else:
            pred["display_country"] = pred["country"].astype(str)

    else:
        pred["display_region"] = pred.get(
            "region_name", pred["region_id"]
        ).astype(str)
        pred["display_country"] = pred["country"].astype(str)
        pred["latitude"] = pd.NA
        pred["longitude"] = pd.NA

    xai = load_csv(str(XAI)) if XAI.exists() else pd.DataFrame()
    decision = load_csv(str(DECISION)) if DECISION.exists() else pd.DataFrame()

    DYNAMIC_CSV = ROOT / "outputs/model_d/dynamic_inference_results.csv"
    if DYNAMIC_CSV.exists():
        try:
            dyn = load_csv(str(DYNAMIC_CSV)).copy()
            if not dyn.empty and {"week_date", "region_id"}.issubset(dyn.columns):
                dyn["week_date"] = pd.to_datetime(dyn["week_date"], errors="coerce")
                dyn["region_id"] = norm_id(dyn["region_id"])
                dyn["country"] = dyn["country"].astype(str).str.strip()
                if "y_true" not in dyn:
                    dyn["y_true"] = pd.NA
                if not ref_lookup.empty:
                    dyn["_adm1_key"] = norm_id(dyn.get("adm1_id", dyn["region_id"]))
                    dyn["_country_key"] = dyn["country"].astype(str).str.strip().str.upper()
                    dyn = dyn.merge(ref_lookup, left_on=["_country_key", "_adm1_key"], right_on=["_ref_country_key", "_ref_adm1_key"], how="left")
                    if "_ref_lat" in dyn:
                        dyn["latitude"] = pd.to_numeric(dyn["_ref_lat"], errors="coerce")
                        dyn["longitude"] = pd.to_numeric(dyn["_ref_lon"], errors="coerce")
                    if "_ref_adm1_name" in dyn:
                        dyn["display_region"] = dyn["_ref_adm1_name"].fillna(dyn.get("region_name", dyn["region_id"])).astype(str)
                    if "_ref_country_name" in dyn:
                        dyn["display_country"] = dyn["_ref_country_name"].fillna(dyn["country"]).astype(str)
                else:
                    dyn["display_region"] = dyn.get("region_name", dyn["region_id"]).astype(str)
                    dyn["display_country"] = dyn["country"].astype(str)
                    dyn["latitude"] = pd.NA
                    dyn["longitude"] = pd.NA

                dyn_dates = dyn["week_date"].dropna().unique()
                pred = pd.concat([pred[~pred["week_date"].isin(dyn_dates)], dyn], ignore_index=True)
                if not xai.empty:
                    xai = pd.concat([xai[~xai["week_date"].isin(dyn_dates)], dyn], ignore_index=True)
                else:
                    xai = dyn.copy()
                if not decision.empty:
                    decision = pd.concat([decision[~decision["week_date"].isin(dyn_dates)], dyn], ignore_index=True)
                else:
                    decision = dyn.copy()
        except Exception:
            pass

    for frame in [xai, decision]:
        if not frame.empty and {
            "week_date", "region_id"
        }.issubset(frame.columns):
            frame["week_date"] = pd.to_datetime(
                frame["week_date"], errors="coerce"
            )
            frame["region_id"] = norm_id(frame["region_id"])

    return pred, xai, decision, ref


def score_index(row):
    """Return the stored normalized score on a 0–100 display scale."""
    value = row.get("prob_norm_0_1")
    if pd.notna(value):
        return max(0.0, min(1.0, float(value))) * 100

    value = row.get("prob_raw")
    if pd.notna(value):
        return max(0.0, min(1.0, float(value))) * 100

    return None


def tier_label(tier):
    return {
        "LOW": "Routine signal",
        "MODERATE": "Watch signal",
        "HIGH": "Elevated signal",
        "CRITICAL": "Urgent review signal",
    }.get(str(tier).upper(), "Unclassified signal")


def add_sources():
    st.markdown(
        "**Authoritative references:** "
        f"[WHO avian and zoonotic influenza]({WHO_FACT}) · "
        f"[WHO Q&A]({WHO_QA}) · "
        f"[CDC prevention]({CDC_PREVENT}) · "
        f"[WOAH avian influenza]({WOAH})"
    )


def match_artifact(frame, row):
    if frame is None or frame.empty or row is None:
        return None

    if not {"region_id", "week_date"}.issubset(frame.columns):
        return None

    found = frame[
        (frame["region_id"].astype(str) == str(row["region_id"]))
        & (
            frame["week_date"]
            == pd.Timestamp(row["week_date"])
        )
    ]

    if found.empty:
        return None

    return found.iloc[0]


def get_region_snapshot(pred, country, region_id, chosen_date=None):
    subset = country_rows(pred, country)
    subset = subset[
        subset["region_id"].astype(str) == str(region_id)
    ].copy()

    if subset.empty:
        return subset, None

    subset = subset.sort_values("week_date")

    if chosen_date is not None:
        exact = subset[
            subset["week_date"] == pd.Timestamp(chosen_date)
        ]
        if not exact.empty:
            return subset, exact.iloc[-1]

        earlier = subset[
            subset["week_date"] <= pd.Timestamp(chosen_date)
        ]
        if not earlier.empty:
            return subset, earlier.iloc[-1]

    return subset, subset.iloc[-1]


# =============================================================================
# Geographic map
# =============================================================================

def draw_map(frame, title="Regional surveillance context", selected_region=None):
    mapped = frame.copy()

    mapped["latitude"] = pd.to_numeric(
        mapped.get("latitude"), errors="coerce"
    )
    mapped["longitude"] = pd.to_numeric(
        mapped.get("longitude"), errors="coerce"
    )
    mapped = mapped.dropna(subset=["latitude", "longitude"])

    if mapped.empty:
        st.info(
            "Geographic centroids could not be matched for this selection. "
            "The regional results remain available in the table."
        )
        return

    mapped["risk_index"] = mapped.apply(score_index, axis=1)
    mapped["map_tier"] = mapped["risk_tier"].where(
        mapped["risk_tier"].isin(
            ["LOW", "MODERATE", "HIGH", "CRITICAL"]
        ),
        "UNKNOWN",
    )

    mapped["selected"] = (
        mapped["display_region"].eq(selected_region)
        if selected_region
        else False
    )

    tier_colors = {
        "LOW": [35, 132, 91, 220],
        "MODERATE": [213, 161, 38, 230],
        "HIGH": [232, 117, 50, 235],
        "CRITICAL": [199, 55, 55, 240],
        "UNKNOWN": [119, 119, 119, 210],
    }

    mapped["map_tier"] = mapped["map_tier"].fillna("UNKNOWN")
    mapped["marker_color"] = mapped["map_tier"].map(tier_colors)

    max_score = max(
        float(mapped["risk_index"].fillna(0).max()),
        1.0,
    )

    mapped["marker_radius"] = mapped["risk_index"].fillna(0).apply(
        lambda value: 3500 + 9000 * float(value) / max_score
    )
    mapped["tooltip_week"] = mapped["week_date"].astype(str)
    mapped["tooltip_score"] = mapped["risk_index"].round(1)
    mapped["selected_outline"] = mapped["selected"].apply(
        lambda selected: (
            [255, 255, 255, 255] if selected else [0, 0, 0, 0]
        )
    )

    if pdk is not None:
        layer = pdk.Layer(
            "ScatterplotLayer",
            data=mapped,
            get_position="[longitude, latitude]",
            get_fill_color="marker_color",
            get_line_color="selected_outline",
            get_radius="marker_radius",
            radius_min_pixels=5,
            radius_max_pixels=20,
            line_width_min_pixels=2,
            stroked=True,
            filled=True,
            pickable=True,
            auto_highlight=True,
        )

        view = pdk.ViewState(
            latitude=float(mapped["latitude"].median()),
            longitude=float(mapped["longitude"].median()),
            zoom=3.3,
            pitch=0,
            bearing=0,
        )

        tooltip = {
            "html": (
                "<b>{display_region}</b><br/>"
                "Country: {display_country}<br/>"
                "Risk index: {tooltip_score}<br/>"
                "Observation week: {tooltip_week}<br/>"
                "Signal: {map_tier}"
            ),
            "style": {
                "backgroundColor": "#111827",
                "color": "white",
            },
        }

        st.pydeck_chart(
            pdk.Deck(
                layers=[layer],
                initial_view_state=view,
                tooltip=tooltip,
                map_style=(
                    "https://basemaps.cartocdn.com/gl/"
                    "dark-matter-gl-style/style.json"
                ),
            ),
            use_container_width=True,
        )

    else:
        fig = go.Figure()

        tier_hex = {
            "LOW": "#23845b",
            "MODERATE": "#d5a126",
            "HIGH": "#e87532",
            "CRITICAL": "#c73737",
            "UNKNOWN": "#777777",
        }

        for tier, color in tier_hex.items():
            group = mapped[mapped["map_tier"] == tier]
            if group.empty:
                continue

            fig.add_trace(
                go.Scattergeo(
                    lat=group["latitude"],
                    lon=group["longitude"],
                    mode="markers",
                    marker={
                        "size": group["risk_index"].fillna(0).apply(
                            lambda value: 8 + 13 * float(value) / max_score
                        ),
                        "color": color,
                    },
                    name=tier.title(),
                    text=group["display_region"],
                    customdata=group[
                        [
                            "display_country",
                            "tooltip_score",
                            "tooltip_week",
                        ]
                    ].to_numpy(),
                    hovertemplate=(
                        "<b>%{text}</b><br>"
                        "Country: %{customdata[0]}<br>"
                        "Risk index: %{customdata[1]}<br>"
                        "Week: %{customdata[2]}"
                        "<extra></extra>"
                    ),
                )
            )

        fig.update_geos(
            projection_type="natural earth",
            bgcolor="#0e1117",
            showland=True,
            landcolor="#202833",
            showocean=True,
            oceancolor="#111923",
            showcountries=True,
            countrycolor="#64748b",
            showcoastlines=True,
            coastlinecolor="#64748b",
            showframe=False,
            fitbounds="locations",
        )

        fig.update_layout(
            paper_bgcolor="#0e1117",
            plot_bgcolor="#0e1117",
            font_color="#f3f6fa",
            title=title,
            height=530,
            margin={"l": 0, "r": 0, "t": 48, "b": 0},
            legend_title_text="Regional signal",
        )

        st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Markers show approximate administrative-area centroids, not precise "
        "incident locations. Colours represent stored regional analytical "
        "signals, not confirmed outbreaks. Geographic proximity does not "
        "prove transmission."
    )


# =============================================================================
# Stakeholder guidance
# =============================================================================

ROLE_OPTIONS = [
    "General public",
    "Poultry farm owner / manager",
    "Veterinary officer / field worker",
    "Doctor / healthcare worker",
    "Public-health official / epidemiologist",
    "Wildlife / conservation officer",
    "Environmental / meteorological analyst",
    "District administrator / emergency coordinator",
    "Policy maker",
    "Researcher / analyst",
]

ROLE_GUIDANCE = {
    "General public": {
        "purpose": "Understand personal safety and when to report a concern.",
        "actions": [
            "Do not touch sick or dead wild birds or other animals; keep children and pets away.",
            "Avoid unprotected contact with poultry, wildlife, droppings, or contaminated surfaces.",
            "Report unusual bird deaths to the local veterinary, wildlife, or municipal authority.",
            "If possible animal exposure is followed by symptoms, contact a healthcare professional promptly and mention the exposure.",
        ],
        "followup": "Record the general location, date, species if known, and approximate number from a safe distance. Do not present unverified claims as confirmed outbreaks.",
    },
    "Poultry farm owner / manager": {
        "purpose": "Reduce exposure and report unusual flock health changes early.",
        "actions": [
            "Limit unnecessary visitors and prevent contact between poultry and wild birds where feasible.",
            "Use established farm biosecurity and cleaning procedures; follow product labels and local rules.",
            "Record mortality, symptoms, feed/water changes, new arrivals, and recent movements.",
            "Contact the attending veterinarian or competent animal-health authority promptly about unusual illness or mortality.",
        ],
        "followup": "Keep records ready for veterinary review. Do not move, sell, or dispose of affected birds contrary to official instructions.",
    },
    "Veterinary officer / field worker": {
        "purpose": "Verify animal-health signals and coordinate surveillance through approved protocols.",
        "actions": [
            "Check report time, location, species, affected counts, duplicate reports, and reporting delay.",
            "Prioritize field verification and sampling according to official protocols and available resources.",
            "Review nearby animal-health and wildlife signals without assuming adjacency proves transmission.",
            "Escalate suspected events through established veterinary surveillance channels.",
        ],
        "followup": "Document verification status, authorized report identifiers, actions taken, responsible team, and next review time.",
    },
    "Doctor / healthcare worker": {
        "purpose": "Support safe assessment of possible exposure without diagnosing from regional risk.",
        "actions": [
            "Ask about relevant exposure using current local clinical protocols.",
            "For compatible illness after possible exposure, promptly consult infection-control and public-health teams.",
            "Use current official guidance for testing, precautions, treatment decisions, and reporting.",
            "For severe symptoms, follow emergency-care procedures.",
        ],
        "followup": "The regional score is not a patient-level infection probability. Follow clinical judgment and current national or state guidance.",
    },
    "Public-health official / epidemiologist": {
        "purpose": "Coordinate One Health situational awareness and prioritize verification.",
        "actions": [
            "Compare verified animal, wildlife, environmental, and privacy-protective aggregated human-health signals.",
            "Review temporal trends, uncertainty, coverage, and reporting delays before escalation.",
            "Coordinate information sharing with veterinary, wildlife, laboratory, and health teams.",
            "Use approved guidance for risk communication and response decisions.",
        ],
        "followup": "Keep source, timestamp, review decision, responsible authority, and closure status in the audit trail.",
    },
    "Wildlife / conservation officer": {
        "purpose": "Verify wildlife mortality reports and coordinate wildlife surveillance.",
        "actions": [
            "Do not handle carcasses without approved training, PPE, and procedures.",
            "Record species if known, location, date, approximate count, and observation confidence.",
            "Escalate unusual mortality through approved wildlife and veterinary reporting channels.",
            "Coordinate with environmental and animal-health teams where appropriate.",
        ],
        "followup": "A sighting or migration pattern is not proof of infection. Protect sensitive species and location data.",
    },
    "Environmental / meteorological analyst": {
        "purpose": "Assess whether environmental context is suitable and sufficiently complete.",
        "actions": [
            "Check measurement date, spatial resolution, units, missingness, and whether values are observed or modelled.",
            "Compare conditions with a clearly defined historical baseline where available.",
            "Report data gaps and avoid inferring transmission or causation from correlations.",
            "Share validated summaries with veterinary and public-health teams.",
        ],
        "followup": "Document source, processing method, coverage period, units, and known limitations.",
    },
    "District administrator / emergency coordinator": {
        "purpose": "Coordinate verification, resources, and follow-up across competent agencies.",
        "actions": [
            "Review the mapped area, evidence summary, data freshness, and outstanding verification tasks.",
            "Coordinate surveillance resources with authorized veterinary, wildlife, and public-health agencies.",
            "Assign a responsible team and follow-up time for each open task.",
            "Require authorized human review before public warnings or high-impact measures.",
        ],
        "followup": "Track action owner, deadline, status, evidence reviewed, and closure rationale.",
    },
    "Policy maker": {
        "purpose": "Review regional patterns and resource-allocation scenarios without relying on one score alone.",
        "actions": [
            "Review multi-region trends, data coverage, uncertainty, and observed outcomes.",
            "Compare resource options only with explicit assumptions and limitations.",
            "Request expert review of high-priority alerts and documented evidence.",
            "Avoid using model signals as the sole basis for policy.",
        ],
        "followup": "Review performance, false alarms, missed events, lead time, equity, and accountability.",
    },
    "Researcher / analyst": {
        "purpose": "Enable reproducible analysis and critical review of evidence.",
        "actions": [
            "Inspect observation dates, feature provenance, missingness, spatial joins, and temporal alignment.",
            "Distinguish model attributions from causal effects and historical predictions from forecasts.",
            "Use chronological evaluation and check for temporal and geographic leakage.",
            "Export aggregate, documented results and preserve code, data, and version metadata.",
        ],
        "followup": "Report hypotheses, measured results, simulated outputs, and limitations separately.",
    },
}


def urgent_guidance(observation, exposure, symptoms):
    actions = []
    priority = "Routine review"

    human_symptoms = (
        symptoms == "Yes"
        or observation
        == "A person has symptoms after possible animal exposure"
    )

    human_exposure = (
        exposure == "Yes"
        or observation
        == "Direct/unprotected contact with sick or dead birds/animals"
    )

    animal_concern = observation in {
        "One dead wild bird",
        "Multiple sick/dead wild birds",
        "Sick poultry or unusual poultry deaths",
        "Sudden deaths across a flock",
        "Other unusual animal/wildlife concern",
    }

    if human_symptoms:
        priority = "Prompt health assessment"
        actions.extend([
            "Contact a healthcare professional or local public-health service promptly and mention the possible animal exposure.",
            "Follow official instructions about assessment, testing, monitoring, and precautions. Seek emergency care for severe symptoms.",
        ])
    elif human_exposure:
        priority = "Exposure precautions"
        actions.extend([
            "Stop further contact, wash hands with soap and water, and safely remove contaminated clothing if relevant.",
            "Contact a healthcare professional or local public-health service for advice, especially if symptoms develop.",
        ])

    if animal_concern:
        if priority == "Routine review":
            priority = "Urgent animal-health verification"
        else:
            priority += " and animal-health verification"

        actions.extend([
            "Keep people and pets away. Do not touch, collect, transport, or dispose of sick or dead birds yourself.",
            "Report the observation promptly to the relevant veterinary, wildlife, or municipal authority and follow its instructions.",
        ])

    if not actions:
        actions = [
            "No specific incident was selected. Continue routine prevention, monitor official local notices, and report unusual animal illness or mortality promptly."
        ]

    return priority, actions


# =============================================================================
# Navigation
# =============================================================================

st.sidebar.title("Epidemic Prediction System")
st.sidebar.caption("One Health surveillance and decision support")
st.sidebar.markdown("---")

NAV_GROUPS = {
    "OVERVIEW": ["Home"],
    "ASSESS AND RESPOND": [
        "Prediction explorer",
        "Situation assessment",
        "Area watch and map",
    ],
    "PREVENTION AND GUIDANCE": [
        "Prevention and guidance",
    ],
    "ANALYSIS": [
        "Scenario and comparison",
        "Reports and research",
    ],
}

PAGE_ALIASES = {
    "Home": "Home",
    "Prediction explorer": "Prediction explorer",
    "Situation assessment": "Situation assessment",
    "Area watch and map": "Area watch & map",
    "Prevention and guidance": "Prevention and guidance",
    "Scenario and comparison": "Scenario & comparison",
    "Reports and research": "Reports & research",
}

if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Home"

for section_title, section_pages in NAV_GROUPS.items():
    st.sidebar.markdown(
        f"<div class='nav-section-title'>{section_title}</div>",
        unsafe_allow_html=True,
    )

    for nav_label in section_pages:
        active = st.session_state["active_page"] == nav_label

        if st.sidebar.button(
            nav_label,
            key="nav_" + re.sub(
                r"[^a-z0-9]+", "_", nav_label.lower()
            ).strip("_"),
            type="primary" if active else "secondary",
            use_container_width=True,
        ):
            st.session_state["active_page"] = nav_label
            st.rerun()

page = PAGE_ALIASES[st.session_state["active_page"]]

st.sidebar.markdown("---")
st.sidebar.caption(
    "Historical regional signals only. Not a diagnostic tool or official "
    "alerting service. Verify current conditions with competent authorities."
)

try:
    pred, xai, decision, geo_ref = load_all()
except Exception as exc:
    st.error(f"Could not load the project data: {exc}")
    pred, xai, decision, geo_ref = (
        None, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    )

if pred is not None and not pred.empty:
    latest_global = pred["week_date"].max()
    st.sidebar.markdown(
        f"**Latest surveillance horizon**\n\n{latest_global:%d %b %Y}"
    )
else:
    latest_global = None

st.sidebar.markdown("---")
st.sidebar.subheader("Live Forecast Ingestion")
st.sidebar.caption("Ingest live Open-Meteo weather and run 5-seed Control A ensemble.")
default_target = date(2026, 10, 26)
selected_target = st.sidebar.date_input("Forecast horizon (Monday)", value=default_target)
if st.sidebar.button("Fetch Live Weather & Forecast", type="primary", use_container_width=True):
    if selected_target.weekday() != 0:
        st.sidebar.error("Target horizon must be a Monday.")
    else:
        with st.sidebar.status("Running prospective pipeline...", expanded=True) as status:
            st.write(f"Fetching Open-Meteo weather for week starting {selected_target}...")
            py_exe = ROOT / ".venv_model/Scripts/python.exe"
            pipe_script = ROOT / "scripts/run_live_ingestion_pipeline.py"
            proc = subprocess.run(
                [str(py_exe), str(pipe_script), "--target-date", selected_target.isoformat()],
                cwd=str(ROOT), capture_output=True, text=True
            )
            if proc.returncode == 0:
                status.update(label="Sync complete! Reloading...", state="complete")
                st.cache_data.clear()
                st.cache_resource.clear()
                st.rerun()
            else:
                status.update(label="Pipeline execution failed", state="error")
                st.sidebar.error(proc.stderr[-1000:] if proc.stderr else proc.stdout[-1000:])


# =============================================================================
# HOME
# =============================================================================

if page == "Home":
    st.markdown(
        """
        <div class="hero">
            <h1>Avian Influenza Surveillance</h1>
            <p>
                Understand regional signals, assess reported concerns,
                explore geographic patterns, and find practical prevention
                guidance through a One Health approach.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if pred is None or pred.empty:
        st.error(
            f"Regional prediction data could not be found at: {PREDICTIONS}. "
            "Check that the data folder is beside app.py."
        )

    else:
        latest = pred["week_date"].max()
        snapshot = pred[pred["week_date"] == latest].copy()

        counts = snapshot["risk_tier"].value_counts().reindex(
            ["LOW", "MODERATE", "HIGH", "CRITICAL"],
            fill_value=0,
        )

        st.caption(
            f"Latest packaged observation: {latest:%d %b %Y}. "
            "This is historical information, not a live outbreak feed."
        )

        st.subheader("Regional overview")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Areas represented", f"{len(snapshot):,}")
        c2.metric("Routine signals", f"{int(counts['LOW']):,}")
        c3.metric("Watch signals", f"{int(counts['MODERATE']):,}")
        c4.metric(
            "Elevated signals",
            f"{int(counts['HIGH'] + counts['CRITICAL']):,}",
        )

        st.caption(
            "Counts describe stored analytical signal categories, not "
            "confirmed outbreaks or infected people."
        )

        st.subheader("Geographic surveillance context")

        country_codes = country_options(snapshot)
        default_country = country_codes[0]

        home_country = st.selectbox(
            "Select a country or surveillance area",
            country_codes,
            format_func=country_display,
            key="home_country",
        )

        home_map = country_rows(snapshot, home_country)

        draw_map(
            home_map,
            (
                f"Regional signals · "
                f"{country_display(home_country)}"
                f" · {latest:%d %b %Y}"
            ),
        )

        st.subheader("What would you like to do?")

        card1, card2 = st.columns(2)

        with card1:
            st.markdown(
                """
                <div class="section-card">
                    <h3>Situation assessment</h3>
                    <p>
                        Describe an observed concern, select an administrative
                        area, and review the regional signal, geographic
                        context, and recommended next steps.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if st.button(
                "Start an assessment",
                type="primary",
                use_container_width=True,
                key="home_assess",
            ):
                st.session_state["active_page"] = "Situation assessment"
                st.rerun()

        with card2:
            st.markdown(
                """
                <div class="section-card">
                    <h3>Prevention and guidance</h3>
                    <p>
                        Find practical information for the public, healthcare
                        workers, veterinary teams, and researchers.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if st.button(
                "Explore prevention guidance",
                use_container_width=True,
                key="home_guidance",
            ):
                st.session_state["active_page"] = "Prevention and guidance"
                st.rerun()

        st.subheader("How to interpret this page")

        st.markdown(
            """
            - **Regional signal:** a model-derived indicator that helps
              prioritise further review.
            - **Geographic context:** the distribution of stored signals
              across mapped administrative areas.
            - **Incident assessment:** a workflow for describing an observed
              concern and identifying appropriate reporting or safety steps.
            - **Verification:** suspected outbreaks must be assessed through
              the relevant veterinary, wildlife, and public-health authorities.
            """
        )

        add_sources()


# =============================================================================
# PREDICTION EXPLORER
# =============================================================================

elif page == "Prediction explorer":
    st.markdown(
        """
        <div class="hero">
            <h1>Prediction explorer</h1>
            <p>
                Inspect the model's packaged regional predictions for a chosen
                country, administrative area, and available prediction week.
                Review the score, stored model evidence, recent history, and map.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if pred is None or pred.empty:
        st.error("Prediction data is unavailable. Check the packaged Model D prediction CSV.")
    else:
        st.info(
            "This page explores predictions already generated and stored in the project. "
            "The selected date is a prediction/observation week present in the packaged data; "
            "it does not create a new forecast for an arbitrary future date. "
            "The packaged graph currently ends on 03 Aug 2026, and future-aligned input "
            "features are required before a future-week forecast can be claimed."
        )

        countries = country_options(pred)
        c1, c2, c3 = st.columns([1, 1.25, 1.25])

        selected_country = c1.selectbox(
            "Country",
            countries,
            format_func=country_display,
            key="prediction_explorer_country",
        )
        country_pred = country_rows(pred, selected_country).copy()

        if country_pred.empty:
            st.warning("No packaged predictions are available for this country.")
        else:
            available_dates = sorted(country_pred["week_date"].dropna().unique())
            selected_prediction_date = c2.selectbox(
                "Prediction week available in data",
                available_dates,
                index=len(available_dates) - 1,
                format_func=lambda value: pd.Timestamp(value).strftime("%d %b %Y"),
                key="prediction_explorer_date",
            )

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

            selected_region_label = c3.selectbox(
                "Administrative area",
                list(region_label_to_id.keys()),
                key="prediction_explorer_region",
            )
            selected_region_id = region_label_to_id[selected_region_label]

            date_stamp = pd.Timestamp(selected_prediction_date)
            selected_rows = country_pred[
                (country_pred["week_date"] == date_stamp)
                & (country_pred["region_id"].astype(str) == selected_region_id)
            ]

            if selected_rows.empty:
                st.warning(
                    "No prediction row exists for this area and week. Choose another available week."
                )
            else:
                selected_row = selected_rows.iloc[-1]
                score = score_index(selected_row)
                raw_probability = pd.to_numeric(
                    selected_row.get("prob_raw"), errors="coerce"
                )
                normalized = pd.to_numeric(
                    selected_row.get("prob_norm_0_1"), errors="coerce"
                )
                tier = clean_text(selected_row.get("risk_tier"), "UNKNOWN").upper()

                st.divider()
                st.subheader("Selected model prediction")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric(
                    "Normalized regional index",
                    f"{score:.1f}/100" if score is not None else "Unavailable",
                )
                m2.metric("Signal category", tier_label(tier))
                m3.metric(
                    "Raw model output",
                    f"{raw_probability:.4f}" if pd.notna(raw_probability) else "Unavailable",
                )
                m4.metric(
                    "Prediction week",
                    date_stamp.strftime("%d %b %Y"),
                )

                st.caption(
                    "The normalized index is a model-derived operational score, not a confirmed "
                    "outbreak, patient-level infection probability, or guarantee of future events. "
                    "The raw output should only be interpreted as a probability if its calibration "
                    "and target definition support that interpretation."
                )

                detail_left, detail_right = st.columns([1, 1])
                with detail_left:
                    st.markdown("**Prediction record**")
                    details = {
                        "Country": country_display(selected_country),
                        "Administrative area": clean_text(
                            selected_row.get("display_region", selected_row.get("region_name"))
                        ),
                        "Region identifier": selected_region_id,
                        "Prediction week": date_stamp.strftime("%Y-%m-%d"),
                        "Signal category": tier,
                        "Country threshold": selected_row.get("country_threshold", "Not available"),
                        "Standard alert indicator": selected_row.get("alert_flag_standard", "Not available"),
                        "Momentum-gated indicator": selected_row.get("alert_flag_momentum_gated", "Not available"),
                    }
                    st.dataframe(
                        pd.DataFrame([{"Field": key, "Value": value} for key, value in details.items()]),
                        use_container_width=True,
                        hide_index=True,
                    )

                with detail_right:
                    st.markdown("**Stored model explanation**")

                    # Match the explanation to country + area ID + exact week in this page.
                    # This avoids selecting another country's row when region IDs are reused.
                    def selected_artifact(frame):
                        if frame is None or frame.empty:
                            return None
                        needed = {"region_id", "week_date"}
                        if not needed.issubset(frame.columns):
                            return None
                        candidate = frame.copy()
                        candidate["week_date"] = pd.to_datetime(
                            candidate["week_date"], errors="coerce"
                        )
                        mask = (
                            candidate["region_id"].astype(str).eq(selected_region_id)
                            & candidate["week_date"].eq(date_stamp)
                        )
                        if "country" in candidate.columns:
                            aliases = country_aliases(selected_country)
                            mask &= candidate["country"].astype(str).str.strip().str.upper().isin(aliases)
                        if "region_name" in candidate.columns:
                            chosen_name = clean_text(
                                selected_row.get("region_name"), ""
                            ).casefold()
                            if chosen_name:
                                name_mask = candidate["region_name"].astype(str).str.strip().str.casefold().eq(chosen_name)
                                mask &= name_mask
                        matches = candidate.loc[mask]
                        return matches.iloc[0] if len(matches) == 1 else None

                    xai_row = selected_artifact(xai)
                    decision_row = selected_artifact(decision)
                    explanation_shown = False

                    if xai_row is not None:
                        for i in range(1, 4):
                            feature = clean_text(xai_row.get(f"top{i}_overall_feature"), "")
                            attribution = pd.to_numeric(
                                xai_row.get(f"top{i}_overall_attr_mean"), errors="coerce"
                            )
                            if feature and pd.notna(attribution):
                                st.write(
                                    f"{i}. **{feature.replace('_', ' ')}** — "
                                    f"attribution {attribution:+.4f}"
                                )
                                explanation_shown = True

                        confidence = clean_text(
                            xai_row.get("confidence_rating"), "Not available"
                        )
                        sigma = pd.to_numeric(
                            xai_row.get("prob_seed_std", xai_row.get("uncertainty_sigma")),
                            errors="coerce",
                        )
                        st.write(f"**Ensemble confidence label:** {confidence.replace('_', ' ').title()}")
                        if pd.notna(sigma):
                            st.write(f"**Across-seed spread (σ):** {sigma:.4f}")
                        st.caption(
                            "Feature attributions describe model associations, not causal effects. "
                            "Across-seed spread is a variability indicator, not a complete predictive interval."
                        )
                        explanation_shown = True

                    if decision_row is not None:
                        driver = clean_text(decision_row.get("primary_driver"), "")
                        environment = clean_text(decision_row.get("environmental_trigger"), "")
                        if driver:
                            st.write(f"**Primary model-associated driver:** {driver.replace('_', ' ')}")
                            explanation_shown = True
                        if environment:
                            st.write(f"**Environmental signal recorded:** {environment.replace('_', ' ')}")
                            explanation_shown = True
                        neighbours = clean_text(
                            decision_row.get("bordering_spillover_regions"), ""
                        )
                        if neighbours:
                            st.write(f"**Stored neighbouring-area context:** {neighbours}")

                    if not explanation_shown:
                        st.info(
                            "No unambiguous explanation record was found for this exact country, "
                            "area, and week. The prediction is shown without inventing an explanation."
                        )

                st.subheader("Recent history for this area")
                history = country_pred[
                    country_pred["region_id"].astype(str).eq(selected_region_id)
                    & (country_pred["week_date"] <= date_stamp)
                ].sort_values("week_date").tail(24).copy()
                history["risk_index_0_100"] = history.apply(score_index, axis=1)
                history = history.dropna(subset=["risk_index_0_100"])

                if len(history) >= 2:
                    trend_fig = px.line(
                        history,
                        x="week_date",
                        y="risk_index_0_100",
                        markers=True,
                        title="Stored regional index over preceding available weeks",
                        labels={
                            "week_date": "Prediction week",
                            "risk_index_0_100": "Normalized regional index (0–100)",
                        },
                    )
                    trend_fig.update_layout(
                        height=330,
                        margin={"l": 0, "r": 0, "t": 45, "b": 0},
                    )
                    st.plotly_chart(trend_fig, use_container_width=True)
                else:
                    st.info("There are not enough earlier prediction rows to display a trend.")

                st.subheader("Geographic context for the selected week")
                map_snapshot = country_pred[country_pred["week_date"] == date_stamp].copy()
                draw_map(
                    map_snapshot,
                    f"Model prediction signals · {country_display(selected_country)} · {date_stamp:%d %b %Y}",
                    clean_text(selected_row.get("display_region"), ""),
                )

                st.download_button(
                    "Download selected prediction record (CSV)",
                    selected_row.to_frame().T.to_csv(index=False).encode("utf-8"),
                    file_name=(
                        f"prediction_{selected_region_id}_{date_stamp:%Y%m%d}.csv"
                    ),
                    mime="text/csv",
                    key="prediction_explorer_download",
                )

                st.warning(
                    "Future forecasting is not enabled by this page yet. The current graph and "
                    "inference script evaluate packaged snapshots through 03 Aug 2026; producing "
                    "a forecast beyond the available data requires future-aligned feature inputs "
                    "and a validated forecast-generation procedure."
                )


# =============================================================================
# SITUATION ASSESSMENT
# =============================================================================

elif page == "Situation assessment":
    st.markdown(
        """
        <div class="hero">
            <h1>Situation assessment</h1>
            <p>
                Select an area, describe the concern, and receive a regional
                summary, geographic context, evidence explanation, and
                actions relevant to your role.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if pred is None or pred.empty:
        st.error("Regional prediction data is unavailable.")

    else:
        latest = pred["week_date"].max()

        st.warning(
            f"The latest packaged regional observation is "
            f"**{latest:%d %b %Y}**. It is not a live feed."
        )

        st.subheader("1. Where and when?")

        c1, c2, c3 = st.columns([1, 1.3, 1])

        countries = country_options(pred)

        country = c1.selectbox(
            "Country",
            countries,
            format_func=country_display,
            key="assessment_country",
        )

        country_rows_df = country_rows(pred, country)

        if country_rows_df.empty:
            st.warning(f"No regional prediction rows are available for {country_display(country)}.")
            st.stop()

        region_table = country_rows_df[
            ["region_id", "region_name", "display_region"]
        ].drop_duplicates("region_id").copy()

        region_table["region_id"] = norm_id(region_table["region_id"])

        labels = {}

        for record in region_table.itertuples(index=False):
            label = clean_text(
                record.display_region,
                "Administrative area name unavailable",
            )

            if re.match(r"^\d{4,}B[0-9A-Z]+$", label, flags=re.IGNORECASE):
                label = "Administrative area name unavailable"

            labels[str(record.region_id)] = label

        duplicates = {}
        for label in labels.values():
            duplicates[label.casefold()] = duplicates.get(
                label.casefold(), 0
            ) + 1

        seen = {}
        for rid, label in list(labels.items()):
            if duplicates[label.casefold()] > 1:
                seen[label.casefold()] = seen.get(label.casefold(), 0) + 1
                labels[rid] = f"{label} (area {seen[label.casefold()]})"

        region_table["region_id"] = norm_id(region_table["region_id"])
        region_table = region_table.sort_values(
            "display_region",
            key=lambda col: col.astype(str).str.casefold(),
        )

        region_ids = region_table["region_id"].astype(str).tolist()

        selected_region_id = c2.selectbox(
            "Administrative area",
            region_ids,
            format_func=lambda rid: labels.get(
                str(rid), "Administrative area name unavailable"
            ),
            key="assessment_region",
        )

        graph_cutoff = date(2026, 8, 3)
        stored_dates = sorted(
            pd.Timestamp(value).date()
            for value in country_rows_df["week_date"].dropna().unique()
        )

        date_mode = c3.radio(
            "Date mode",
            ["Historical data", "Future-week scenario"],
            horizontal=False,
            key="assessment_date_mode",
        )

        if date_mode == "Historical data":
            # Calendar allows the user to choose any date; stored data is matched
            # to the most recent available week at or before that chosen date.
            historical_min = min(stored_dates) if stored_dates else date(2020, 1, 6)
            historical_max = max(stored_dates) if stored_dates else graph_cutoff
            selected_date = c3.date_input(
                "Choose a date",
                value=historical_max,
                min_value=historical_min,
                max_value=historical_max,
                key="assessment_date_calendar",
                help="A selected date is matched to the latest stored observation week on or before it.",
            )
        else:
            selected_date = c3.date_input(
                "Choose future week start (Monday)",
                value=graph_cutoff + timedelta(days=7),
                min_value=graph_cutoff + timedelta(days=7),
                max_value=graph_cutoff + timedelta(weeks=104),
                key="assessment_future_date_calendar",
                help="Future scenarios require a Monday week-start date after the graph cutoff.",
            )
            st.caption(
                "Future-feature strategy: persistence-input scenario. The latest observed "
                "ADM1 and country features are reused because actual future features are not "
                "available in the packaged graph."
            )

        st.subheader("2. Describe the situation")

        c4, c5 = st.columns(2)

        role = c4.selectbox(
            "Your role",
            ROLE_OPTIONS,
            key="assessment_role",
        )

        observation = c5.selectbox(
            "What best describes the concern?",
            [
                "No specific incident — checking regional context",
                "One dead wild bird",
                "Multiple sick/dead wild birds",
                "Sick poultry or unusual poultry deaths",
                "Sudden deaths across a flock",
                "Direct/unprotected contact with sick or dead birds/animals",
                "A person has symptoms after possible animal exposure",
                "Other unusual animal/wildlife concern",
            ],
            key="assessment_observation",
        )

        c6, c7, c8 = st.columns(3)

        affected = c6.selectbox(
            "Approximate number affected",
            [
                "None / not applicable",
                "1",
                "2–5",
                "6–20",
                "More than 20",
                "Unknown",
            ],
            key="assessment_affected",
        )

        exposure = c7.selectbox(
            "Direct/unprotected human contact?",
            ["No", "Yes", "Unsure", "Not applicable"],
            key="assessment_exposure",
        )

        symptoms = c8.selectbox(
            "Human symptoms after possible exposure?",
            ["No", "Yes", "Unsure", "Not applicable"],
            key="assessment_symptoms",
        )

        assessment_type = st.selectbox(
            "Assessment type",
            [
                "Historical surveillance context",
                "Compare with previous period",
                "Hypothetical scenario review",
            ],
            key="assessment_type",
        )

        notes = st.text_area(
            "Additional factual observations (optional)",
            placeholder=(
                "When it began, species if known, visible changes. "
                "Do not enter names, exact home addresses, or personal medical details."
            ),
            key="assessment_notes",
        )

        submitted = st.button(
            "Generate assessment",
            type="primary",
            use_container_width=True,
            key="generate_assessment",
        )

        if submitted:
            region_id = str(selected_region_id)

            future_scenario_row = None
            future_scenario_frame = None

            if date_mode == "Future-week scenario":
                if selected_date.weekday() != 0:
                    st.error("Please select a Monday to align with Model D's weekly graph.")
                    st.stop()

                model_python = ROOT / ".venv_model/Scripts/python.exe"
                inference_script = ROOT / "scripts/run_date_selected_future_scenario.py"
                output_path = (
                    ROOT / "outputs/model_d"
                    / f"date_selected_future_scenario_{selected_date:%Y%m%d}.csv"
                )

                if not model_python.exists():
                    st.error(f"Model environment not found: {model_python}")
                    st.stop()
                if not inference_script.exists():
                    st.error(f"Future inference script not found: {inference_script}")
                    st.stop()

                command = [
                    str(model_python), str(inference_script),
                    "--date", selected_date.isoformat(),
                    "--output", str(output_path),
                ]
                with st.spinner("Generating the future-week scenario with the Model D ensemble..."):
                    try:
                        result = subprocess.run(
                            command, cwd=str(ROOT), capture_output=True,
                            text=True, timeout=1800, check=False,
                        )
                    except subprocess.TimeoutExpired:
                        st.error("Scenario generation exceeded 30 minutes.")
                        st.stop()
                    except Exception as exc:
                        st.error(f"Could not start scenario generation: {exc}")
                        st.stop()

                if result.returncode != 0 or not output_path.exists():
                    st.error("Scenario generation failed; no prediction is displayed.")
                    if result.stderr:
                        st.code(result.stderr[-8000:])
                    st.stop()

                future_scenario_frame = pd.read_csv(output_path)
                future_scenario_frame["region_id"] = norm_id(future_scenario_frame["region_id"])
                aliases = country_aliases(country)
                future_country_rows = future_scenario_frame[
                    future_scenario_frame["country"].astype(str).str.upper().isin(aliases)
                ]
                selected_future = future_country_rows[
                    future_country_rows["region_id"].astype(str).eq(region_id)
                ]
                if selected_future.empty:
                    st.error(
                        "The generated scenario does not contain this country/region combination."
                    )
                    st.stop()
                future_scenario_row = selected_future.iloc[0]

                # Map the generated raw score into the existing detail rendering
                # without implying it is a calibrated probability.
                row = pd.Series({
                    "week_date": pd.Timestamp(selected_date),
                    "region_id": region_id,
                    "country": country,
                    "display_region": labels.get(region_id, region_id),
                    "region_name": labels.get(region_id, region_id),
                    "risk_tier": "SCENARIO",
                    "prob_raw": future_scenario_row.get("prob_raw_generated"),
                    "prob_norm_0_1": pd.NA,
                    "country_threshold": "Not applied to unvalidated scenario",
                    "alert_flag_standard": "Not generated",
                    "alert_flag_momentum_gated": "Not generated",
                })
                history = country_rows_df[
                    country_rows_df["region_id"].astype(str).eq(region_id)
                ].sort_values("week_date")
            else:
                # A calendar date can fall between weekly snapshots; use the latest
                # stored observation on or before that date and disclose the match.
                history, row = get_region_snapshot(
                    pred, country, region_id, pd.Timestamp(selected_date)
                )
                if row is not None:
                    prior = history[history["week_date"].dt.date <= selected_date]
                    if not prior.empty:
                        row = prior.iloc[-1]

            if row is None:
                st.error(
                    "No regional observation is available on or before the selected date."
                )
            else:
                if date_mode == "Future-week scenario":
                    st.warning(
                        f"**Persistence-input scenario — not a validated forecast.** "
                        f"Target week: {selected_date:%d %b %Y}; input cutoff: "
                        f"{future_scenario_row.get('input_cutoff_week')}; horizon: "
                        f"{future_scenario_row.get('forecast_horizon_weeks')} week(s). "
                        "The latest observed features were carried forward. Raw model scores "
                        "are not calibrated future outbreak probabilities."
                    )
                elif pd.Timestamp(row["week_date"]).date() != selected_date:
                    st.info(
                        f"No stored snapshot exists for {selected_date:%d %b %Y}. "
                        f"Showing the latest available stored week on or before it: "
                        f"{pd.Timestamp(row['week_date']):%d %b %Y}."
                    )

                score = (
                    max(0.0, min(1.0, float(future_scenario_row["prob_raw_generated"]))) * 100
                    if future_scenario_row is not None
                    and pd.notna(future_scenario_row.get("prob_raw_generated"))
                    else score_index(row)
                )
                tier = clean_text(row.get("risk_tier"), "UNKNOWN").upper()

                freshness = (
                    pd.Timestamp.today().normalize()
                    - pd.Timestamp(row["week_date"]).normalize()
                ).days

                assessment = {
                    "country": str(country),
                    "region_id": region_id,
                    "region": str(
                        row.get("display_region", row.get("region_name"))
                    ),
                    "date": pd.Timestamp(row["week_date"]).isoformat(),
                    "role": role,
                    "observation": observation,
                    "affected_count": affected,
                    "exposure": exposure,
                    "symptoms": symptoms,
                    "assessment_type": assessment_type,
                    "notes": notes.strip(),
                    "score_index": score,
                    "tier": tier,
                    "freshness_days": int(freshness),
                }

                st.session_state["last_assessment"] = assessment

                st.divider()
                st.header("Assessment results")

                if freshness > 45:
                    st.warning(
                        f"This regional observation is {freshness} days old. "
                        "Treat it as historical context, not current local status."
                    )

                a, b, c, d = st.columns(4)

                a.metric(
                    "Scenario score × 100" if future_scenario_row is not None else "Regional risk index",
                    f"{score:.1f}/100" if score is not None else "Unavailable",
                )
                b.metric(
                    "Scenario output" if future_scenario_row is not None else "Signal category",
                    "Unvalidated scenario" if future_scenario_row is not None else tier_label(tier),
                )
                c.metric(
                    "Observation date",
                    pd.Timestamp(row["week_date"]).strftime("%d %b %Y"),
                )
                d.metric(
                    "Selected area",
                    str(row.get("display_region", row.get("region_name"))),
                )

                st.caption(
                    (
                        "Scenario score × 100 is the raw sigmoid output displayed on a 0–100 scale "
                        "for readability; it is not calibrated and is not a probability claim. "
                        "The scenario does not generate alert thresholds or stored explanations."
                    )
                    if future_scenario_row is not None
                    else
                    "The 0–100 score is a normalized regional index, not a "
                    "probability of infection, confirmed outbreak status, or "
                    "clinical severity. Incident details affect the recommended "
                    "response, not the trained model score."
                )

                trend = history.sort_values("week_date").tail(12).copy()

                if not trend.empty:
                    trend["risk_index"] = trend.apply(score_index, axis=1)
                    trend = trend.dropna(subset=["risk_index"])

                    if len(trend) > 1:
                        st.subheader("How the regional signal has changed")

                        fig = px.line(
                            trend,
                            x="week_date",
                            y="risk_index",
                            markers=True,
                            title="Regional index over recent available observations",
                            labels={
                                "week_date": "Observation week",
                                "risk_index": "Normalized index (0–100)",
                            },
                        )

                        fig.update_layout(
                            height=300,
                            margin={"l": 0, "r": 0, "t": 45, "b": 0},
                        )

                        st.plotly_chart(fig, use_container_width=True)

                st.subheader("Geographic context")

                if future_scenario_row is not None:
                    st.info(
                        "The generated scenario CSV currently provides regional scores but not "
                        "joined centroid coordinates in this assessment flow. The map below is "
                        "therefore omitted rather than showing historical values as future results."
                    )
                else:
                    snapshot = country_rows(pred, country)
                    snapshot = snapshot[
                        snapshot["week_date"] == pd.Timestamp(row["week_date"])
                    ].copy()

                    draw_map(
                        snapshot,
                        (
                            f"Regional surveillance context · {country_display(country)} · "
                            f"{pd.Timestamp(row['week_date']):%d %b %Y}"
                        ),
                        str(row.get("display_region")),
                    )

                st.subheader("Why this area was flagged")

                xai_row = match_artifact(xai, row)
                decision_row = match_artifact(decision, row)

                if xai_row is not None:
                    top = []

                    for i in range(1, 4):
                        feature = clean_text(
                            xai_row.get(f"top{i}_overall_feature"), ""
                        )
                        attribution = pd.to_numeric(
                            xai_row.get(f"top{i}_overall_attr_mean"),
                            errors="coerce",
                        )

                        if feature and pd.notna(attribution):
                            top.append(
                                {
                                    "Signal": feature.replace("_", " "),
                                    "Attribution (model scale)": float(attribution),
                                }
                            )

                    if top:
                        feature_df = pd.DataFrame(top)

                        fig = px.bar(
                            feature_df,
                            x="Attribution (model scale)",
                            y="Signal",
                            orientation="h",
                            title="Stored model attribution signals",
                            color="Attribution (model scale)",
                            color_continuous_scale="RdBu",
                        )

                        fig.update_layout(
                            height=280,
                            margin={"l": 0, "r": 0, "t": 45, "b": 0},
                        )

                        st.plotly_chart(fig, use_container_width=True)

                    confidence = clean_text(
                        xai_row.get("confidence_rating"), "Not available"
                    )
                    seed_sd = pd.to_numeric(
                        xai_row.get("prob_seed_std"), errors="coerce"
                    )

                    st.write(
                        f"**Ensemble agreement:** "
                        f"{confidence.replace('_', ' ').title()}"
                        + (
                            f" · seed spread statistic: {seed_sd:.3f}"
                            if pd.notna(seed_sd)
                            else ""
                        )
                    )

                    st.caption(
                        "These attributions describe which inputs influenced "
                        "the model output. They are not proof that those factors "
                        "caused an outbreak."
                    )

                else:
                    st.info(
                        "A stored feature explanation is unavailable for this "
                        "exact area and observation week. The regional score is "
                        "shown without inventing a biological cause."
                    )

                if decision_row is not None:
                    driver = clean_text(
                        decision_row.get("primary_driver"), ""
                    )
                    environment = clean_text(
                        decision_row.get("environmental_trigger"), ""
                    )

                    if driver or environment:
                        st.markdown("**Available evidence signals**")

                        if driver:
                            st.write(
                                f"- Main model-associated signal: "
                                f"`{driver.replace('_', ' ')}`"
                            )

                        if environment:
                            st.write(
                                f"- Environmental signal: "
                                f"`{environment.replace('_', ' ')}`"
                            )

                    st.caption(
                        "Stored explanations are model-associated evidence, "
                        "not causal proof. This application does not automatically "
                        "recommend high-impact interventions."
                    )

                st.subheader("Recommended next steps for your role")

                priority, actions = urgent_guidance(
                    observation, exposure, symptoms
                )

                incident_selected = (
                    observation
                    != "No specific incident — checking regional context"
                )

                if not incident_selected and priority == "Routine review":
                    if tier in {"HIGH", "CRITICAL"}:
                        priority = "Priority regional verification"
                        actions = [
                            "Review current official veterinary and public-health notices for this area.",
                            "Prioritize verification of animal-health reports and check whether the regional signal is supported by recent observations.",
                            "Escalate decisions to the competent authority; the stored model signal alone does not confirm an outbreak.",
                        ]
                    elif tier == "MODERATE":
                        priority = "Watch and verify"
                        actions = [
                            "Check current official notices and review recent local animal-health observations.",
                            "Continue routine prevention and report unusual illness or mortality promptly.",
                        ]

                if priority == "Routine review":
                    st.info(f"Priority: {priority}")
                else:
                    st.warning(f"Priority: {priority}")

                role_info = ROLE_GUIDANCE[role]
                st.markdown(f"**Role focus:** {role_info['purpose']}")

                for action in actions:
                    st.markdown(f"- {action}")

                for action in role_info["actions"]:
                    st.markdown(f"- {action}")

                st.markdown(f"**Follow-up:** {role_info['followup']}")

                st.subheader("Assessment record")

                saved = assessment.copy()
                saved["generated_at_local"] = datetime.now().isoformat(
                    timespec="seconds"
                )
                saved["source_note"] = (
                    "Packaged historical regional model output; "
                    "not a live official feed."
                )

                st.download_button(
                    "Download assessment summary (JSON)",
                    json.dumps(
                        saved, indent=2, ensure_ascii=False
                    ).encode("utf-8"),
                    file_name="epidemic_risk_assessment.json",
                    mime="application/json",
                )

                st.download_button(
                    "Download assessment summary (CSV)",
                    pd.DataFrame([saved]).to_csv(index=False).encode("utf-8"),
                    file_name="epidemic_risk_assessment.csv",
                    mime="text/csv",
                )

                if future_scenario_row is not None:
                    st.download_button(
                        "Download generated future scenario row (CSV)",
                        future_scenario_row.to_frame().T.to_csv(index=False).encode("utf-8"),
                        file_name=f"future_scenario_{region_id}_{selected_date:%Y%m%d}.csv",
                        mime="text/csv",
                        key="assessment_future_scenario_download",
                    )

                add_sources()


# =============================================================================
# AREA WATCH AND MAP
# =============================================================================

elif page == "Area watch & map":
    st.markdown(
        """
        <div class="hero">
            <h1>Area watch and geographic map</h1>
            <p>
                Explore the distribution and evolution of regional signals,
                select an area, and compare its context with neighbouring
                mapped regions.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if pred is None or pred.empty:
        st.error("Regional prediction data is unavailable.")

    else:
        st.warning(
            f"Latest packaged observation: **{latest_global:%d %b %Y}**. "
            "This is not a live outbreak feed."
        )

        c1, c2 = st.columns(2)

        countries = country_options(pred)

        country = c1.selectbox(
            "Country / surveillance area",
            countries,
            format_func=country_display,
            key="watch_country",
        )

        subset = country_rows(pred, country)
        dates = sorted(subset["week_date"].dropna().unique())

        chosen_date = c2.selectbox(
            "Observation week",
            dates,
            index=len(dates) - 1,
            format_func=lambda value: pd.Timestamp(value).strftime("%d %b %Y"),
            key="watch_date",
        )

        snapshot = subset[
            subset["week_date"] == pd.Timestamp(chosen_date)
        ].copy()

        counts = snapshot["risk_tier"].value_counts().reindex(
            ["LOW", "MODERATE", "HIGH", "CRITICAL"],
            fill_value=0,
        )

        a, b, c = st.columns(3)
        a.metric("Areas mapped", len(snapshot))
        b.metric(
            "Elevated / urgent signals",
            int(counts["HIGH"] + counts["CRITICAL"]),
        )
        c.metric(
            "Observation week",
            pd.Timestamp(chosen_date).strftime("%d %b %Y"),
        )

        draw_map(
            snapshot,
            (
                f"Regional signals · "
                f"{country_display(country)} · "
                f"{pd.Timestamp(chosen_date):%d %b %Y}"
            ),
        )

        with st.expander("Find and inspect a specific area", expanded=True):
            query = st.text_input(
                "Search administrative area",
                key="area_search",
            )

            view = snapshot.copy()

            if query.strip():
                view = view[
                    view["display_region"].str.contains(
                        query.strip(), case=False, na=False
                    )
                    | view["region_id"].astype(str).str.contains(
                        query.strip(), case=False, na=False
                    )
                ]

            view["risk_index"] = view.apply(score_index, axis=1)

            columns = [
                col
                for col in [
                    "display_region",
                    "risk_tier",
                    "risk_index",
                    "alert_flag_standard",
                    "alert_flag_momentum_gated",
                ]
                if col in view.columns
            ]

            st.dataframe(
                view[columns].rename(
                    columns={
                        "display_region": "Administrative area",
                        "risk_tier": "Signal category",
                        "risk_index": "Risk index (0–100)",
                        "alert_flag_standard": "Alert indicator",
                        "alert_flag_momentum_gated": "Momentum indicator",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

            st.download_button(
                "Download selected area snapshot",
                view[columns].to_csv(index=False).encode("utf-8"),
                file_name=(
                    f"area_watch_{country}_"
                    f"{pd.Timestamp(chosen_date):%Y%m%d}.csv"
                ),
                mime="text/csv",
            )


# =============================================================================
# PREVENTION AND GUIDANCE
# =============================================================================

elif page == "Prevention and guidance":
    st.markdown(
        """
        <div class="hero">
            <h1>Prevention and guidance</h1>
            <p>
                Practical information for the public, healthcare workers,
                veterinary teams, wildlife officers, administrators, and
                researchers.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    role = st.selectbox(
        "Select your role",
        ROLE_OPTIONS,
        key="guidance_role",
    )

    info = ROLE_GUIDANCE[role]

    st.subheader(role)
    st.write(info["purpose"])
    st.markdown("### Recommended workflow")

    for index, action in enumerate(info["actions"], 1):
        st.markdown(f"**{index}.** {action}")

    st.info("**Follow-up / recordkeeping:** " + info["followup"])

    if role == "Doctor / healthcare worker":
        st.warning(
            "Use current clinical and public-health protocols. This application "
            "does not diagnose, determine testing eligibility, or prescribe treatment."
        )
    elif role in {
        "Veterinary officer / field worker",
        "Poultry farm owner / manager",
        "Wildlife / conservation officer",
    }:
        st.warning(
            "Follow approved animal-health, wildlife, biosafety, and reporting "
            "protocols. Do not independently initiate high-impact control measures "
            "based on this application."
        )
    elif role == "General public":
        st.warning(
            "Do not touch or transport sick or dead birds. Keep distance and "
            "contact the relevant local authority."
        )

    st.divider()
    st.subheader("Understand avian influenza")

    st.write(
        "Avian influenza is caused by influenza A viruses that primarily "
        "circulate among birds. Some strains can infect other animals and, "
        "in certain circumstances, people. A regional analytical signal "
        "does not confirm that the virus is present in a specific location."
    )

    with st.expander("How can infection spread?"):
        st.write(
            "Spread among birds can involve infected secretions, droppings, "
            "contaminated environments, and movement of infected birds or "
            "contaminated equipment. Human infections are uncommon but can "
            "occur after exposure to infected animals or contaminated environments."
        )

    with st.expander("Potential effects"):
        st.write(
            "Effects can include illness and deaths in poultry or wild birds, "
            "disruption to animal production and livelihoods, ecological impacts, "
            "and in some circumstances human illness. Severity varies by virus, "
            "species, and exposure."
        )

    with st.expander("Prevention basics"):
        for item in [
            "Avoid touching sick or dead birds and keep children and pets away.",
            "Report unusual bird deaths through local veterinary, wildlife, or municipal channels.",
            "Poultry keepers should follow established biosecurity and hygiene procedures.",
            "If possible animal exposure is followed by symptoms, seek medical advice promptly and mention the exposure.",
            "Follow current official guidance rather than unverified claims.",
        ]:
            st.markdown(f"- {item}")

    st.subheader("Trusted information")
    add_sources()
    st.markdown(
        f"- [FAO: Avian influenza situation updates]({FAO})"
    )


# =============================================================================
# SCENARIO AND COMPARISON
# =============================================================================

elif page == "Scenario & comparison":
    st.markdown(
        """
        <div class="hero">
            <h1>Scenario and comparison</h1>
            <p>
                Compare observed regional signals and document hypothetical
                changes without confusing a scenario with a forecast or
                causal estimate.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if pred is None or pred.empty:
        st.error("Prediction data is unavailable.")

    else:
        st.info(
            "The current package does not provide a validated intervention-effect "
            "simulator or live forecast service. This page supports observed-period "
            "comparison and qualitative scenario review. It does not fabricate a "
            "numerical risk score for a hypothetical intervention."
        )

        countries = country_options(pred)

        c1, c2 = st.columns(2)

        country = c1.selectbox(
            "Country / surveillance area",
            countries,
            format_func=country_display,
            key="scenario_country",
        )

        subset = country_rows(pred, country)
        dates = sorted(subset["week_date"].dropna().unique())

        earlier_date = c2.selectbox(
            "Earlier observation week",
            dates,
            index=max(0, len(dates) - 5),
            format_func=lambda value: pd.Timestamp(value).strftime("%d %b %Y"),
            key="scenario_d1",
        )

        later_date = c2.selectbox(
            "Later observation week",
            dates,
            index=len(dates) - 1,
            format_func=lambda value: pd.Timestamp(value).strftime("%d %b %Y"),
            key="scenario_d2",
        )

        a, b = st.columns(2)

        region_table = (
            subset[["region_id", "display_region"]]
            .drop_duplicates()
            .sort_values("display_region")
        )

        region_labels = {
            f"{row.display_region} · {row.region_id}": str(row.region_id)
            for row in region_table.itertuples(index=False)
        }

        region_label = a.selectbox(
            "Area to compare",
            list(region_labels.keys()),
            key="scenario_region",
        )

        scenario = b.selectbox(
            "Hypothetical situation",
            [
                "No new incident information",
                "Unusual animal mortality is reported",
                "Possible human exposure is reported",
                "Surveillance data are delayed or incomplete",
                "A verified official outbreak notice becomes available",
            ],
        )

        region_id = region_labels[region_label]

        earlier_row = subset[
            (subset["region_id"].astype(str) == region_id)
            & (subset["week_date"] == pd.Timestamp(earlier_date))
        ]

        later_row = subset[
            (subset["region_id"].astype(str) == region_id)
            & (subset["week_date"] == pd.Timestamp(later_date))
        ]

        earlier_score = None
        later_score = None

        if not earlier_row.empty and not later_row.empty:
            earlier_score = score_index(earlier_row.iloc[-1])
            later_score = score_index(later_row.iloc[-1])

            change = (
                later_score - earlier_score
                if earlier_score is not None and later_score is not None
                else None
            )

            k1, k2, k3 = st.columns(3)

            k1.metric(
                "Earlier regional index",
                f"{earlier_score:.1f}/100"
                if earlier_score is not None else "Unavailable",
            )
            k2.metric(
                "Later regional index",
                f"{later_score:.1f}/100"
                if later_score is not None else "Unavailable",
            )
            k3.metric(
                "Change",
                f"{change:+.1f} points" if change is not None else "Unavailable",
            )

            st.caption(
                "These are two stored observations, not a causal comparison. "
                "Other conditions may also have changed."
            )

        scenario_actions = {
            "No new incident information": [
                "Continue routine monitoring and consult current official notices.",
                "Check the date and coverage of the regional observation.",
            ],
            "Unusual animal mortality is reported": [
                "Prioritize reporting and veterinary or wildlife verification.",
                "Keep people and pets away; do not handle carcasses.",
                "Do not treat the scenario as a confirmed outbreak until verified.",
            ],
            "Possible human exposure is reported": [
                "Stop further exposure and contact a healthcare professional or public-health service for advice.",
                "Follow official instructions if symptoms develop.",
            ],
            "Surveillance data are delayed or incomplete": [
                "Do not interpret missing reports as evidence that risk is absent.",
                "Identify which sources are stale or missing and request verification.",
            ],
            "A verified official outbreak notice becomes available": [
                "Prioritize the official notice and its geographic and temporal scope.",
                "Follow the competent authority's instructions and update the evidence record.",
            ],
        }

        st.subheader("Scenario review checklist")

        for item in scenario_actions[scenario]:
            st.markdown(f"- {item}")

        st.warning(
            "A hypothetical input changes the review checklist only. It does "
            "not run the trained model under altered conditions and cannot "
            "estimate intervention effectiveness."
        )

        st.download_button(
            "Download scenario review record",
            json.dumps(
                {
                    "country": country,
                    "region": region_label,
                    "earlier_period": str(pd.Timestamp(earlier_date).date()),
                    "later_period": str(pd.Timestamp(later_date).date()),
                    "scenario": scenario,
                    "earlier_index": earlier_score,
                    "later_index": later_score,
                    "interpretation": (
                        "Observed comparison plus qualitative review; "
                        "not causal or forecast output."
                    ),
                },
                indent=2,
            ).encode("utf-8"),
            file_name="scenario_review.json",
            mime="application/json",
        )


# =============================================================================
# REPORTS AND RESEARCH
# =============================================================================

elif page == "Reports & research":
    st.markdown(
        """
        <div class="hero">
            <h1>Reports and research</h1>
            <p>
                Download regional snapshots and review the provenance needed
                for reproducible analysis.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if pred is None or pred.empty:
        st.error("Prediction data is unavailable.")

    else:
        st.write(
            "Technical details are kept here for research use; the main "
            "user workflows focus on the outbreak situation and recommended actions."
        )

        a, b, c = st.columns(3)

        a.metric("Mapped regions", pred["display_region"].nunique())
        b.metric("Observation dates", pred["week_date"].nunique())
        c.metric(
            "Latest observation",
            latest_global.strftime("%d %b %Y"),
        )

        st.caption(
            "The regional prediction file contains historical model-derived "
            "signals and evaluation labels. It is not a live government "
            "outbreak database."
        )

        with st.expander("Review available files"):
            for path in [PREDICTIONS, GEO, GEO_REF, XAI, DECISION]:
                try:
                    display_path = path.relative_to(ROOT)
                except ValueError:
                    display_path = path

                status = "Available" if path.exists() else "Not found"
                st.write(f"{status} — `{display_path}`")

        countries = country_options(pred)

        country = st.selectbox(
            "Export country / surveillance area",
            countries,
            format_func=country_display,
            key="research_country",
        )

        subset = country_rows(pred, country)
        dates = sorted(subset["week_date"].dropna().unique())

        chosen_date = st.selectbox(
            "Export observation week",
            dates,
            index=len(dates) - 1,
            format_func=lambda value: pd.Timestamp(value).strftime("%d %b %Y"),
            key="research_date",
        )

        snapshot = subset[
            subset["week_date"] == pd.Timestamp(chosen_date)
        ].copy()

        snapshot["risk_index_0_100"] = snapshot.apply(score_index, axis=1)

        export_columns = [
            col
            for col in [
                "display_region",
                "region_id",
                "country",
                "week_date",
                "risk_tier",
                "risk_index_0_100",
                "prob_raw",
                "prob_norm_0_1",
                "alert_flag_standard",
                "alert_flag_momentum_gated",
                "y_true",
            ]
            if col in snapshot.columns
        ]

        st.dataframe(
            snapshot[export_columns].rename(
                columns={
                    "display_region": "Administrative area",
                    "risk_tier": "Signal category",
                    "risk_index_0_100": "Normalized index (0–100)",
                    "prob_raw": "Raw model output",
                    "prob_norm_0_1": "Normalized model index",
                    "y_true": "Historical evaluation label",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Download selected snapshot CSV",
            snapshot[export_columns].to_csv(index=False).encode("utf-8"),
            file_name=(
                f"regional_snapshot_{country}_"
                f"{pd.Timestamp(chosen_date):%Y%m%d}.csv"
            ),
            mime="text/csv",
        )

        st.subheader("Interpretation safeguards")

        for safeguard in [
            "A regional analytical signal is not a confirmed outbreak.",
            "A normalized 0–100 index is not a probability of infection.",
            "Feature attribution is not causal proof.",
            "Historical data do not establish current status or future forecast performance.",
            "Geographic adjacency does not prove transmission.",
            "High-impact interventions require authorized human review and current official guidance.",
        ]:
            st.markdown(f"- {safeguard}")

        add_sources()


# =============================================================================
# Footer
# =============================================================================

st.sidebar.divider()
st.sidebar.caption(
    "Evidence-aware · Geographic · Stakeholder-specific · Human-reviewed"
)
