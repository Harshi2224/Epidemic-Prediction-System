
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
    "SURVEILLANCE OVERVIEW": [
        "Home",
        "Geographic outbreak map",
    ],
    "REGIONAL ANALYSIS": [
        "Regional risk & assessment",
    ],
    "DECISION INTELLIGENCE": [
        "Stakeholder decision support",
    ],
    "RESEARCH & BENCHMARKING": [
        "Scenario & comparison",
        "Reports & research",
    ],
}

PAGE_ALIASES = {
    "Home": "Home",
    "Geographic outbreak map": "Geographic outbreak map",
    "Regional risk & assessment": "Regional risk & assessment",
    "Stakeholder decision support": "Stakeholder decision support",
    "Scenario & comparison": "Scenario & comparison",
    "Reports & research": "Reports & research",
    "Prediction explorer": "Regional risk & assessment",
    "Situation assessment": "Regional risk & assessment",
    "Area watch and map": "Geographic outbreak map",
    "Area watch & map": "Geographic outbreak map",
    "Prevention and guidance": "Stakeholder decision support",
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

        surv_mode = st.radio(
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
                    st.warning("No historical prediction row found for this area and week.")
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
