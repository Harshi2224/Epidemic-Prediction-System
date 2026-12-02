from pathlib import Path
import io
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, roc_curve

st.set_page_config(page_title="Model D Surveillance", page_icon="🛰️", layout="wide")
ROOT = Path(__file__).resolve().parent
DEFAULT_CSV = ROOT / "data" / "processed" / "model_d" / "model_d_test_predictions_calibrated_master.csv"

st.markdown("""<style>.block-container{padding-top:1.2rem}.small-note{color:#627d98}</style>""", unsafe_allow_html=True)
st.title("Model D — Avian Influenza Surveillance")
st.caption("HGT-GRU spatiotemporal prediction outputs · Research decision-support dashboard")

with st.sidebar:
    st.header("Data source")
    path_text = st.text_input("Prediction CSV path", str(DEFAULT_CSV))
    uploaded = st.file_uploader("Or upload prediction CSV", type=["csv"])
    st.divider()
    st.caption("Current version uses saved predictions; it does not silently retrain or run inference.")

@st.cache_data
def load_data(path, uploaded_bytes=None):
    if uploaded_bytes is not None:
        return pd.read_csv(io.BytesIO(uploaded_bytes))
    return pd.read_csv(path)

try:
    if uploaded:
        raw = load_data(path_text, uploaded.getvalue())
        source = f"Uploaded: {uploaded.name}"
    else:
        if not Path(path_text).exists():
            st.error(f"CSV not found: {path_text}")
            st.info("Put the calibrated master CSV at the default path, enter its path, or upload it.")
            st.stop()
        raw = load_data(path_text)
        source = path_text
except Exception as exc:
    st.error(f"Could not load CSV: {exc}")
    st.stop()

required = {"week_date", "region_id", "country", "y_true", "prob_raw"}
missing = required - set(raw.columns)
if missing:
    st.error(f"Missing required columns: {', '.join(sorted(missing))}")
    st.write("Found columns:", list(raw.columns))
    st.stop()

df = raw.copy()
df["week_date"] = pd.to_datetime(df["week_date"], errors="coerce")
for c in ["y_true", "prob_raw"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df["region_id"] = df["region_id"].astype(str)
df["country"] = df["country"].astype(str)
df["region_name"] = df["region_name"].astype(str) if "region_name" in df else df["region_id"]
df = df.dropna(subset=["week_date", "y_true", "prob_raw", "region_id", "country"]).copy()
df["y_true"] = df["y_true"].astype(int)
thresholds = {"IN": .34, "VN": .35, "USA": .46, "NL": .45}
if "country_threshold" not in df:
    df["country_threshold"] = df["country"].map(thresholds).fillna(.45)
else:
    df["country_threshold"] = pd.to_numeric(df["country_threshold"], errors="coerce").fillna(.45)
if "alert_flag_standard" not in df:
    df["alert_flag_standard"] = (df["prob_raw"] >= df["country_threshold"]).astype(int)
if "alert_flag_momentum_gated" not in df:
    df["alert_flag_momentum_gated"] = 0
for c in ["alert_flag_standard", "alert_flag_momentum_gated"]:
    df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
if "risk_tier" not in df:
    df["risk_tier"] = np.select([df["prob_raw"] < .30, df["prob_raw"] < .50, df["prob_raw"] < .75],
                                ["LOW", "MODERATE", "HIGH"], default="CRITICAL")

with st.sidebar:
    st.subheader("Filters")
    countries = sorted(df["country"].unique().tolist())
    selected_countries = st.multiselect("Countries", countries, default=countries)
    dmin, dmax = df["week_date"].min().date(), df["week_date"].max().date()
    date_range = st.date_input("Date range", value=(dmin, dmax), min_value=dmin, max_value=dmax)
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    else:
        start = end = pd.Timestamp(date_range)
    tiers = ["LOW", "MODERATE", "HIGH", "CRITICAL"]
    selected_tiers = st.multiselect("Risk tiers", tiers, default=tiers)
    alert_mode = st.selectbox("Alert definition", ["Standard", "Momentum-gated"])
alert_col = "alert_flag_standard" if alert_mode == "Standard" else "alert_flag_momentum_gated"
f = df[df["country"].isin(selected_countries) & df["week_date"].between(start, end) & df["risk_tier"].isin(selected_tiers)].copy()
if f.empty:
    st.warning("No records match these filters.")
    st.stop()

overview, region_tab, eval_tab, data_tab = st.tabs(["Overview", "Regional explorer", "Evaluation", "Data & exports"])
with overview:
    latest_date = f["week_date"].max()
    latest = f[f["week_date"] == latest_date]
    a,b,c,d = st.columns(4)
    a.metric("Regions", f"{f['region_id'].nunique():,}")
    b.metric("Latest snapshot", latest_date.strftime("%d %b %Y"))
    c.metric("Standard alerts at latest date", f"{int(latest['alert_flag_standard'].sum()):,}")
    d.metric("Positive labels in filtered data", f"{int(f['y_true'].sum()):,}")
    left, right = st.columns(2)
    with left:
        st.subheader("Latest risk-tier distribution")
        counts = latest["risk_tier"].value_counts().reindex(tiers, fill_value=0).rename_axis("Risk tier").reset_index(name="Regions")
        fig = px.bar(counts, x="Risk tier", y="Regions", color="Risk tier",
                     color_discrete_map={"LOW":"#0f766e","MODERATE":"#d97706","HIGH":"#ea580c","CRITICAL":"#b91c1c"})
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Weekly activity")
        weekly = f.groupby("week_date", as_index=False).agg(
            Positive_labels=("y_true","sum"),
            Standard_alerts=("alert_flag_standard","sum"),
            Momentum_alerts=("alert_flag_momentum_gated","sum"))
        fig = px.line(weekly, x="week_date", y=["Positive_labels","Standard_alerts","Momentum_alerts"])
        fig.update_layout(xaxis_title="Week", yaxis_title="Region-weeks", legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("Latest high-risk records")
    cols = [c for c in ["week_date","country","region_name","region_id","prob_raw","country_threshold","risk_tier",alert_col] if c in latest.columns]
    st.dataframe(latest[latest["risk_tier"].isin(["HIGH","CRITICAL"])].sort_values("prob_raw", ascending=False)[cols].head(100),
                 use_container_width=True, hide_index=True)
    st.caption(f"Source: {source}. Outputs support research surveillance; they are not diagnoses or official intervention orders.")

with region_tab:
    st.subheader("Regional explorer")
    choices = f[["region_id","region_name","country"]].drop_duplicates().copy()
    choices["display"] = choices["country"] + " · " + choices["region_name"] + " [" + choices["region_id"] + "]"
    chosen = st.selectbox("Region", sorted(choices["display"].tolist()))
    row = choices[choices["display"] == chosen].iloc[0]
    r = f[f["region_id"] == row["region_id"]].sort_values("week_date")
    x,y,z = st.columns(3)
    x.metric("Region", row["region_name"])
    y.metric("Positive weeks", int(r["y_true"].sum()))
    z.metric(f"{alert_mode} alerts", int(r[alert_col].sum()))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=r["week_date"], y=r["prob_raw"], mode="lines", name="Raw probability"))
    fig.add_trace(go.Scatter(x=r["week_date"], y=r["country_threshold"], mode="lines", name="Country threshold", line=dict(dash="dash")))
    positives = r[r["y_true"] == 1]
    fig.add_trace(go.Scatter(x=positives["week_date"], y=positives["prob_raw"], mode="markers", name="Observed positive label",
                             marker=dict(size=9, symbol="x")))
    fig.update_layout(xaxis_title="Week", yaxis_title="Probability / threshold", yaxis=dict(range=[0,1]))
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(r, use_container_width=True, hide_index=True)

with eval_tab:
    st.subheader("Strict pointwise evaluation")
    st.caption("Calculated on the currently filtered rows. This is not the ±1/±2-week event-tolerance protocol.")
    y = f["y_true"].to_numpy(dtype=int)
    pred = f[alert_col].to_numpy(dtype=int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    precision = precision_score(y, pred, zero_division=0)
    recall = recall_score(y, pred, zero_division=0)
    f1 = f1_score(y, pred, zero_division=0)
    has_both = len(np.unique(y)) == 2
    auc = roc_auc_score(y, f["prob_raw"]) if has_both else np.nan
    ap = average_precision_score(y, f["prob_raw"]) if has_both else np.nan
    cols = st.columns(5)
    for col, label, val in zip(cols, ["Precision","Recall","F1","ROC-AUC","PR-AUC"],
                               [f"{precision:.3f}",f"{recall:.3f}",f"{f1:.4f}",f"{auc:.4f}" if has_both else "N/A",f"{ap:.4f}" if has_both else "N/A"]):
        col.metric(label, val)
    left, right = st.columns(2)
    with left:
        st.subheader("Confusion matrix")
        cm = pd.DataFrame([[tn,fp],[fn,tp]], index=["Actual negative","Actual positive"], columns=["Predicted negative","Predicted positive"])
        fig = px.imshow(cm, text_auto=True, aspect="auto", color_continuous_scale="Blues")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("ROC curve")
        if has_both:
            fpr, tpr, _ = roc_curve(y, f["prob_raw"])
            fig = go.Figure(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"AUC={auc:.3f}"))
            fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", name="Chance", line=dict(dash="dash")))
            fig.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate", xaxis=dict(range=[0,1]), yaxis=dict(range=[0,1]))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("ROC curve requires both classes in the filtered data.")
    st.warning("Tolerance-based metrics must be reported separately and labelled with their matching window and directionality.")

with data_tab:
    st.subheader("Data quality and exports")
    a,b,c,d = st.columns(4)
    a.metric("Rows loaded", f"{len(df):,}")
    b.metric("Filtered rows", f"{len(f):,}")
    c.metric("Regions", f"{df['region_id'].nunique():,}")
    d.metric("Duplicate region-weeks", f"{int(df.duplicated(['region_id','week_date']).sum()):,}")
    st.code(source)
    st.dataframe(f.sort_values(["week_date","country","region_id"], ascending=[False,True,True]), use_container_width=True, hide_index=True)
    st.download_button("Download filtered predictions CSV", f.to_csv(index=False).encode("utf-8"),
                       "model_d_filtered_predictions.csv", "text/csv")
    summary = f.groupby(["country","risk_tier"], as_index=False).agg(
        rows=("region_id","size"), positives=("y_true","sum"),
        standard_alerts=("alert_flag_standard","sum"), momentum_alerts=("alert_flag_momentum_gated","sum"),
        mean_probability=("prob_raw","mean"))
    st.download_button("Download country/risk summary CSV", summary.to_csv(index=False).encode("utf-8"),
                       "model_d_country_risk_summary.csv", "text/csv")
    st.write({
        "Date range": f"{df['week_date'].min().date()} to {df['week_date'].max().date()}",
        "Probability values outside [0,1]": int((~df["prob_raw"].between(0,1)).sum()),
        "Countries": sorted(df["country"].unique().tolist()),
        "Fresh inference": "Not run in this starter dashboard"
    })
