"""
Modernizes the UI styling, layout, typography, and controls of the One Health
Epidemic Prediction Dashboard according to Streamlit best practices.
"""
from pathlib import Path
import re

APP_PATH = Path("app.py")

with open(APP_PATH, "r", encoding="utf-8") as f:
    text = f.read()

# 1. Update page config
text = text.replace(
    'page_icon=None,',
    'page_icon=":material/query_stats:",',
)

# 2. Modernize Application styling CSS
modern_css = """st.markdown(
    \"\"\"
    <style>
    /* Google Font Inter */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1520px;
    }

    /* Executive Hero Header */
    .hero {
        padding: 1.6rem 2.2rem;
        border-radius: 16px;
        background: linear-gradient(135deg, rgba(19, 27, 46, 0.95) 0%, rgba(11, 15, 25, 0.98) 100%);
        border: 1px solid rgba(56, 189, 248, 0.22);
        box-shadow: 0 10px 30px -5px rgba(0, 0, 0, 0.6), inset 0 1px 0 rgba(255, 255, 255, 0.06);
        color: #f8fafc;
        margin-bottom: 1.4rem;
        position: relative;
        overflow: hidden;
    }

    .hero::before {
        content: '';
        position: absolute;
        top: 0;
        right: 0;
        width: 320px;
        height: 100%;
        background: radial-gradient(circle at right top, rgba(56, 189, 248, 0.12), transparent 70%);
        pointer-events: none;
    }

    .hero h1 {
        font-size: 2.05rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        margin: 0 0 0.45rem 0;
        color: #ffffff;
    }

    .hero p {
        font-size: 1.02rem;
        line-height: 1.6;
        color: #94a3b8;
        margin: 0;
        max-width: 950px;
    }

    /* Sleek Section Cards */
    .section-card {
        border: 1px solid #1e293b;
        border-radius: 14px;
        padding: 1.3rem 1.45rem;
        background: #111827;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
        transition: transform 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
    }

    .section-card:hover {
        border-color: #38bdf8;
        box-shadow: 0 6px 24px rgba(56, 189, 248, 0.1);
    }

    .section-card h3 {
        margin-top: 0;
        font-size: 1.25rem;
        font-weight: 600;
        color: #f8fafc;
    }

    .section-card p {
        color: #94a3b8;
        line-height: 1.65;
    }

    /* Enterprise Metric Cards */
    [data-testid=\"stMetric\"] {
        background: #111827 !important;
        border: 1px solid #1e293b !important;
        border-radius: 14px !important;
        padding: 1.15rem 1.3rem !important;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.25) !important;
        transition: border-color 0.2s ease, transform 0.15s ease !important;
    }

    [data-testid=\"stMetric\"]:hover {
        border-color: #38bdf8 !important;
        transform: translateY(-1px) !important;
    }

    [data-testid=\"stMetricLabel\"] p {
        color: #94a3b8 !important;
        font-weight: 600 !important;
        font-size: 0.8rem !important;
        text-transform: uppercase !important;
        letter-spacing: 0.06em !important;
    }

    [data-testid=\"stMetricValue\"] div {
        color: #f8fafc !important;
        font-weight: 700 !important;
        font-size: 1.75rem !important;
        letter-spacing: -0.02em !important;
    }

    [data-testid=\"stMetricDelta\"] {
        font-weight: 600 !important;
        font-size: 0.85rem !important;
    }

    /* Status Badges */
    .badge {
        display: inline-flex;
        align-items: center;
        padding: 0.32rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }

    .badge-critical {
        background: rgba(244, 63, 94, 0.15);
        color: #fb7185;
        border: 1px solid rgba(244, 63, 94, 0.6);
        box-shadow: 0 0 10px rgba(244, 63, 94, 0.2);
    }

    .badge-high {
        background: rgba(249, 115, 22, 0.15);
        color: #fb923c;
        border: 1px solid rgba(249, 115, 22, 0.6);
        box-shadow: 0 0 10px rgba(249, 115, 22, 0.15);
    }

    .badge-moderate {
        background: rgba(234, 179, 8, 0.15);
        color: #facc15;
        border: 1px solid rgba(234, 179, 8, 0.6);
    }

    .badge-low {
        background: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.6);
    }

    /* Sidebar Navigation Enhancement */
    .nav-section-title {
        color: #64748b;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        margin: 1.1rem 0 0.45rem 0.25rem;
    }

    section[data-testid=\"stSidebar\"] {
        background-color: #080c14 !important;
        border-right: 1px solid #1e293b !important;
    }

    section[data-testid=\"stSidebar\"] div.stButton > button {
        text-align: left;
        justify-content: flex-start;
        border-radius: 10px;
        min-height: 2.75rem;
        font-weight: 500;
        font-size: 0.92rem;
        border: 1px solid transparent;
        transition: all 0.15s ease-in-out;
        background: transparent;
        color: #cbd5e1;
    }

    section[data-testid=\"stSidebar\"] div.stButton > button:hover {
        background: rgba(255, 255, 255, 0.05);
        color: #ffffff;
        border-color: #334155;
    }

    section[data-testid=\"stSidebar\"] div.stButton > button[kind=\"primary\"] {
        background: rgba(56, 189, 248, 0.12) !important;
        color: #38bdf8 !important;
        border: 1px solid rgba(56, 189, 248, 0.4) !important;
        box-shadow: 0 0 15px rgba(56, 189, 248, 0.18) !important;
        font-weight: 600 !important;
    }

    /* Polished Tab Styling */
    .stTabs [data-baseweb=\"tab-list\"] {
        gap: 6px;
        border-bottom: 1px solid #1e293b;
    }

    .stTabs [data-baseweb=\"tab\"] {
        border-radius: 8px 8px 0 0;
        padding: 8px 18px;
        font-weight: 500;
        color: #94a3b8;
        border: none !important;
    }

    .stTabs [data-baseweb=\"tab\"]:hover {
        color: #f8fafc;
        background: rgba(255, 255, 255, 0.03);
    }

    .stTabs [aria-selected=\"true\"] {
        color: #38bdf8 !important;
        font-weight: 600 !important;
        border-bottom: 2px solid #38bdf8 !important;
    }
    </style>
    \"\"\",
    unsafe_allow_html=True,
)"""

text = re.sub(r'st\.markdown\(\s*"""\s*<style>.*?<\/style>\s*"""\s*,\s*unsafe_allow_html=True,\s*\)', modern_css, text, flags=re.DOTALL)

# 3. Enhance Sidebar header and navigation buttons
nav_code = """PAGE_ICONS = {
    "Home": ":material/dashboard:",
    "Geographic outbreak map": ":material/map:",
    "Regional risk & assessment": ":material/analytics:",
    "Stakeholder decision support": ":material/assignment_ind:",
    "What-if scenario analysis": ":material/tune:",
    "Disease guidance library": ":material/menu_book:",
    "Reports & research": ":material/description:",
}

st.sidebar.markdown(
    \"\"\"
    <div style="display:flex; align-items:center; gap:12px; margin-bottom: 1rem; padding: 4px 2px;">
        <div style="background: linear-gradient(135deg, #0284c7, #38bdf8); width: 42px; height: 42px; border-radius: 12px; display:flex; align-items:center; justify-content:center; box-shadow: 0 4px 14px rgba(56, 189, 248, 0.35);">
            <span style="font-size: 22px;">🛡️</span>
        </div>
        <div>
            <div style="font-size: 1.15rem; font-weight: 700; color: #f8fafc; line-height: 1.2;">Model D Platform</div>
            <div style="font-size: 0.74rem; color: #38bdf8; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase;">One Health Surveillance</div>
        </div>
    </div>
    \"\"\",
    unsafe_allow_html=True
)

for section_title, section_pages in NAV_GROUPS.items():
    st.sidebar.markdown(
        f"<div class='nav-section-title'>{section_title}</div>",
        unsafe_allow_html=True,
    )

    for nav_label in section_pages:
        active = st.session_state["active_page"] == nav_label

        if st.sidebar.button(
            nav_label,
            icon=PAGE_ICONS.get(nav_label),
            key="nav_" + re.sub(
                r"[^a-z0-9]+", "_", nav_label.lower()
            ).strip("_"),
            type="primary" if active else "secondary",
            width="stretch",
        ):
            st.session_state["active_page"] = nav_label
            st.rerun()"""

old_nav_pattern = r'st\.sidebar\.title\("Epidemic Prediction System"\).*?for section_title, section_pages in NAV_GROUPS\.items\(\):.*?st\.session_state\["active_page"\] = nav_label\s+st\.rerun\(\)'

text = re.sub(old_nav_pattern, nav_code, text, flags=re.DOTALL)

# 4. Replace use_container_width=True with width="stretch" or remove where appropriate
text = re.sub(r'use_container_width\s*=\s*True', 'width="stretch"', text)

# 5. Replace surv_mode radio with segmented_control in Regional risk & assessment
old_surv_radio = r'surv_mode = st\.radio\(\s*"Surveillance Mode",\s*\[\s*"⚡ Live Real-Time Forecast \(Fetch Open-Meteo API & Score Location\)",\s*"📚 Historical Archive Analysis \(Trained Observations through Aug 2026\)"\s*\],\s*horizontal=True,\s*key="surv_mode"\s*\)'

new_surv_ctrl = '''surv_mode = st.segmented_control(
            "Surveillance mode",
            [
                "⚡ Live prospective forecast",
                "📚 Historical archive analysis"
            ],
            default="⚡ Live prospective forecast",
            key="surv_mode"
        )'''

text = re.sub(old_surv_radio, new_surv_ctrl, text)
text = text.replace('if surv_mode.startswith("⚡ Live")', 'if surv_mode and surv_mode.startswith("⚡ Live")')

with open(APP_PATH, "w", encoding="utf-8") as f:
    f.write(text)

print("Modernization applied to app.py successfully!")
