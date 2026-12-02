"""
Generates a high-resolution, professional system architecture diagram
illustrating all modules and layers of the Epidemic Prediction System.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "reports/model_d/figures/system_modules_architecture.png"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# 1. Figure setup (High-DPI 16:9 widescreen layout)
fig, ax = plt.subplots(figsize=(18, 11), dpi=300)
fig.patch.set_facecolor('#080c14')
ax.set_facecolor('#080c14')
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis('off')

# Color Palette (Dark Enterprise Cyberpunk / One Health)
COLOR_BG_LAYER = '#0f172a'
COLOR_BORDER_LAYER = '#1e293b'
COLOR_CARD = '#131e36'
COLOR_CARD_BORDER = '#2a3b5c'
COLOR_ACCENT_CYAN = '#38bdf8'
COLOR_ACCENT_GREEN = '#10b981'
COLOR_ACCENT_AMBER = '#f59e0b'
COLOR_ACCENT_ROSE = '#f43f5e'
COLOR_TEXT_MAIN = '#f8fafc'
COLOR_TEXT_MUTED = '#94a3b8'

# Helper function to draw rounded cards
def draw_card(ax, x, y, w, h, title, subtitle, bullets, border_color=COLOR_CARD_BORDER, bg_color=COLOR_CARD, title_color=COLOR_ACCENT_CYAN):
    rect = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.5,rounding_size=1.2",
        linewidth=1.2,
        edgecolor=border_color,
        facecolor=bg_color,
        zorder=2
    )
    ax.add_patch(rect)
    ax.text(x + 1.0, y + h - 1.6, title, fontsize=10.5, fontweight='bold', color=title_color, zorder=3)
    if subtitle:
        ax.text(x + 1.0, y + h - 2.8, subtitle, fontsize=7.8, fontweight='semibold', color=COLOR_TEXT_MUTED, zorder=3)
    
    start_y = y + h - 4.2 if subtitle else y + h - 3.2
    for i, bullet in enumerate(bullets):
        ax.text(x + 1.2, start_y - (i * 1.35), f"•  {bullet}", fontsize=7.6, color=COLOR_TEXT_MAIN, zorder=3)

# Helper function to draw layer container
def draw_layer_box(ax, x, y, w, h, label, tag=""):
    rect = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.6,rounding_size=1.8",
        linewidth=1.5,
        edgecolor=COLOR_BORDER_LAYER,
        facecolor=COLOR_BG_LAYER,
        zorder=1
    )
    ax.add_patch(rect)
    ax.text(x + 1.5, y + h - 2.0, label.upper(), fontsize=11, fontweight='bold', color='#e2e8f0', letterprovider=True, zorder=2)
    if tag:
        ax.text(x + w - 1.5, y + h - 2.0, tag, fontsize=8.5, fontweight='bold', color=COLOR_ACCENT_CYAN, ha='right', zorder=2)

# =============================================================================
# HEADER
# =============================================================================
ax.text(50, 96.5, "EPIDEMIC PREDICTION SYSTEM • ONE HEALTH ARCHITECTURE", 
        fontsize=16, fontweight='bold', color='#ffffff', ha='center', va='center')
ax.text(50, 94.2, "Spatiotemporal Graph Neural Network, Live Ingestion Pipeline, GraphRAG & Multi-Stakeholder Decision Support", 
        fontsize=9.5, color=COLOR_ACCENT_CYAN, ha='center', va='center')

# =============================================================================
# LAYER 1: DATA INGESTION & EXTERNAL FEEDS (y: 77 to 91.5)
# =============================================================================
draw_layer_box(ax, 3, 76.5, 94, 15.5, "Layer 1: External Telemetry & Curated Knowledge Ingestion", "DATA INTAKE")

draw_card(ax, 5, 78, 28, 11.5, "Open-Meteo Weather API", "ERA5 Archive & High-Res Forecast", [
    "Dynamic API routing (Forecast vs Archive)",
    "7 ERA5 variables: Temp, Wind, Rain, etc.",
    "Bypasses clock skew via safe SSL contexts",
    "scripts/run_live_ingestion_pipeline.py"
], border_color=COLOR_ACCENT_CYAN)

draw_card(ax, 36, 78, 28, 11.5, "Official Statutory Safety Manuals", "Curated Knowledge Base (RAG)", [
    "WHO Avian Influenza Clinical Directives (2024)",
    "WOAH Terrestrial Safety Manual Chapter 10.4",
    "USDA APHIS Red Book Level-4 Protocols",
    "src/serving/disease_knowledge_base.py"
], border_color='#38bdf8')

draw_card(ax, 67, 78, 28, 11.5, "Geographic & Livestock Registries", "Harmonized Spatial Denominators", [
    "168 ADM1 administrative territories (USA, NL, IN, VN)",
    "Census densities: broilers, layers, ducks, swine",
    "Preprocessed coordinates & boundary borders",
    "data/processed/model_d/region_geography_mapping.csv"
], border_color='#38bdf8')

# =============================================================================
# LAYER 2: ONE HEALTH GRAPH & GRAPHRAG RETRIEVAL (y: 56.5 to 73.5)
# =============================================================================
draw_layer_box(ax, 3, 56.5, 94, 17, "Layer 2: One Health Knowledge Graph & GraphRAG Engine", "SEMANTIC LINKING")

draw_card(ax, 5, 58, 43, 13, "Multimodal One Health Knowledge Graph", "Time-Aware Cross-Domain Topology", [
    "Entities: Regions, Animal Populations, Wildlife Telemetry, Weather, Corridors",
    "Relationships: LOCATED_IN, OBSERVED_NEAR, CONNECTED_BY_MOVEMENT, OCCURRED_IN",
    "Strict temporal snapshot validity preventing future data leakage",
    "Provenance and freshness tracking with missingness flags",
    "src/serving/knowledge_graph_data.py"
], border_color=COLOR_ACCENT_GREEN)

draw_card(ax, 52, 58, 43, 13, "GraphRAG & Dual-Threshold Engine", "Answer-Time Evidence Synthesis", [
    "Traverses regional graph context, flyway stops & adjacent clusters",
    "Retrieves exact statutory clauses from indexed WHO/WOAH manuals",
    "Dual-Threshold Logic: 🟡 Early Warning (≥20%) vs 🔴 Containment (≥50%)",
    "Synthesizes time-windowed action plans (0-6h, 6-24h, 24-48h)",
    "src/serving/graph_rag_engine.py"
], border_color=COLOR_ACCENT_AMBER)

# =============================================================================
# LAYER 3: SPATIOTEMPORAL AI & ATTRIBUTION ENGINE (y: 35.5 to 53.5)
# =============================================================================
draw_layer_box(ax, 3, 35.5, 94, 18, "Layer 3: Model D Spatiotemporal Inference & XAI Head", "DEEP ENSEMBLE ENGINE")

draw_card(ax, 5, 37, 28, 14, "5-Seed Control A Ensemble", "Heterogeneous Graph Recurrence", [
    "Heterogeneous Graph Transformer (HGT)",
    "Temporal GRU recurrence across weekly snapshots",
    "Seeds [42, 123, 2024, 7, 99] for epistemic uncertainty",
    "Focal Loss (gamma=2.0) for extreme class imbalance",
    "src/modeling/model_d_architecture.py"
], border_color=COLOR_ACCENT_CYAN)

draw_card(ax, 36, 37, 28, 14, "XAI Factor Saliency Head", "Input x Gradient Attribution (x ⊙ ∇x y)", [
    "Actionable feature filtering (excludes invariant coords)",
    "Identifies Primary Drivers (lag1w, lag2w temporal momentum)",
    "Identifies Environmental Triggers (temperature, wind, rain)",
    "Strict scientific non-causal association semantics",
    "outputs/model_d/dynamic_inference_results.csv"
], border_color=COLOR_ACCENT_CYAN)

draw_card(ax, 67, 37, 28, 14, "Piecewise Postprocessor", "Regulatory Biosecurity Mapping", [
    "Piecewise linear scaling to universal [0..100] index",
    "Universal 50.0 decision threshold across all nations",
    "Spatial spillover detection across 1-hop neighbours",
    "Country statutory protocols (USDA, NVWA, DAHD, DAH)",
    "src/serving/model_d_postprocessor.py"
], border_color=COLOR_ACCENT_CYAN)

# =============================================================================
# LAYER 4: DECISION SUPPORT & STREAMLIT MEDIUM (y: 5 to 32.5)
# =============================================================================
draw_layer_box(ax, 3, 5, 94, 27.5, "Layer 4: Professional User Medium (Streamlit Executive Dashboard)", "DECISION INTELLIGENCE")

draw_card(ax, 5, 6.5, 21, 23.5, "Surveillance & Mapping", "Global 3D Visual Overview", [
    "Executive situation overview",
    "Global posture cards for 4 countries",
    "Interactive 3D Pydeck map",
    "All-countries & regional clustering",
    "Filter by risk tier (Low to Critical)",
    "views/home.py",
    "views/geographic_map.py"
], border_color='#60a5fa')

draw_card(ax, 28.5, 6.5, 21, 23.5, "Regional Risk & XAI", "Granular Territory Drill-Down", [
    "Interactive 0-100 Risk Gauge",
    "5-seed uncertainty band (±1.96σ)",
    "Live prospective forecast generation",
    "Dynamic factor attribution bars",
    "Section 5.2 Structured Report (.md)",
    "Clean dual-threshold alert banners",
    "views/regional_risk.py"
], border_color='#60a5fa')

draw_card(ax, 52, 6.5, 20.5, 23.5, "Stakeholder Decision", "Targeted Role Directives", [
    "9 Role Playbooks:",
    "• Doctors & Clinicians (PPE, Oseltamivir)",
    "• Field Veterinarians (Culling, Standstill)",
    "• Poultry Farmers (Ophokplicht, Nets)",
    "• Public Health & Epi Teams (Syndromic)",
    "• Wildlife Rangers (Carcass retrieval)",
    "Section 9.4 Decision Cards (.json)",
    "views/stakeholder_guidance.py"
], border_color=COLOR_ACCENT_GREEN)

draw_card(ax, 75, 6.5, 20, 23.5, "Simulations & Research", "What-If Sandbox & Verification", [
    "What-If Scenario Simulator:",
    "• Adjust Temp, Wind, Rain sliders",
    "• Indoor confinement toggle",
    "• First-order gradient response",
    "Ground-Truth Verification Ledger:",
    "• Continuous Brier Score & ECE",
    "• Empirical Precision & Recall",
    "views/scenarios.py & research.py"
], border_color=COLOR_ACCENT_AMBER)

# Draw Inter-layer flow arrows
arrow_props = dict(arrowstyle="->,head_width=0.4,head_length=0.6", color=COLOR_ACCENT_CYAN, lw=1.8, zorder=5)
ax.annotate("", xy=(50, 76.5), xytext=(50, 73.5), arrowprops=dict(arrowstyle="<-,head_width=0.4,head_length=0.6", color=COLOR_ACCENT_CYAN, lw=1.8))
ax.annotate("", xy=(50, 56.5), xytext=(50, 53.5), arrowprops=dict(arrowstyle="<-,head_width=0.4,head_length=0.6", color=COLOR_ACCENT_CYAN, lw=1.8))
ax.annotate("", xy=(50, 35.5), xytext=(50, 32.5), arrowprops=dict(arrowstyle="<-,head_width=0.4,head_length=0.6", color=COLOR_ACCENT_CYAN, lw=1.8))

plt.tight_layout()
plt.savefig(OUT_PATH, dpi=300, facecolor=fig.get_facecolor(), edgecolor='none', bbox_inches='tight')
plt.close()

print(f"Architecture diagram generated successfully at: {OUT_PATH}")
