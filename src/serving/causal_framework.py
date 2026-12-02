"""
Causal AI Framework & Directed Acyclic Graph (DAG) Engine.
Implements Novelty 6: Causal diagramming, distinguishing predictive association
from causal interventional effect, confounder adjustment, and sensitivity analysis.
"""
from typing import Dict, List, Any
import math

ONE_HEALTH_CAUSAL_DAG_MERMAID = """
graph TD
    classDef confounder fill:#f59e0b,stroke:#b45309,stroke-width:2px,color:#000;
    classDef mediator fill:#3b82f6,stroke:#1d4ed8,stroke-width:2px,color:#fff;
    classDef exposure fill:#ec4899,stroke:#be185d,stroke-width:2px,color:#fff;
    classDef outcome fill:#ef4444,stroke:#b91c1c,stroke-width:2px,color:#fff;
    classDef intervention fill:#10b981,stroke:#047857,stroke-width:2px,color:#fff;

    Z1["Seasonality & Latitude (Z1)"]:::confounder
    Z2["Regional Poultry Density (Z2)"]:::confounder

    X_Env["Meteorological Trigger (Temperature, Wind)"]:::exposure
    M1["Wild Migratory Bird Concentration"]:::mediator
    M2["Environmental Viral Shedding & Deposition"]:::mediator
    
    INTV["Biosecurity Intervention (Indoor Housing, Netting)"]:::intervention
    E_Farm["Farm-Level Viral Incursion"]:::mediator
    Y["Outbreak Event in Commercial/Backyard Flock (Y)"]:::outcome

    Z1 --> X_Env
    Z1 --> M1
    Z2 --> E_Farm
    Z2 --> Y

    X_Env --> M1
    X_Env --> M2
    M1 --> M2
    M2 --> E_Farm
    INTV -.->|Blocks / Mitigates| E_Farm
    E_Farm --> Y
"""

CONFOUNDERS_ANALYSIS = [
    {
        "variable": "Seasonality & Latitude (Z1)",
        "role": "Confounder",
        "impact": "Dictates both environmental weather patterns (temperatures, wind) and the timing of avian migration. A naive model might attribute high risk to cold temperatures when the true causal driver is migratory waterfowl arrival.",
        "adjustment_method": "Temporal stratification and sinusoidal cyclical calendar encoding."
    },
    {
        "variable": "Regional Poultry Density (Z2)",
        "role": "Confounder",
        "impact": "High poultry inventory increases both secondary viral transmission and the likelihood of rapid clinical detection/reporting, creating surveillance ascertainment bias.",
        "adjustment_method": "Inverse probability weighting and baseline livestock denominator standardization."
    },
    {
        "variable": "Indoor Housing Mandate / Biosecurity (INTV)",
        "role": "Interventional Barrier",
        "impact": "Blocks the causal path between environmental deposition and farm-level incursion ($M_2 \\to E_{\\text{farm}}$).",
        "adjustment_method": "Target trial emulation with explicit intervention indicator and 14-day implementation lag."
    }
]

def calculate_e_value(risk_ratio: float) -> float:
    """
    Calculates the E-value for a risk ratio.
    The E-value represents the minimum strength of association that an unmeasured
    confounder would need to have with both the exposure and outcome to fully explain
    away the observed association.
    """
    if risk_ratio <= 1.0:
        return 1.0
    return risk_ratio + math.sqrt(risk_ratio * (risk_ratio - 1.0))
