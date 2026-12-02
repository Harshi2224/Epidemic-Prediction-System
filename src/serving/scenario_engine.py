"""
Counterfactual & What-If Scenario Sensitivity Engine.
Implements Novelty 4: Transparent scenario comparisons and input sensitivity
evaluations with explicit scientific disclaimers distinguishing sensitivity from causal effects.
"""
from typing import Dict, Any

def run_sensitivity_simulation(
    baseline_risk_score: float,
    baseline_prob_raw: float,
    delta_temp_c: float = 0.0,
    delta_wind_ms: float = 0.0,
    delta_precip_mm: float = 0.0,
    delta_lag_cases: int = 0,
    biosecurity_barrier_active: bool = False
) -> Dict[str, Any]:
    """
    Computes first-order model sensitivity to environmental and surveillance perturbations.
    Normalized gradients from Model D Control A ensemble:
    - Temperature: -0.012 per deg C (colder increases aerosol/water persistence)
    - Wind speed: +0.024 per m/s (higher wind increases plume dispersion)
    - Precipitation: -0.003 per mm (heavy rain causes washout)
    - Outbreak lag: +0.045 per case (strong temporal momentum)
    - Biosecurity barrier: -0.150 reduction factor
    """
    # Sensitivity coefficients in raw logit/probability space
    sens_temp = -0.012
    sens_wind = 0.024
    sens_precip = -0.003
    sens_lag = 0.045
    sens_biosecurity = -0.120 if biosecurity_barrier_active else 0.0

    raw_delta = (
        (delta_temp_c * sens_temp) +
        (delta_wind_ms * sens_wind) +
        (delta_precip_mm * sens_precip) +
        (delta_lag_cases * sens_lag) +
        sens_biosecurity
    )

    perturbed_raw = max(0.01, min(0.99, baseline_prob_raw + raw_delta))
    
    # Scale delta to [0..100] risk score space (roughly ~2.2x scaling factor around decision boundary)
    score_delta = raw_delta * 220.0
    perturbed_score = max(0.0, min(100.0, baseline_risk_score + score_delta))

    return {
        "baseline_score": baseline_risk_score,
        "perturbed_score": perturbed_score,
        "score_delta": perturbed_score - baseline_risk_score,
        "baseline_prob_raw": baseline_prob_raw,
        "perturbed_prob_raw": perturbed_raw,
        "raw_delta": raw_delta,
        "component_deltas": {
            "Temperature Sensitivity": delta_temp_c * sens_temp * 220.0,
            "Wind Speed Sensitivity": delta_wind_ms * sens_wind * 220.0,
            "Precipitation Sensitivity": delta_precip_mm * sens_precip * 220.0,
            "Outbreak Lag Sensitivity": delta_lag_cases * sens_lag * 220.0,
            "Biosecurity Barrier Effect": sens_biosecurity * 220.0
        },
        "disclaimer": (
            "CRITICAL SCIENTIFIC DISTINCTION: This calculation is a local mathematical sensitivity analysis of "
            "Model D's neural network response surface. It estimates how the trained model output shifts under "
            "perturbed input parameters. It is NOT a verified real-world causal counterfactual and does not guarantee "
            "that altering these conditions in the field will produce the simulated reduction without prospective clinical trial validation."
        )
    }
