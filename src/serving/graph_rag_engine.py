"""
Dual-Threshold Alerts & GraphRAG Retrieval Engine.
Implements:
1. Dual-Threshold Alerting:
   - Early Warning Alert triggered at >= 20% risk level
   - High-Stakes Containment Alert triggered at >= 50% risk level
2. GraphRAG:
   Combines One Health knowledge graph entities and spatial neighbors with
   answer-time retrieval over official WHO and WOAH safety manuals to synthesize
   instant, evidence-grounded action plans.
"""
from typing import Dict, List, Any
import pandas as pd
from src.serving.knowledge_graph_data import filter_subgraph_by_country
from src.serving.disease_knowledge_base import search_knowledge_base

def evaluate_dual_threshold_alert(risk_score: float) -> Dict[str, Any]:
    """
    Evaluates the dual threshold status:
    - >= 50.0%: High-Stakes Containment Alert
    - >= 20.0%: Early Warning Alert
    - < 20.0%: Routine Surveillance Baseline
    """
    score = float(risk_score)
    if score >= 50.0:
        return {
            "tier_code": "CONTAINMENT",
            "tier_name": "High-Stakes Containment Alert",
            "threshold": "50.0%",
            "badge_class": "badge-critical",
            "status_icon": "🔴",
            "summary": "CRITICAL THRESHOLD BREACHED (≥ 50%): Immediate statutory containment, movement freeze, and emergency quarantine mandated under WOAH and national regulations."
        }
    elif score >= 20.0:
        return {
            "tier_code": "EARLY_WARNING",
            "tier_name": "Early Warning Alert",
            "threshold": "20.0%",
            "badge_class": "badge-high",
            "status_icon": "🟡",
            "summary": "EARLY WARNING THRESHOLD REACHED (≥ 20%): Heightened surveillance zone activated. Intensify flock health inspections, wild bird telemetry tracking, and farm-gate biosecurity."
        }
    else:
        return {
            "tier_code": "ROUTINE",
            "tier_name": "Routine Surveillance",
            "threshold": "< 20.0%",
            "badge_class": "badge-low",
            "status_icon": "🟢",
            "summary": "SUB-THRESHOLD SURVEILLANCE (< 20%): Standard passive reporting. Continue routine flock health monitoring and public prevention guidelines."
        }

def retrieve_graphrag_action_plan(
    risk_score: float,
    country: str,
    region_name: str,
    primary_driver: str,
    env_trigger: str
) -> Dict[str, Any]:
    """
    Executes GraphRAG:
    1. Traverses the One Health knowledge graph for regional neighbors, flyways, and risk corridors.
    2. Retrieves matching statutory clauses from official WHO and WOAH safety manuals.
    3. Synthesizes an instant, role-tailored action plan.
    """
    alert_info = evaluate_dual_threshold_alert(risk_score)
    is_containment = alert_info["tier_code"] == "CONTAINMENT"
    is_early_warning = alert_info["tier_code"] == "EARLY_WARNING"

    # Graph Context
    subgraph = filter_subgraph_by_country(country)
    graph_entities = [n["label"] for n in subgraph["nodes"] if n["type"] in ("AnimalPopulation", "WildlifeObservation", "MovementEvent")]

    # RAG Retrieval against WHO and WOAH manuals
    who_docs = search_knowledge_base("clinical antiviral oseltamivir human health", scope="Global")
    woah_docs = search_knowledge_base("containment quarantine zones culling", scope="Global")

    who_guidance = who_docs[0] if who_docs else None
    woah_guidance = woah_docs[0] if woah_docs else None

    # Instant Action Plans based on Alert Level
    if is_containment:
        actions = [
            {
                "priority": "IMMEDIATE (0-6 Hours)",
                "action": "Enforce 10 km Statutory Movement Standstill & 1 km Culling Buffer",
                "authority": "WOAH Terrestrial Manual Chapter 10.4",
                "details": "Immediately halt all transport of live birds, day-old chicks, and poultry litter within a 10 km restriction zone around suspect premises. Enact humane stamping-out within 1 km infected zone.",
                "source_url": woah_guidance["url"] if woah_guidance else "https://www.woah.org"
            },
            {
                "priority": "HIGH (6-24 Hours)",
                "action": "Clinical Infection Control & Occupational Antiviral Prophylaxis",
                "authority": "WHO Avian Influenza Public Health Guidance (2024)",
                "details": "Provide fit-tested N95 respirators, eye goggles, and full Tyvek suits to all cullers and veterinary staff. Administer prophylactic oral Oseltamivir (75 mg once daily for 10 days) for unprotected exposures.",
                "source_url": who_guidance["url"] if who_guidance else "https://www.who.int"
            },
            {
                "priority": "URGENT (24-48 Hours)",
                "action": "Mandatory Indoor Confinement (Ophokplicht) & Biosecurity Gate Wash",
                "authority": "National Animal Health Directive",
                "details": f"Targeting primary driver '{primary_driver}' and atmospheric trigger '{env_trigger}': Seal commercial poultry barns against wild bird access and implement dual-barrier disinfectant footbaths.",
                "source_url": "https://www.woah.org"
            }
        ]
    elif is_early_warning:
        actions = [
            {
                "priority": "ALERT REVIEW (24 Hours)",
                "action": "Intensify Active Clinical Surveillance at Commercial & Backyard Holdings",
                "authority": "WOAH Surveillance Standards & National Action Plan",
                "details": f"Early warning triggered at 20% risk floor. Veterinary inspectors must conduct random pooled PCR sampling and verify daily mortality logs across {region_name}.",
                "source_url": woah_guidance["url"] if woah_guidance else "https://www.woah.org"
            },
            {
                "priority": "PRECAUTIONARY (48 Hours)",
                "action": "Wild Waterfowl Telemetry & Wetland Buffer Monitoring",
                "authority": "One Health Wildlife Surveillance Framework",
                "details": f"Correlate local observations with flyway stopovers. Review dead-bird sightings along waterbodies linked to environmental trigger '{env_trigger}'.",
                "source_url": "https://www.woah.org"
            },
            {
                "priority": "COMMUNITY (48 Hours)",
                "action": "Syndromic Human Health Vigilance & Public Advisory",
                "authority": "WHO Global Influenza Programme",
                "details": "Alert local emergency departments to query travel and avian exposure history in patients presenting with influenza-like illness (ILI) or severe conjunctivitis.",
                "source_url": who_guidance["url"] if who_guidance else "https://www.who.int"
            }
        ]
    else:
        actions = [
            {
                "priority": "ROUTINE",
                "action": "Maintain Baseline Passive Surveillance",
                "authority": "WOAH / FAO EMPRES-i Standards",
                "details": f"Risk level ({risk_score:.1f}%) is below the 20% Early Warning threshold. Continue standard monthly livestock health reporting and routine mandi inspections.",
                "source_url": "https://www.woah.org"
            }
        ]

    return {
        "alert": alert_info,
        "region": region_name,
        "country": country,
        "score": risk_score,
        "graph_context": graph_entities,
        "who_guidance": who_guidance,
        "woah_guidance": woah_guidance,
        "actions": actions
    }
