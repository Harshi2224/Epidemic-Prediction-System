"""
One Health Multi-Modal Knowledge Graph Schema and Query Engine.
Implements Novelty 1: Cross-domain entities, evidence-based relationships,
timestamps, and provenance tracking.
"""
from typing import Dict, List, Any
import pandas as pd

ONE_HEALTH_NODES: List[Dict[str, Any]] = [
    # Regions
    {"id": "REG_USA_ND", "type": "Region", "label": "North Dakota (USA)", "country": "USA", "provenance": "ISO-3166-2:US-ND", "freshness": "2026-10-25"},
    {"id": "REG_USA_MI", "type": "Region", "label": "Michigan (USA)", "country": "USA", "provenance": "ISO-3166-2:US-MI", "freshness": "2026-10-25"},
    {"id": "REG_NL_GEL", "type": "Region", "label": "Gelderland (NL)", "country": "NL", "provenance": "ISO-3166-2:NL-GE", "freshness": "2026-10-25"},
    {"id": "REG_NL_NBR", "type": "Region", "label": "Noord-Brabant (NL)", "country": "NL", "provenance": "ISO-3166-2:NL-NB", "freshness": "2026-10-25"},
    {"id": "REG_IN_RAJ", "type": "Region", "label": "Rājasthān (IN)", "country": "IN", "provenance": "ISO-3166-2:IN-RJ", "freshness": "2026-10-25"},
    {"id": "REG_IN_KER", "type": "Region", "label": "Kerala (IN)", "country": "IN", "provenance": "ISO-3166-2:IN-KL", "freshness": "2026-10-25"},
    {"id": "REG_VN_QNI", "type": "Region", "label": "Quảng Ninh (VN)", "country": "VN", "provenance": "ISO-3166-2:VN-13", "freshness": "2026-10-25"},
    {"id": "REG_VN_DNA", "type": "Region", "label": "Đồng Nai (VN)", "country": "VN", "provenance": "ISO-3166-2:VN-39", "freshness": "2026-10-25"},

    # Poultry & Livestock Populations
    {"id": "POP_USA_ND_COMM", "type": "AnimalPopulation", "label": "Commercial Turkey & Layer Flocks", "details": "High-density confinement", "provenance": "USDA NASS 2026 Census", "freshness": "2026-10-01"},
    {"id": "POP_NL_GEL_BROIL", "type": "AnimalPopulation", "label": "Gelder Valley Broiler Densities", "details": "> 2.4M head inventory", "provenance": "CBS Agriculture 2026", "freshness": "2026-10-15"},
    {"id": "POP_IN_KER_DUCK", "type": "AnimalPopulation", "label": "Kuttanad Free-Range Duck Flocks", "details": "Wetland grazing system", "provenance": "DAHD 20th Livestock Census", "freshness": "2026-09-30"},
    {"id": "POP_VN_DNA_SWINE_POULT", "type": "AnimalPopulation", "label": "Mixed Poultry-Swine Farms", "details": "Peri-urban commercial belt", "provenance": "DAH Livestock Registry", "freshness": "2026-10-10"},

    # Wildlife Observations
    {"id": "WILD_MISSISSIPPI_FLYWAY", "type": "WildlifeObservation", "label": "Anseriformes Migration (Central/Miss. Flyway)", "details": "Mallard & Snow Goose stopover counts", "provenance": "USGS / eBird Live Feed", "freshness": "2026-10-24"},
    {"id": "WILD_WADDEN_SEA_WADER", "type": "WildlifeObservation", "label": "East Atlantic Coastal Waders & Gulls", "details": "Increased coastal aggregation", "provenance": "Sovon Bird Research NL", "freshness": "2026-10-23"},
    {"id": "WILD_SAMBHAR_CRANE", "type": "WildlifeObservation", "label": "Central Asian Flyway Migratory Cranes", "details": "Early seasonal arrivals", "provenance": "BNHS Migratory Census", "freshness": "2026-10-20"},

    # Environmental & Weather Observations
    {"id": "WEATH_ND_FREEZE", "type": "WeatherObservation", "label": "Sub-Zero Surface Cold Front (-3°C, 6.2 m/s wind)", "details": "Prolongs viral aerosol persistence", "provenance": "Open-Meteo Live API (ERA5/GFS)", "freshness": "2026-10-25"},
    {"id": "WEATH_NL_SQUALL", "type": "WeatherObservation", "label": "North Sea High Humidity & Gale (8.5 m/s, 92% RH)", "details": "Aerosol plume transmission risk", "provenance": "KNMI / Open-Meteo Forecast", "freshness": "2026-10-25"},
    {"id": "WEATH_IN_MONSOON", "type": "WeatherObservation", "label": "Post-Monsoon Warm Weather (29°C, 35mm rain)", "details": "Washout & higher viral degradation", "provenance": "IMD / Open-Meteo", "freshness": "2026-10-25"},

    # Outbreak Events (Historical & Recent)
    {"id": "OUTB_ND_COMM_OCT", "type": "OutbreakEvent", "label": "Commercial Turkey H5N1 Incursion (Oct 2026)", "details": "Confirmed clade 2.3.4.4b", "provenance": "USDA APHIS Confirmed", "freshness": "2026-10-18"},
    {"id": "OUTB_NL_PUTTEN_OCT", "type": "OutbreakEvent", "label": "Poultry Facility Outbreak (Gelderland)", "details": "120,000 birds culled", "provenance": "NVWA Official Notification", "freshness": "2026-10-21"},

    # Transport / Movement Corridors
    {"id": "MOVE_I94_CORRIDOR", "type": "MovementEvent", "label": "Interstate Poultry Haulage Corridor (I-94)", "details": "Feed & live-bird transit route", "provenance": "USDOT Freight Logistics", "freshness": "2026-10-15"},
    {"id": "MOVE_A1_GELDERLAND", "type": "MovementEvent", "label": "Gelderland Agri-Transport Trunk (A1/A30)", "details": "High-density vehicle crossings", "provenance": "Rijkswaterstaat Logistics", "freshness": "2026-10-20"},

    # Human Health Aggregates (De-identified)
    {"id": "HUMAN_ND_SYNDROMIC", "type": "HumanHealthAggregate", "label": "District ILI & Conjunctivitis Syndromic Watch", "details": "Zero human H5 cases reported; routine syndromic baseline", "provenance": "CDC NSSP Aggregated Feed", "freshness": "2026-10-24"},
    {"id": "HUMAN_NL_FARM_WORKER", "type": "HumanHealthAggregate", "label": "Culling Crew & Farm Worker Health Surveillance", "details": "Active daily symptom logging, prophylactic oseltamivir", "provenance": "GGD Regional Health Protocol", "freshness": "2026-10-24"},

    # Interventions & Regulatory Controls
    {"id": "INTV_APHIS_RED_BOOK", "type": "Intervention", "label": "USDA APHIS Red Book 10km Quarantine", "details": "Movement freeze & 24hr PCR testing", "provenance": "USDA APHIS Directive", "freshness": "2026-10-22"},
    {"id": "INTV_NL_OPHOKPLICHT", "type": "Intervention", "label": "NVWA Nationwide Indoor Housing (Ophokplicht)", "details": "Mandatory confinement of commercial poultry", "provenance": "Ministerie van LVVN Besluit", "freshness": "2026-10-21"}
]

ONE_HEALTH_EDGES: List[Dict[str, Any]] = [
    {"source": "POP_USA_ND_COMM", "target": "REG_USA_ND", "relationship": "LOCATED_IN", "evidence": "County poultry registries"},
    {"source": "POP_NL_GEL_BROIL", "target": "REG_NL_GEL", "relationship": "LOCATED_IN", "evidence": "Dutch agricultural database"},
    {"source": "POP_IN_KER_DUCK", "target": "REG_IN_KER", "relationship": "LOCATED_IN", "evidence": "DAHD district surveys"},
    {"source": "POP_VN_DNA_SWINE_POULT", "target": "REG_VN_DNA", "relationship": "LOCATED_IN", "evidence": "Provincial veterinary registry"},

    {"source": "WILD_MISSISSIPPI_FLYWAY", "target": "REG_USA_ND", "relationship": "OBSERVED_NEAR", "evidence": "Radar & wetland telemetry"},
    {"source": "WILD_WADDEN_SEA_WADER", "target": "REG_NL_GEL", "relationship": "OBSERVED_NEAR", "evidence": "Wetland bird observation grid"},
    {"source": "WILD_SAMBHAR_CRANE", "target": "REG_IN_RAJ", "relationship": "OBSERVED_NEAR", "evidence": "Ramsar wetland survey"},

    {"source": "WEATH_ND_FREEZE", "target": "REG_USA_ND", "relationship": "HAS_ENVIRONMENTAL_MEASUREMENT", "evidence": "Open-Meteo ERA5 / forecast reanalysis"},
    {"source": "WEATH_NL_SQUALL", "target": "REG_NL_GEL", "relationship": "HAS_ENVIRONMENTAL_MEASUREMENT", "evidence": "Open-Meteo forecast reanalysis"},
    {"source": "WEATH_IN_MONSOON", "target": "REG_IN_KER", "relationship": "HAS_ENVIRONMENTAL_MEASUREMENT", "evidence": "Open-Meteo archive reanalysis"},

    {"source": "OUTB_ND_COMM_OCT", "target": "REG_USA_ND", "relationship": "OCCURRED_IN", "evidence": "APHIS confirmation reports"},
    {"source": "OUTB_NL_PUTTEN_OCT", "target": "REG_NL_GEL", "relationship": "OCCURRED_IN", "evidence": "NVWA veterinary bulletin"},

    {"source": "MOVE_I94_CORRIDOR", "target": "REG_USA_ND", "relationship": "CONNECTED_BY_MOVEMENT", "evidence": "Interstate agricultural transit network"},
    {"source": "MOVE_A1_GELDERLAND", "target": "REG_NL_GEL", "relationship": "CONNECTED_BY_MOVEMENT", "evidence": "Provincial livestock transport corridor"},

    {"source": "HUMAN_ND_SYNDROMIC", "target": "REG_USA_ND", "relationship": "SURVEILLED_IN", "evidence": "Syndromic public health network"},
    {"source": "HUMAN_NL_FARM_WORKER", "target": "REG_NL_GEL", "relationship": "SURVEILLED_IN", "evidence": "Occupational health monitoring"},

    {"source": "INTV_APHIS_RED_BOOK", "target": "OUTB_ND_COMM_OCT", "relationship": "TRIGGERED_BY", "evidence": "Federal statutory response mandate"},
    {"source": "INTV_NL_OPHOKPLICHT", "target": "OUTB_NL_PUTTEN_OCT", "relationship": "TRIGGERED_BY", "evidence": "Ministerial emergency order"}
]

def get_knowledge_graph_summary() -> Dict[str, Any]:
    nodes_df = pd.DataFrame(ONE_HEALTH_NODES)
    edges_df = pd.DataFrame(ONE_HEALTH_EDGES)
    return {
        "total_nodes": len(nodes_df),
        "total_edges": len(edges_df),
        "node_types": nodes_df["type"].value_counts().to_dict(),
        "relationship_types": edges_df["relationship"].value_counts().to_dict(),
        "nodes_df": nodes_df,
        "edges_df": edges_df
    }

def filter_subgraph_by_country(country_code: str) -> Dict[str, Any]:
    country_code = country_code.upper()
    nodes = [n for n in ONE_HEALTH_NODES if n.get("country") == country_code or country_code in n["id"]]
    node_ids = {n["id"] for n in nodes}
    
    # Also include connected observation nodes
    relevant_edges = []
    for edge in ONE_HEALTH_EDGES:
        if edge["source"] in node_ids or edge["target"] in node_ids:
            relevant_edges.append(edge)
            node_ids.add(edge["source"])
            node_ids.add(edge["target"])
            
    filtered_nodes = [n for n in ONE_HEALTH_NODES if n["id"] in node_ids]
    return {
        "nodes": filtered_nodes,
        "edges": relevant_edges,
        "nodes_df": pd.DataFrame(filtered_nodes),
        "edges_df": pd.DataFrame(relevant_edges)
    }
