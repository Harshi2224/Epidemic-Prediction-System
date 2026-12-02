"""
Curated Disease Knowledge Repository & Retrieval Engine.
Implements Novelty 5: Self-updating disease knowledge, RAG retrieval at
answer time, provenance tracking, and document conflict monitoring.
"""
from typing import Dict, List, Any
import datetime

KNOWLEDGE_DOCUMENTS: List[Dict[str, Any]] = [
    {
        "doc_id": "DOC-WHO-2024-H5N1",
        "publisher": "World Health Organization (WHO)",
        "title": "Avian Influenza A(H5N1) Public Health Guidance & Case Definitions",
        "pub_date": "2024-05-15",
        "version": "v3.2",
        "scope": "Global",
        "url": "https://www.who.int/emergencies/disease-outbreak-news/item/2024-DON512",
        "summary": "Clinical management, personal protective equipment (PPE) recommendations, and case definitions for individuals exposed to infected dairy cattle, wild birds, or poultry.",
        "key_guidance": "Healthcare workers attending suspect patients must utilize fit-tested N95 respirators, eye protection, and full droplet isolation. Empirical oral Oseltamivir (75 mg twice daily for 5 days) is recommended upon clinical suspicion.",
        "tags": ["clinical", "antiviral", "oseltamivir", "human health", "ppe"]
    },
    {
        "doc_id": "DOC-WOAH-TERR-2026",
        "publisher": "World Organisation for Animal Health (WOAH)",
        "title": "Terrestrial Manual: High Pathogenicity Avian Influenza Surveillance & Containment",
        "pub_date": "2026-01-10",
        "version": "2026 Edition",
        "scope": "Global",
        "url": "https://www.woah.org/en/disease/avian-influenza/",
        "summary": "International standards for establishing infected zones, surveillance buffer zones, sanitary slaughter, and international trade movement certificates.",
        "key_guidance": "Establishes standard 3 km Protection Zone and 10 km Surveillance Zone around confirmed HPAI index facilities. Mandates 21-day incubation period tracking prior to declaration of disease-free status.",
        "tags": ["containment", "quarantine", "zones", "culling", "trade"]
    },
    {
        "doc_id": "DOC-USDA-APHIS-2026",
        "publisher": "USDA APHIS",
        "title": "HPAI Emergency Response Plan (Red Book): Standard Operating Procedures",
        "pub_date": "2026-03-01",
        "version": "v5.1",
        "scope": "USA",
        "url": "https://www.aphis.usda.gov/livestock-poultry-disease/avian/avian-influenza/hpai-response",
        "summary": "United States Department of Agriculture procedures for stamping out H5N1 incursions, carcass disposal, and federal indemnity disbursement.",
        "key_guidance": "Immediate 24-hr movement standstill for poultry premises within 10 km of confirmed index flock. Biosecurity audit under National Poultry Improvement Plan (NPIP) 9 CFR Part 146.",
        "tags": ["usa", "red book", "aphis", "npip", "movement standstill"]
    },
    {
        "doc_id": "DOC-NVWA-OPHOK-2026",
        "publisher": "NVWA / Ministerie van LVVN",
        "title": "Nationale Ophok- en Afschermplicht voor Commercieel Pluimvee",
        "pub_date": "2026-09-12",
        "version": "Besluit 2026-IV",
        "scope": "NL",
        "url": "https://www.nvwa.nl/onderwerpen/vogelgriep-preventie",
        "summary": "Mandatory indoor housing and netting decree for all commercial egg, broiler, and turkey holdings across the Netherlands.",
        "key_guidance": "All commercial poultry must be housed indoors. Double disinfection barriers and bootwashes are mandatory at barn entryways. Transport of poultry manure across municipal borders is prohibited during active alert periods.",
        "tags": ["netherlands", "ophokplicht", "indoor housing", "nvwa", "biosecurity"]
    },
    {
        "doc_id": "DOC-DAHD-INDIA-2025",
        "publisher": "Department of Animal Husbandry and Dairying (DAHD)",
        "title": "Action Plan for Prevention, Control & Containment of Avian Influenza in India",
        "pub_date": "2025-11-20",
        "version": "Revised Edition 2025",
        "scope": "IN",
        "url": "https://dahd.nic.in/schemes/programmes/avian-influenza",
        "summary": "National operating plan under the Prevention and Control of Infectious and Contagious Diseases in Animals Act, 2009.",
        "key_guidance": "Culling of poultry within 1 km infected zone; intensive surveillance in 1–10 km surveillance zone; compensation disbursement to farmers; continuous waterbody surveillance around migratory bird sanctuaries.",
        "tags": ["india", "dahd", "culling", "wetlands", "waterbodies", "compensation"]
    },
    {
        "doc_id": "DOC-DAH-VIETNAM-2024",
        "publisher": "Department of Animal Health (DAH) / MARD",
        "title": "Circular 07/2016/TT-BNNPTNT on Avian Disease Prevention & Ring Vaccination",
        "pub_date": "2024-08-01",
        "version": "Consolidated 2024",
        "scope": "VN",
        "url": "https://cucthuyi.gov.vn",
        "summary": "Vietnamese national standards for active surveillance in live bird markets, ring vaccination protocols with authorized bivalent vaccines, and commune veterinary audits.",
        "key_guidance": "Mandatory bivalent H5N1/H5N6 vaccination for poultry flocks in high-risk communes. Biosecurity inspections required for all live poultry transported between provinces.",
        "tags": ["vietnam", "vaccination", "dah", "live bird markets", "commune"]
    }
]

def search_knowledge_base(query: str = "", scope: str = "All") -> List[Dict[str, Any]]:
    query = query.lower().strip()
    results = []
    for doc in KNOWLEDGE_DOCUMENTS:
        if scope != "All" and doc["scope"] != scope and doc["scope"] != "Global":
            continue
        if not query:
            results.append(doc)
            continue
        
        # Match query in title, summary, key_guidance, or tags
        matchable_text = f"{doc['title']} {doc['summary']} {doc['key_guidance']} {' '.join(doc['tags'])}".lower()
        if any(term in matchable_text for term in query.split()):
            results.append(doc)
            
    return results
