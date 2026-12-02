"""Ensures NAV_GROUPS and PAGE_ALIASES are defined before PAGE_ICONS"""
with open('app.py', 'r', encoding='utf-8') as f:
    text = f.read()

nav_defs = '''NAV_GROUPS = {
    "SURVEILLANCE & MAPPING": [
        "Home",
        "Geographic outbreak map",
        "Regional risk & assessment",
    ],
    "DECISION SUPPORT & ACTION": [
        "Stakeholder decision support",
        "What-if scenario analysis",
        "Disease guidance library",
    ],
    "REPORTS & VERIFICATION": [
        "Reports & research",
    ],
}

PAGE_ALIASES = {
    "Home": "Home",
    "Geographic outbreak map": "Geographic outbreak map",
    "Regional risk & assessment": "Regional risk & assessment",
    "Stakeholder decision support": "Stakeholder decision support",
    "What-if scenario analysis": "What-if scenario analysis",
    "What-if scenario simulator": "What-if scenario analysis",
    "Scenario & comparison": "What-if scenario analysis",
    "Disease guidance library": "Disease guidance library",
    "Disease knowledge repository": "Disease guidance library",
    "Reports & research": "Reports & research",
    "Prediction explorer": "Regional risk & assessment",
    "Situation assessment": "Regional risk & assessment",
    "Area watch and map": "Geographic outbreak map",
    "Area watch & map": "Geographic outbreak map",
    "Prevention and guidance": "Stakeholder decision support",
}

PAGE_ICONS = {'''

text = text.replace('PAGE_ICONS = {', nav_defs, 1)

with open('app.py', 'w', encoding='utf-8') as f:
    f.write(text)

print("NAV_GROUPS and PAGE_ALIASES positioned successfully!")
