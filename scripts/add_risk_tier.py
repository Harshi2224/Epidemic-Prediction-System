"""Inserts risk_tier helper in app.py"""
with open('app.py', 'r', encoding='utf-8') as f:
    text = f.read()

target = 'def tier_label(tier):'
helper_def = '''def risk_tier(score) -> str:
    if score is None:
        return "LOW"
    try:
        val = float(score)
    except (ValueError, TypeError):
        return "LOW"
    if val >= 75.0:
        return "CRITICAL"
    if val >= 50.0:
        return "HIGH"
    if val >= 25.0:
        return "MODERATE"
    return "LOW"


def tier_label(tier):'''

if target in text:
    text = text.replace(target, helper_def, 1)
    with open('app.py', 'w', encoding='utf-8') as f:
        f.write(text)
    print("Added risk_tier helper function successfully!")
else:
    print("Target not found")
