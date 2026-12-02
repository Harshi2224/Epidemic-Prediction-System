"""Fixes is_live_mode check in app.py"""
with open('app.py', 'r', encoding='utf-8') as f:
    text = f.read()

target = 'is_live_mode = "Live Real-Time Forecast" in surv_mode'
replacement = 'is_live_mode = True if (surv_mode is None or "Live" in str(surv_mode)) else False'

if target in text:
    text = text.replace(target, replacement, 1)
    with open('app.py', 'w', encoding='utf-8') as f:
        f.write(text)
    print("Fixed is_live_mode check successfully!")
else:
    print("Target not found; trying regex")
    text = re.sub(r'is_live_mode\s*=\s*"Live Real-Time Forecast"\s*in\s*surv_mode', replacement, text)
    with open('app.py', 'w', encoding='utf-8') as f:
        f.write(text)
    print("Fixed is_live_mode check via regex!")
