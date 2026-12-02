"""Fixes card_row threshold and priority variables"""
with open('app.py', 'r', encoding='utf-8') as f:
    text = f.read()

target = '''        c_driver = str(card_row.get("primary_driver", "vet_outbreak_lag1w"))
        c_env = str(card_row.get("environmental_trigger", "wind_speed_mean_ms"))
        c_raw = float(card_row.get("prob_raw", 0.0))

        st.markdown('''

replacement = '''        c_driver = str(card_row.get("primary_driver", "vet_outbreak_lag1w"))
        c_env = str(card_row.get("environmental_trigger", "wind_speed_mean_ms"))
        c_raw = float(card_row.get("prob_raw", 0.0))
        c_thresh = float(card_row.get("decision_threshold", 0.50))
        c_prio = clean_text(card_row.get("action_priority", card_row.get("alert_level", "Routine")), "Routine")

        st.markdown('''

text = text.replace(target, replacement)
text = text.replace('{decision_threshold(card_row):.2f}', '{c_thresh:.2f}')
text = text.replace('{action_priority(card_row)}', '{c_prio}')

with open('app.py', 'w', encoding='utf-8') as f:
    f.write(text)

print("Fixed card_row variables successfully!")
