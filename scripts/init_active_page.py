"""Initializes active_page before the nav loop"""
with open('app.py', 'r', encoding='utf-8') as f:
    text = f.read()

target = 'for section_title, section_pages in NAV_GROUPS.items():'
replacement = '''if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Home"

for section_title, section_pages in NAV_GROUPS.items():'''

text = text.replace(target, replacement, 1)

with open('app.py', 'w', encoding='utf-8') as f:
    f.write(text)

print("Initialized active_page in session_state!")
