"""Garde l'appli Streamlit Community Cloud éveillée.

Streamlit met en veille une appli sans visite depuis 12 h. Une simple requête HTTP
ne suffit pas (l'appli ne démarre qu'avec le JavaScript de la page) : on ouvre donc
la page dans un vrai navigateur et, si elle dort, on clique sur le bouton de réveil.
Usage : python scripts/reveil.py https://ton-appli.streamlit.app
"""
import sys

from playwright.sync_api import sync_playwright

url = sys.argv[1]
with sync_playwright() as p:
    nav = p.chromium.launch()
    page = nav.new_page()
    page.goto(url, wait_until="domcontentloaded", timeout=90_000)
    page.wait_for_timeout(15_000)
    bouton = page.get_by_role("button", name="Yes, get this app back up!")
    if bouton.count():
        print("Appli en veille : réveil")
        bouton.first.click()
        page.wait_for_timeout(90_000)
    else:
        print("Appli déjà éveillée")
    page.wait_for_timeout(15_000)
    nav.close()
