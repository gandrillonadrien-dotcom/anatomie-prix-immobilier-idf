"""Garde l'appli Streamlit Community Cloud éveillée.

Streamlit met en veille une appli sans visite depuis 12 h. Une simple requête HTTP
ne suffit pas (l'appli ne démarre qu'avec le JavaScript de la page) : on ouvre donc
la page dans un vrai navigateur ; si elle dort, on clique sur le bouton de réveil et
on attend que l'appli s'affiche vraiment. En cas d'échec, le run finit en erreur
(croix rouge dans l'onglet Actions) au lieu de passer au vert sans rien faire.
Usage : python scripts/reveil.py https://ton-appli.streamlit.app
"""
import re
import sys

from playwright.sync_api import sync_playwright

URL = sys.argv[1]
REVEIL = re.compile("get this app back up", re.I)


def bouton_reveil(page):
    for f in page.frames:
        try:
            b = f.get_by_role("button", name=REVEIL)
            if b.count():
                return b.first
        except Exception:
            pass
    return None


def appli_visible(page):
    for f in page.frames:
        try:
            if f.locator('[data-testid="stAppViewContainer"]').count():
                return True
        except Exception:
            pass
    return False


def attendre(page, test, secondes):
    for _ in range(secondes // 3):
        if test():
            return True
        page.wait_for_timeout(3000)
    return test()


with sync_playwright() as p:
    nav = p.chromium.launch()
    page = nav.new_page()
    page.goto(URL, wait_until="domcontentloaded", timeout=120_000)
    # jusqu'à 90 s pour voir soit le bouton de réveil, soit l'appli
    attendre(page, lambda: bouton_reveil(page) or appli_visible(page), 90)
    bouton = bouton_reveil(page)
    if bouton:
        print("Appli en veille : clic sur le bouton de réveil")
        bouton.click()
        if not attendre(page, lambda: appli_visible(page), 300):
            sys.exit("L'appli ne s'est pas affichée 5 minutes après le réveil")
        print("Appli réveillée")
    elif appli_visible(page):
        print("Appli déjà éveillée")
    else:
        sys.exit("Ni l'appli ni le bouton de réveil n'ont été trouvés")
    page.wait_for_timeout(20_000)       # une vraie visite de quelques secondes
    nav.close()
