"""
Télécharge les fichiers DVF géolocalisés pour l'Île-de-France.
=============================================================
Source : Etalab / data.gouv.fr — « Demandes de valeurs foncières géolocalisées »
Ces fichiers contiennent latitude/longitude par transaction, indispensables
pour l'enrichissement BPE et IDFM.

Le script est RELANÇABLE : les fichiers déjà présents sont ignorés.
Si le téléchargement s'interrompt, relance-le simplement.

Lancement :  python pipeline/telecharger_dvf.py
Résultat  :  data/brut/dvf_<annee>_<dept>.csv.gz, lu par charger_dvf.py
"""

import urllib.error
import urllib.request
from pathlib import Path

# --- Paramètres : modifie ces deux listes si tu veux changer le périmètre ---
ANNEES = [2025]          # millésime étudié (2021 à 2025 disponibles)
DEPTS = ["75", "77", "78", "91", "92", "93", "94", "95"]   # Île-de-France

RACINE = Path(__file__).resolve().parents[1]
DOSSIER = RACINE / "data" / "brut"          # là où charger_dvf.py les cherche
BASE = ("https://files.data.gouv.fr/geo-dvf/latest/csv/"
        "{annee}/departements/{dept}.csv.gz")


def telecharger(url: str, cible: Path) -> int:
    """Télécharge une URL vers un fichier. Retourne la taille en octets."""
    req = urllib.request.Request(
        url, headers={"User-Agent": "projet-capstone-IA03/1.0"})
    temporaire = cible.with_suffix(cible.suffix + ".part")
    with urllib.request.urlopen(req, timeout=60) as rep, \
            open(temporaire, "wb") as sortie:
        while True:
            bloc = rep.read(65536)
            if not bloc:
                break
            sortie.write(bloc)
    temporaire.replace(cible)          # renommage final = téléchargement complet
    return cible.stat().st_size


def main() -> None:
    DOSSIER.mkdir(parents=True, exist_ok=True)
    total = len(ANNEES) * len(DEPTS)
    ok = deja = echecs = 0
    octets = 0

    print(f"Téléchargement de {total} fichiers vers {DOSSIER}\n")
    for annee in ANNEES:
        for dept in DEPTS:
            cible = DOSSIER / f"dvf_{annee}_{dept}.csv.gz"
            if cible.exists():
                deja += 1
                octets += cible.stat().st_size
                print(f"  = {cible.name:<22} déjà présent")
                continue
            url = BASE.format(annee=annee, dept=dept)
            try:
                taille = telecharger(url, cible)
                ok += 1
                octets += taille
                print(f"  + {cible.name:<22} {taille / 1e6:>6.1f} Mo")
            except urllib.error.HTTPError as err:
                echecs += 1
                print(f"  ! {cible.name:<22} erreur HTTP {err.code}")
            except Exception as err:                      # réseau, timeout...
                echecs += 1
                print(f"  ! {cible.name:<22} {type(err).__name__}: {err}")

    print(f"\nTerminé : {ok} téléchargés, {deja} déjà présents, "
          f"{echecs} en échec — {octets / 1e6:.0f} Mo au total.")
    if echecs:
        print("Relance le script : il reprendra uniquement les manquants.")


if __name__ == "__main__":
    main()