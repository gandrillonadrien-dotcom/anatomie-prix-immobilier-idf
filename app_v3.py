"""
L'anatomie du prix immobilier — Île-de-France
================================================
Application du projet capstone IA-03 (CentraleSupélec). La soutenance se fait dans
l'application, sans diapositives.

DESIGNS — choix en pied de page (« Soutenance ») ou en haut à droite (les autres) :
    Soutenance / Soutenance clair   une scène à la fois, pilotée au clavier
    Sombre / Clair                  les quatre onglets à faire défiler

DONNÉES — tout passe par data/dvf.db (partie DVF) et data/annonces/annonces.db :
    python pipeline/charger_dvf.py      -> transactions, entonnoir, entonnoir_points
    python pipeline/enrichir.py         -> transactions_enrichies, communes, src_*
    python pipeline/entrainer.py        -> modèles, R², parts, importance
    python pipeline/segmenter.py        -> types de territoire
    python pipeline/comparer_modeles.py -> Ridge / Random Forest / gradient boosting

Lancement :  streamlit run app_v3.py
"""

import base64
import os
import json
import sqlite3
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from pathlib import Path

import sys

import joblib
import numpy as np
import pandas as pd
import pydeck as pdk
import sklearn
import streamlit as st
import streamlit.components.v1 as components
import matplotlib.colors as mcolors

# Le code de préparation des variables est PARTAGÉ avec l'entraînement :
# un bien estimé ici est préparé exactement comme les ventes d'entraînement.
sys.path.insert(0, str(Path(__file__).parent / "pipeline"))
import enrichir as enr                                              # noqa: E402
from variables import (preparer, shapley_blocs, SOUS_ENSEMBLES,     # noqa: E402
                       TYPES, LIBELLES_BLOCS)

DB_PATH = Path(__file__).parent / "data" / "dvf.db"
# Sur GitHub, la base est envoyée compressée (dvf.db.gz, < 25 Mo pour l'envoi par le
# site) : on la décompresse au premier lancement si dvf.db manque.
if not DB_PATH.exists() and DB_PATH.with_suffix(".db.gz").exists():
    import gzip, shutil
    with gzip.open(DB_PATH.with_suffix(".db.gz"), "rb") as _src, \
            open(DB_PATH.with_suffix(".tmp"), "wb") as _dst:
        shutil.copyfileobj(_src, _dst)
    DB_PATH.with_suffix(".tmp").replace(DB_PATH)
# Version en ligne (Streamlit Community Cloud) : les annonces n'y sont présentes que
# sous forme de résultats agrégés (data/resultats_annonces.db : pas d'URL, de texte, de
# photo ni de position) ; l'explorateur d'annonces et Bob restent en local. Le mode
# s'active tout seul quand la base complète des annonces est absente.
EN_LIGNE = (os.environ.get("APP_MODE", "").lower() == "dvf"
            or not (Path(__file__).parent / "data" / "annonces" / "annonces.db").exists())
NB_ETAPES = 4
MSG_BASE_ABSENTE = ("Base absente ou incomplète — lance :  "
                    "python pipeline/charger_dvf.py  puis  "
                    "python pipeline/enrichir.py")

# Designs de l'appli. « Sombre » et « Clair » : les quatre onglets à faire défiler.
# « Soutenance » (et sa variante claire, pour un vidéoprojecteur peu lumineux) :
# une scène à la fois, pilotée au clavier, textes et graphiques agrandis. Chaque
# design fixe la palette de l'interface et des graphiques ; les couleurs des séries
# de données (blocs, segments, texte / photos) restent les mêmes.
STYLES = {
    "Soutenance": dict(
        scenes=True, echelle=1.2,
        sombre=True, degrade=("#ffcf5c", "#3d78c9"), trait=1, police="Inter", google=None,
        rayon=14,
        FOND="#0a1220", CARTE="#111c30", CARTE2="#16243c", BORDURE="#26364f",
        TEXTE="#f1f4f9", TEXTE2="#aab4c5", TEXTE3="#8090a6", DOUX="#d3dae6",
        AXE="#8f9cb0", NEUTRE="#33435c", GRILLE="#1b2a43", SEPARATEUR="#1d2b44",
        SURVOL="#1a2a45", CHAMP="#2e4060", BLEU="#5b9cf0", BLEU2="#86b8f7",
        SUR_ACCENT="#08111f", ICONE="#1b3358", GRIS="#5a6a82"),
    "Soutenance clair": dict(
        scenes=True, echelle=1.2,
        sombre=False, degrade=("#e8a13a", "#2a9d8f", "#16335c"), trait=1, police="Inter",
        google=None, rayon=10,
        FOND="#f3f5f9", CARTE="#ffffff", CARTE2="#f2f5f9", BORDURE="#d5dce6",
        TEXTE="#101a2b", TEXTE2="#44536a", TEXTE3="#5d6b80", DOUX="#2c3a4f",
        AXE="#5d6b80", NEUTRE="#c3ccd8", GRILLE="#e8ecf2", SEPARATEUR="#e3e8ef",
        SURVOL="#eef2f7", CHAMP="#c6d0dc", BLEU="#16335c", BLEU2="#23487c",
        SUR_ACCENT="#ffffff", ICONE="#dfe7f2", GRIS="#9aa6b6"),
    "Sombre": dict(
        sombre=True, degrade=("#ffc640", "#2b5f96"), trait=0.5, police="Inter", google="Inter:wght@400;500;600", rayon=12,
        FOND="#0b0b0e", CARTE="#121217", CARTE2="#141419", BORDURE="#23232a",
        TEXTE="#f2f2f0", TEXTE2="#9a9a96", TEXTE3="#7c7c78", DOUX="#c9c9c4",
        AXE="#8a8a85", NEUTRE="#3a3a42", GRILLE="#1e1e24", SEPARATEUR="#1f1f26",
        SURVOL="#16161c", CHAMP="#2a2a31", BLEU="#4a94e0", BLEU2="#6fb0f0",
        SUR_ACCENT="#ffffff", ICONE="#12324f", GRIS="#55555c"),
    "Clair": dict(
        sombre=False, degrade=("#f0a04b", "#2a9d8f", "#12355b"), trait=1, police="IBM Plex Sans", google="IBM+Plex+Sans:wght@400;500;600",
        rayon=6,
        FOND="#f1f4f8", CARTE="#ffffff", CARTE2="#f5f7fa", BORDURE="#d3dae2",
        TEXTE="#14202e", TEXTE2="#4a5868", TEXTE3="#5f6b78", DOUX="#33414f",
        AXE="#5f6b78", NEUTRE="#c5ccd4", GRILLE="#e9edf1", SEPARATEUR="#e6eaef",
        SURVOL="#f3f5f8", CHAMP="#c9d1da", BLEU="#12355b", BLEU2="#1f4e79",
        SUR_ACCENT="#ffffff", ICONE="#dfe8f2", GRIS="#9aa6b2"),
}
STYLE_DEFAUT = "Sombre"
STYLES_PROPOSES = ["Sombre", "Clair"]      # designs offerts dans l'appli
NOM_STYLE = st.session_state.get("style") or STYLE_DEFAUT
if NOM_STYLE not in STYLES_PROPOSES:
    NOM_STYLE = STYLE_DEFAUT
    st.session_state["style"] = STYLE_DEFAUT
S = STYLES[NOM_STYLE]
S = STYLES[NOM_STYLE]
FOND, CARTE, CARTE2, BORDURE = S["FOND"], S["CARTE"], S["CARTE2"], S["BORDURE"]
TEXTE, TEXTE2, TEXTE3, DOUX = S["TEXTE"], S["TEXTE2"], S["TEXTE3"], S["DOUX"]
AXE, NEUTRE, GRILLE, SEPARATEUR = S["AXE"], S["NEUTRE"], S["GRILLE"], S["SEPARATEUR"]
SURVOL, CHAMP, SUR_ACCENT, ICONE = S["SURVOL"], S["CHAMP"], S["SUR_ACCENT"], S["ICONE"]
BLEU, BLEU2, GRIS = S["BLEU"], S["BLEU2"], S["GRIS"]
RAYON, RAYON_PETIT = S["rayon"], max(2, S["rayon"] - 3)
TRAIT = S["trait"]                       # épaisseur des bordures (px)
MODE_SCENES = bool(S.get("scenes"))       # design « Soutenance » : une scène à la fois
ECHELLE_WIDGETS = 1.12 if MODE_SCENES else 1.0     # idem pour les visuels HTML
_STATIC = Path(__file__).resolve().parent / "static"


def _police_embarquee(fichier, famille, graisse):
    """Police lue dans static/ et incluse dans la page : le design « Soutenance »
    s'affiche à l'identique sans Internet. Chaîne vide si le fichier manque (la
    police de repli du navigateur prend alors le relais)."""
    f = _STATIC / fichier
    if not f.exists():
        return ""
    return (f"@font-face {{ font-family:'{famille}'; font-weight:{graisse}; font-style:normal; "
            f"font-display:swap; src:url(data:font/woff2;base64,"
            f"{base64.b64encode(f.read_bytes()).decode()}) format('woff2'); }}\n")


POLICES_EMBARQUEES = (_police_embarquee("inter-latin-wght-normal.woff2", "Inter", "100 900")
                      + _police_embarquee("fraunces-latin-600-normal.woff2", "Fraunces", "600"))
POLICE_WIDGETS = '"Inter"'
# dégradé multicolore utilisé par les graphiques à une seule série
DEGRADE = mcolors.LinearSegmentedColormap.from_list("degrade", list(S["degrade"]))


def _luminance(c):
    c = c.lstrip("#")
    r, g, b = (int(c[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


FOND_SOMBRE = _luminance(S["FOND"]) < 0.5
# sur fond sombre, les teintes foncées du dégradé disparaissent : on les éclaircit


def couleurs_degrade(n):
    """n couleurs le long du dégradé du style (de la 1re à la dernière)."""
    return [DEGRADE(i / max(n - 1, 1)) for i in range(n)]


def melange(c1, c2, t):
    """Couleur entre c1 (t = 0) et c2 (t = 1)."""
    a = [int(c1.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]
    b = [int(c2.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


DEGRADE_POINTS = mcolors.LinearSegmentedColormap.from_list(
    "degrade_points",
    [melange(c, "#ffffff", 0.18) if FOND_SOMBRE else c for c in S["degrade"]])


def rgba(couleur, alpha):
    c = couleur.lstrip("#")
    return f"rgba({int(c[0:2], 16)},{int(c[2:4], 16)},{int(c[4:6], 16)},{alpha})"


DOSSIER_MODELES = Path(__file__).parent / "data" / "modeles"
MSG_MODELES_ABSENTS = ("Modèles absents — lance :  python pipeline/entrainer.py")
MSG_SEGMENTS_ABSENTS = "Segmentation absente — lance :  python pipeline/segmenter.py"
COULEURS_BLOCS = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a",
                  "N": "#5f5e5a"}

RAYON_POI = 1600            # rayon de recherche des points d'intérêt (m)


# ---------------------------------------------------------------------------
# 2. COUCHE DONNÉES
# ---------------------------------------------------------------------------
@st.cache_data
def lire_table(nom: str) -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame()
    try:
        with sqlite3.connect(DB_PATH) as con:
            return pd.read_sql(f"SELECT * FROM {nom}", con)
    except Exception:
        return pd.DataFrame()


@st.cache_data
def lire_sql(requete: str, params: tuple = ()) -> pd.DataFrame:
    """Requête paramétrée — évite de charger des tables entières."""
    if not DB_PATH.exists():
        return pd.DataFrame()
    try:
        with sqlite3.connect(DB_PATH) as con:
            return pd.read_sql(requete, con, params=params)
    except Exception:
        return pd.DataFrame()


def compter(table: str) -> int:
    """Nombre de lignes d'une table, 0 si elle n'existe pas."""
    df = lire_sql(f"SELECT COUNT(*) AS n FROM {table}")
    return 0 if df.empty else int(df["n"].iloc[0])


@st.cache_data(show_spinner=False)
def lire_proches(table: str, lat: float, lon: float, rayon_m: float):
    """Points d'une table source dans un carré autour du bien.

    Filtre d'abord par boîte englobante en SQL (rapide sur 460 000 équipements),
    la distance exacte est calculée ensuite.
    """
    dlat = rayon_m / 111_000
    dlon = rayon_m / (111_000 * np.cos(np.radians(lat)))
    return lire_sql(f"SELECT * FROM {table} WHERE lat BETWEEN ? AND ? "
                    f"AND lon BETWEEN ? AND ?",
                    (lat - dlat, lat + dlat, lon - dlon, lon + dlon))


def haversine_m(lat1, lon1, lats, lons):
    r = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lats)
    dp, dl = np.radians(lats - lat1), np.radians(lons - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


# L'API Adresse (BAN) a été transférée à l'IGN : l'ancien domaine
# api-adresse.data.gouv.fr ne répond plus depuis janvier 2026. Même format de
# réponse (GeoJSON, propriétés city et citycode) sur la Géoplateforme.
URLS_GEOCODAGE = ["https://data.geopf.fr/geocodage/search?limit=1&q=",
                  "https://api-adresse.data.gouv.fr/search/?limit=1&q="]


def _appeler_ban(adresse: str):
    erreur = None
    for base in URLS_GEOCODAGE:
        try:
            req = urllib.request.Request(base + urllib.parse.quote(adresse),
                                         headers={"User-Agent": "capstone-ia03-dvf"})
            with urllib.request.urlopen(req, timeout=5) as rep:
                data = json.loads(rep.read().decode())
            if data.get("features"):
                break
        except Exception as e:          # on essaie l'adresse suivante
            erreur = e
            data = None
    if not data or not data.get("features"):
        if erreur:
            print("Géocodage indisponible :", erreur, flush=True)
        raise LookupError("adresse introuvable")
    f = data["features"][0]
    lon, lat = f["geometry"]["coordinates"]
    prop = f["properties"]
    # citycode = code INSEE : identifie la commune sans ambiguïté (homonymes)
    return float(lat), float(lon), prop.get("city", ""), prop.get("citycode", "")


@st.cache_resource(show_spinner=False)
def _memoire_geocodage():
    """Pool et mémoire du géocodage, gardés d'une exécution du script à l'autre.

    Streamlit relance tout le script à chaque clic : un dictionnaire défini au
    niveau du module repart de zéro à chaque fois (les adresses étaient donc
    géocodées de nouveau à chaque clic, et un pool de threads recréé).
    """
    return {"pool": ThreadPoolExecutor(max_workers=2), "trouves": {}, "echecs": {}}


DELAI_NOUVEL_ESSAI = 60       # secondes avant de réessayer une adresse en échec


def geocoder_ban(adresse: str):
    """Géocode via l'API adresse officielle (BAN). None si indisponible.

    Appelé via un pool avec délai strict : sous Windows, une résolution DNS
    qui ne répond pas peut bloquer bien plus longtemps que le timeout passé
    à urlopen (celui-ci ne couvre pas la résolution DNS elle-même). Le pool
    n'attend pas ce thread s'il dépasse le délai — il se terminera seul.
    """
    memo = _memoire_geocodage()
    cle = " ".join(adresse.lower().split())
    if cle in memo["trouves"]:
        return memo["trouves"][cle]
    # sans réseau, ne pas rattendre 8 s à chaque clic : on réessaie après un délai
    if time.time() - memo["echecs"].get(cle, 0) < DELAI_NOUVEL_ESSAI:
        return None
    try:
        res = memo["pool"].submit(_appeler_ban, adresse).result(timeout=8)
    except (Exception, FutureTimeoutError):
        memo["echecs"][cle] = time.time()
        return None
    memo["trouves"][cle] = res
    return res


@st.cache_resource(show_spinner="Chargement des modèles…")
def charger_modeles():
    """Les 7 modèles par type de bien, ou None s'il en manque un."""
    modeles = {}
    for type_bien in TYPES:
        for sous in SOUS_ENSEMBLES:
            f = DOSSIER_MODELES / f"{type_bien.lower()}_{sous}.joblib"
            if not f.exists():
                return None
            modeles[(type_bien, sous)] = joblib.load(f)
    return modeles


@st.cache_resource(show_spinner="Chargement des sources…")
def charger_sources():
    """Sources d'enrichissement, réduites au strict nécessaire."""
    categories = sorted({sd for liste in enr.CATEGORIES_BPE.values()
                         for sd in liste})
    marques = ",".join("?" * len(categories))
    return {
        "gares": lire_table("src_gares"),
        "arrets": lire_sql("SELECT ArRType, lat, lon FROM src_arrets "
                           "WHERE ArRType = 'bus'"),
        "equipements": lire_sql(f"SELECT sous_domaine, lat, lon FROM "
                                f"src_equipements WHERE sous_domaine IN "
                                f"({marques})", tuple(categories)),
        "carreaux": lire_table("src_carreaux"),
    }


@st.cache_data(show_spinner="Analyse de l'emplacement…")
def variables_emplacement(lat: float, lon: float, p95_commune: float):
    """Variables de localisation et socio-économiques d'une adresse.

    Mêmes fonctions que enrichir.py : aucune divergence possible avec
    l'entraînement. Mis en cache par adresse — déplacer un curseur de surface
    ne relance pas ce calcul.
    """
    src = charger_sources()
    t = pd.DataFrame({"latitude": [lat], "longitude": [lon]})
    t = enr.variables_reseau_ferre(t, src["gares"])
    t = enr.variables_bus(t, src["arrets"])
    t = enr.variables_equipements(t, src["equipements"])
    t = enr.variables_socio_economiques(t, src["carreaux"])
    t["prox_rel_station"] = float(np.clip(1 - t["dist_station"].iloc[0]
                                          / p95_commune, 0, 1))
    return t


def estimer(type_bien, surface, pieces, nb_dep, terrain, emplacement,
            modeles, base_log_m2):
    """Prix au m² estimé et contribution de chaque bloc, en €/m².

    Les 7 modèles donnent le prix au m² prédit avec chaque combinaison de
    blocs ; la contribution d'un bloc est la moyenne, sur les 6 ordres
    d'ajout, de ce qu'il change — calculée en €/m², donc additive.
    """
    ligne = emplacement.copy()
    ligne["surface_reelle_bati"] = surface
    ligne["nombre_pieces_principales"] = pieces
    ligne["nb_dependances"] = nb_dep
    ligne["surface_terrain"] = terrain
    X = preparer(ligne, type_bien)
    v = {"": float(np.exp(base_log_m2))}
    for sous in SOUS_ENSEMBLES:
        m = modeles[(type_bien, sous)]
        v[sous] = float(np.exp(m["modele"].predict(X[m["colonnes"]])[0]))
    return v, shapley_blocs(v)


# ---------------------------------------------------------------------------
# 3. STYLE — CSS pour rapprocher Streamlit de la maquette
# ---------------------------------------------------------------------------
# Polices : Google Fonts pour « Sombre » et « Clair » (repli sur la police du système
# sans Internet) ; embarquées pour « Soutenance ».
IMPORT_POLICE = (f"@import url('https://fonts.googleapis.com/css2?family={S['google']}"
                 f"&display=swap');" if S.get("google") and S["police"] != "Inter" else "")
if S["police"] == "Inter" and not MODE_SCENES:
    IMPORT_POLICE += POLICES_EMBARQUEES
CSS = f"""
<style>
{IMPORT_POLICE}
html, body, .stApp, .stMarkdown, button, input, textarea, select {{
  font-family: "{S["police"]}", "Source Sans Pro", sans-serif !important; }}
.stApp {{ color:{TEXTE}; }}
[data-testid="stMarkdownContainer"], [data-testid="stExpander"] summary,
[data-testid="stWidgetLabel"], .stRadio label, .stCheckbox label,
[data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"],
[data-testid="stThumbValue"] {{ color:{TEXTE}; }}
[data-testid="stCaptionContainer"] {{ color:{TEXTE3} !important; }}
[data-testid="stExpander"] details {{ border-color:{BORDURE} !important;
  border-radius:{RAYON_PETIT}px !important; }}

/* tableaux maison : sans quadrillage, séparateurs fins, lignes survolées */
.stMarkdown table {{ border-collapse:collapse; border:none !important; }}
.stMarkdown table tr, .stMarkdown table td, .stMarkdown table th {{
  border:none !important; background:transparent !important; }}
.stMarkdown table tr {{ border-bottom:0.5px solid {SEPARATEUR} !important; }}
.stMarkdown table tr:first-child {{ border-bottom:0.5px solid {NEUTRE} !important; }}
.stMarkdown table tr:not(:first-child):hover {{ background:{SURVOL} !important; }}
.stMarkdown table td {{ padding:5px 8px !important; }}

/* cartes : léger relief */
div[data-testid="stVerticalBlockBorderWrapper"] {{
  box-shadow:{"0 1px 0 rgba(255,255,255,0.02) inset, 0 8px 24px rgba(0,0,0,0.25)" if S["sombre"] else "0 1px 3px rgba(20,32,46,0.06)"}; }}

.stApp {{ background:{FOND}; }}
.block-container {{ padding-top:1.6rem; padding-bottom:2rem;
                    max-width:1450px; }}
#MainMenu, footer, header {{ visibility:hidden; }}

/* cartes bordées (Streamlit récent : bloc vertical avec bordure) */
[class*="st-key-carte_"] {{
  border:{TRAIT}px solid {BORDURE if not S["sombre"] else "rgba(255,255,255,0.14)"} !important;
  border-radius:{RAYON}px !important;
  {f"background:{CARTE}; box-shadow:0 1px 3px rgba(20,32,46,0.06);" if not S["sombre"] else ""} }}
/* cartes bordées (anciennes versions) */
div[data-testid="stVerticalBlockBorderWrapper"] {{
  background:{CARTE}; border:{TRAIT}px solid {BORDURE};
  border-radius:{RAYON}px; padding:2px 4px; }}

/* onglets : contrôle segmenté (pastilles) */
[role="tablist"] {{ display:inline-flex !important; width:fit-content !important;
  gap:4px !important; padding:4px !important; margin-bottom:10px;
  background:{CARTE} !important; border:{TRAIT}px solid {BORDURE} !important;
  border-radius:{RAYON}px !important; box-shadow:none !important; }}
[role="tablist"]::before, [role="tablist"]::after {{ display:none !important; }}
[data-testid="stTab"] {{ height:34px !important; padding:0 16px !important;
  border-radius:{RAYON_PETIT}px !important; border:none !important; background:transparent !important;
  color:{TEXTE3} !important; transition:background .15s, color .15s; }}
[data-testid="stTab"] p {{ font-size:13px !important; font-weight:500 !important; }}
[data-testid="stTab"]:hover {{ color:{TEXTE} !important; background:{SURVOL} !important; }}
[data-testid="stTab"][aria-selected="true"] {{ background:{rgba(BLEU, 0.16)} !important;
  color:{TEXTE} !important; box-shadow:inset 0 0 0 0.5px {rgba(BLEU, 0.5)}; }}
.react-aria-SelectionIndicator, [data-baseweb="tab-highlight"],
[data-baseweb="tab-border"] {{ display:none !important; }}

/* metrics */
div[data-testid="stMetric"] {{ background:{CARTE2}; border-radius:{RAYON_PETIT}px;
  padding:10px 14px; }}
div[data-testid="stMetricLabel"] p {{ font-size:11px !important;
  color:{TEXTE3} !important; }}
div[data-testid="stMetricValue"] {{ font-size:1.25rem !important;
  color:{TEXTE} !important; font-weight:500; }}
div[data-testid="stMetricDelta"] {{ font-size:11px !important; }}

/* champs de saisie */
input, textarea, div[data-baseweb="select"] > div {{
  background:{CARTE2} !important; border-color:{CHAMP} !important;
  color:{TEXTE} !important; font-size:12px !important; }}
label p {{ font-size:11px !important; color:{TEXTE2} !important; }}
[data-testid="stTextInputRootElement"], [data-testid="stNumberInputContainer"],
.stSelectbox [role="group"], div[data-baseweb="select"] > div {{
  border:1px solid {CHAMP} !important; border-radius:{RAYON_PETIT}px !important;
  background:{CARTE2} !important; }}
[data-testid="stTextInputRootElement"] input, .stSelectbox [role="group"] input {{
  background:transparent !important; border:none !important; }}
.stSelectbox [role="group"] button {{ background:transparent !important;
  color:{TEXTE2} !important; }}

/* assistant de pricing : discussion, zone de texte, progression */
[data-testid="stChatMessage"] {{ background:transparent !important;
  border-radius:{RAYON}px; padding:10px 12px !important; }}
[data-testid="stChatMessage"]:has([aria-label*="user" i]),
[data-testid="stChatMessage"][aria-label*="user" i] {{ background:{rgba(BLEU, .10)} !important; }}
[data-testid="stChatMessageAvatarCustom"] {{ background:{CARTE2} !important;
  border:1px solid {CHAMP} !important; }}
[data-testid="stChatMessageAvatarCustom"] * {{ color:{BLEU} !important; }}
input::placeholder, textarea::placeholder {{ color:{TEXTE3} !important; opacity:1 !important; }}
[data-testid="stChatInput"], [data-testid="stChatInput"] > div {{
  background:{CARTE2} !important; border-color:{CHAMP} !important;
  border-radius:{RAYON}px !important; }}
[data-testid="stChatInputTextArea"] {{ background:transparent !important;
  color:{TEXTE} !important; }}
[data-testid="stTextAreaRootElement"] {{ border:1px solid {CHAMP} !important;
  border-radius:{RAYON_PETIT}px !important; background:{CARTE2} !important; }}
[data-testid="stProgressBarTrack"], [data-testid="stProgress"] [role="progressbar"] > div {{
  background:{GRILLE} !important; }}
[data-testid="stNumberInputContainer"] button {{ background:transparent !important;
  color:{TEXTE2} !important; }}

/* pas d'assombrissement des éléments pendant un recalcul */
[data-stale="true"] {{ opacity:1 !important; transition:none !important; }}
.pense {{ color:{TEXTE2}; font-style:italic; }}
.pense i {{ animation:pense 1.2s infinite; font-style:normal; }}
.pense i:nth-child(2) {{ animation-delay:.2s; }}
.pense i:nth-child(3) {{ animation-delay:.4s; }}
@keyframes pense {{ 0%, 80%, 100% {{ opacity:.15; }} 40% {{ opacity:1; }} }}

/* bouton principal */
.stButton button {{ background:{BLEU}; color:{SUR_ACCENT}; border:none;
  border-radius:{RAYON_PETIT}px; font-size:13px; font-weight:500; width:100%; }}
.stButton button:hover {{ background:{BLEU2}; color:{SUR_ACCENT}; }}
.stButton button p {{ color:{SUR_ACCENT}; }}

/* sélecteur de style */
[data-testid="stButtonGroup"] {{ display:flex; justify-content:flex-end; }}
[data-testid="stButtonGroup"] button {{ background:{CARTE} !important;
  color:{TEXTE3} !important; border-color:{BORDURE} !important; min-height:32px; }}
[data-testid="stButtonGroup"] button p {{ font-size:12px !important; color:inherit !important; }}
[data-testid="stButtonGroup"] button:hover {{ color:{TEXTE} !important; }}
[data-testid="stButtonGroup"] button[aria-checked="true"] {{
  background:{rgba(BLEU, 0.16)} !important; color:{TEXTE} !important;
  border-color:{rgba(BLEU, 0.55)} !important; }}

/* éléments maison */
.hdr {{ display:flex; align-items:center; justify-content:space-between;
  flex-wrap:wrap; gap:10px; margin-bottom:14px; }}
.hdr-l {{ display:flex; align-items:center; gap:12px; }}
.hdr-ico {{ width:38px; height:38px; border-radius:{RAYON_PETIT}px; background:{ICONE};
  display:flex; align-items:center; justify-content:center; font-size:19px; }}
.hdr-t {{ color:{TEXTE}; font-size:20px; font-weight:500; margin:0;
  letter-spacing:-0.01em; line-height:1.2; }}
.hdr-s {{ color:{TEXTE3}; font-size:12px; margin:2px 0 0; }}
.pill {{ display:inline-flex; align-items:center; gap:6px; font-size:11px; white-space:nowrap;
  padding:4px 11px; border-radius:20px; }}
.pill-w {{ color:{"#c98a2b" if S["sombre"] else "#8a5a10"}; background:{rgba("#c98a2b", 0.14)}; }}
.pill-ok {{ color:{"#4fbf7a" if S["sombre"] else "#1c6b46"}; background:{rgba("#1baf7a", 0.14)}; }}
.pill-demo {{ color:{"#c98a2b" if S["sombre"] else "#8a5a10"}; background:{rgba("#c98a2b", 0.14)}; }}
.pill-ph {{ color:{TEXTE2}; background:{SURVOL}; }}
.pill-cl {{ color:{"#e07a4a" if S["sombre"] else "#a8481c"}; background:{rgba("#e07a4a", 0.14)}; }}
.srcbar {{ display:flex; gap:8px; flex-wrap:wrap; margin:2px 0 14px; }}
.tt {{ display:flex; align-items:center; gap:10px; margin:6px 2px 2px; }}
.tt-ico {{ font-size:16px; }}
.tt-t {{ color:{TEXTE}; font-size:14px; font-weight:500; margin:0;
  line-height:1.3; }}
.tt-s {{ color:{TEXTE3}; font-size:11px; margin:1px 0 0; }}
.gb-liste {{ display:flex; flex-direction:column; gap:12px; margin-top:6px; }}
.gb-e {{ display:flex; gap:12px; align-items:flex-start; }}
.gb-n {{ flex:none; width:26px; height:26px; border-radius:13px;
        background:{BLEU}; color:{SUR_ACCENT}; font-size:12px; font-weight:600;
        display:flex; align-items:center; justify-content:center; }}
.gb-t {{ color:{TEXTE}; font-size:13px; font-weight:600; margin:2px 0 1px; }}
.gb-d {{ color:{TEXTE2}; font-size:12.5px; line-height:1.45; margin:0; }}
.gb-d b {{ color:{TEXTE}; }}
.grp {{ color:{TEXTE3}; font-size:10px; letter-spacing:0.06em;
  text-transform:uppercase; margin:10px 0 2px; }}
.grp span {{ color:{TEXTE3}; text-transform:none; letter-spacing:0; }}
.big {{ color:{TEXTE}; font-size:38px; font-weight:500; line-height:1.1;
  font-variant-numeric:tabular-nums; }}
.sub {{ color:{TEXTE2}; font-size:13px; }}
.poi {{ background:{CARTE2}; border-radius:{RAYON_PETIT}px; padding:11px 14px; }}
.poi-n {{ color:{TEXTE}; font-size:18px; font-weight:500; }}
.poi-l {{ color:{TEXTE3}; font-size:10px; margin-top:4px; }}
</style>
"""


def tuile(cle, titre, sous_titre="", icone="▸", recit=None):
    """En-tête d'une fenêtre : le bandeau de récit (étape, pourquoi, à retenir)."""
    r = RECIT.get(recit or cle)
    if callable(r):
        r = r()
    if r:
        v = r[4] if len(r) > 4 else ""
        bandeau_recit(r[0], titre, r[1], r[2], r[3], sous_titre, "",
                      v() if callable(v) else v)
    else:
        st.markdown(
            f"""<div class="tt"><span class="tt-ico">{icone}</span>
            <div style="flex:1"><p class="tt-t">{titre}</p>
            <p class="tt-s">{sous_titre}</p></div>{BOUTON_PLEIN_ECRAN}</div>""",
            unsafe_allow_html=True)
    return True


_NB_CARTES = [0]


def carte(nom=None, **options):
    """Carte bordée, repérable par sa clé (st-key-carte_…) : le style maison ne
    s'applique qu'à elles, pas aux autres blocs (fragments, conteneurs à clé).

    Dans un fragment, donner un nom : la clé reste la même quand le fragment se
    relance seul (sinon le compteur avance, la carte est recréée et sort du
    plein écran)."""
    _NB_CARTES[0] += 1
    return st.container(border=True, key=f"carte_{nom or _NB_CARTES[0]}", **options)


# Fragment : un clic dans une fenêtre ne relance QUE cette fenêtre, pas les
# graphiques des quatre onglets (4 à 5 s par clic sinon).
FRAGMENT = getattr(st, "fragment", None) or (lambda f: f)


def cadre(nom=None):
    """Carte bordée qui s'étire à la hauteur de sa voisine dans une même rangée.

    height="stretch" n'existe qu'à partir de Streamlit 1.49 : repli sur une
    carte classique sinon.
    """
    try:
        return carte(nom, height="stretch")
    except (TypeError, Exception):
        return carte(nom)


HAUTEURS_MOBILE = []      # (clé du conteneur, hauteur sur téléphone), CSS en fin de page


def iframe_html(page, height, mobile=None):
    """HTML avec script dans un iframe : st.iframe (Streamlit récent), sinon
    components.html (déprécié, retiré des versions futures). `mobile` : hauteur
    sur téléphone, quand le contenu s'empile au lieu de se mettre côte à côte."""
    def afficher():
        if hasattr(st, "iframe"):
            st.iframe(page, height=height)
        else:
            components.html(page, height=height)
    if mobile and mobile != height:
        cle = f"ifr_{len(HAUTEURS_MOBILE)}"
        HAUTEURS_MOBILE.append((cle, mobile))
        with st.container(key=cle):
            afficher()
    else:
        afficher()


def css_hauteurs_mobile():
    if HAUTEURS_MOBILE:
        st.markdown("<style>@media (max-width: 700px) {" + "".join(
            f".st-key-{c} iframe, .st-key-{c} [data-testid='stElementContainer'] "
            f"{{ height:{h}px !important; flex:0 0 {h}px !important; }}" for c, h in HAUTEURS_MOBILE)
            + "}</style>", unsafe_allow_html=True)


# Fond réel des fenêtres : en design sombre à onglets, elles sont transparentes
FOND_FENETRE = CARTE if (MODE_SCENES or not S["sombre"]) else FOND


# ── Graphiques interactifs ───────────────────────────────────────────────────
# Tous les graphiques de l'appli passent par static/graphique.html : une page
# autonome (SVG et canvas, aucun appel réseau) qui dessine une description `spec`
# aux couleurs et aux polices du design choisi. Types : courbes, nuage, barres,
# histo, colonnes, parts.
@st.cache_data(show_spinner=False, max_entries=200)
def _page_graphique(nom_style, mode_scenes, fond, spec_json):
    modele = DOSSIER_STATIC / "graphique.html"
    if not modele.exists():
        return None
    remplir = {
        "__FOND__": fond, "__TEXTE__": TEXTE, "__TEXTE2__": TEXTE2, "__TEXTE3__": TEXTE3,
        "__BORD__": BORDURE, "__ACCENT__": BLEU, "__RECIT__": RECIT_ACCENT,
        "__SUR_RECIT__": SUR_ACCENT, "__SUR_ACCENT__": SUR_ACCENT,
        "__SORT__": "#ff7046" if S["sombre"] else "#d64034",
        "__ZOOM__": ECHELLE_WIDGETS, "__POLICE__": POLICE_WIDGETS,
        "__POLICE_TITRE__": ('"Fraunces", Georgia, serif' if mode_scenes
                             else f'{POLICE_WIDGETS}, "Segoe UI", system-ui, sans-serif'),
    }
    page = modele.read_text(encoding="utf-8").replace("<style>", "<style>\n" + POLICES_EMBARQUEES, 1)
    for k_, v_ in remplir.items():
        page = page.replace(k_, str(v_))
    return page.replace("__SPEC__", spec_json.replace("</", "<\\/"))


def graphique(spec, hauteur, fond=None):
    """Affiche un graphique interactif décrit par `spec` (voir static/graphique.html).
    `hauteur` en pixels au zoom 1 ; elle suit l'échelle du design. `fond` : couleur
    de fond, par défaut celle des fenêtres (à préciser hors d'une fenêtre)."""
    page = _page_graphique(NOM_STYLE, bool(MODE_SCENES), fond or FOND_FENETRE,
                           json.dumps(spec, ensure_ascii=False, separators=(",", ":")))
    if page is None:
        st.info("Graphique indisponible : il manque static/graphique.html.")
        return
    # sur téléphone, les graphiques à deux colonnes s'empilent : plus de hauteur
    empile = spec.get("type") in ("shapley", "compose") or spec.get("cote")
    mobile = round(hauteur * 1.9) if empile else None
    if spec.get("type") == "colonnes":
        mobile = hauteur + 70          # libellés inclinés sous les colonnes
    if spec.get("type") == "barres":
        # une colonne et pas de défilement interne : toutes les lignes doivent tenir
        mobile = max(hauteur, max(
            150 + sum(36 * len(g["lignes"]) + (34 if g.get("titre") else 0)
                      for g in v_["groupes"])
            for v_ in (spec.get("vues") or [spec])))
    iframe_html(page, round(hauteur * ECHELLE_WIDGETS), mobile=mobile)


def _hex(c):
    return mcolors.to_hex(c)


# ---------------------------------------------------------------------------
# 4. EN-TÊTE ET ÉTAPE 1 — LE MARCHÉ
# ---------------------------------------------------------------------------
def selecteur_style():
    """Boutons pour changer de design ; la valeur est relue au rechargement."""
    if hasattr(st, "segmented_control"):
        try:
            st.segmented_control("Design", STYLES_PROPOSES, key="style", default=STYLE_DEFAUT,
                                 required=True, label_visibility="collapsed")
        except TypeError:                       # Streamlit sans « required »
            st.segmented_control("Design", STYLES_PROPOSES, key="style", default=STYLE_DEFAUT,
                                 label_visibility="collapsed")
    else:
        st.radio("Design", STYLES_PROPOSES, key="style", horizontal=True,
                 label_visibility="collapsed")


def entete():
    g, d = st.columns([1, 1], vertical_alignment="center")
    with g:
        st.markdown(
            f"""<div class="hdr"><div class="hdr-l">
            <div class="hdr-ico">🏙️</div><div>
            <p class="hdr-t">L'anatomie du prix immobilier</p>
            <p class="hdr-s">Île-de-France · capstone IA-03 · CentraleSupélec</p>
            </div></div></div>""", unsafe_allow_html=True)
    with d:
        _, a, c = st.columns([0.5, 1.5, 0.7], vertical_alignment="center")
        with a, st.container(key="hdr_style"):
            selecteur_style()
        with c:
            st.toggle("Présentation", key="mode_presentation",
                      help="Masque le choix du design et les légendes grises ; "
                           "les flèches ← → du clavier changent d'onglet.")
    if st.session_state.get("mode_presentation"):
        st.markdown('<div id="mode-presentation"></div><style>'
                    '.st-key-hdr_style, '
                    '[data-testid="stCaptionContainer"] { display:none !important; }'
                    '</style>', unsafe_allow_html=True)


def question_projet():
    st.markdown('<div class="qp"><span class="qp-e">La question</span><span class="qp-t">'
                "Dans quelle mesure les caractéristiques d'un logement, sa localisation "
                "et son environnement socio-économique expliquent-ils son prix ?"
                "</span></div>", unsafe_allow_html=True)


DOSSIER_STATIC = Path(__file__).resolve().parent / "static"
TEXTES_ENTONNOIR = {
    1: "Une ligne DVF est un <b>local</b> dans une vente, pas une vente : un "
       "appartement, sa cave et son parking font trois lignes au même prix total.",
    2: "On écarte le <b>neuf (VEFA)</b> et les ventes hors marché libre : "
       "adjudications, échanges, terrains à bâtir.",
    3: "Le prix est celui de la vente entière : on ne garde que les ventes d'<b>un "
       "seul logement</b>. Sortent les ventes en bloc et celles sans logement "
       "(terrains, locaux, parkings seuls).",
    4: "Les <b>caves et parkings</b> ne sont pas perdus : ils deviennent une variable "
       "(nombre de dépendances), et leurs lignes sortent.",
    5: "Prix manquant ou surface de moins de <b>9 m²</b>, le minimum légal de décence.",
    6: "Coordonnées absentes ou aberrantes : reconstituées par la même rue, puis la "
       "section cadastrale. Seules quelques lignes impossibles à placer sortent.",
    7: "Prix au m² incohérent avec le <b>marché local</b> : z robuste du log prix/m² "
       "sous −3 ou au-dessus de +4,5, ou plus de 40 000 €/m².",
    8: "Un bien vendu deux fois dans l'année : on garde la <b>vente la plus "
       "récente</b>, pour qu'il ne soit pas à la fois en entraînement et en test.",
}
POINTS_ENTONNOIR_MAX = 100_000      # points affichés (échantillon aléatoire)


# Position des noms de départements (lon, lat) : à l'œil, pour éviter les
# chevauchements en petite couronne
POS_NOMS_DEPS = {"75": (2.345, 48.858), "92": (2.20, 48.83), "93": (2.48, 48.93),
                 "94": (2.48, 48.76), "95": (2.15, 49.09), "78": (1.83, 48.82),
                 "91": (2.25, 48.50), "77": (2.98, 48.62)}


def departements_idf():
    """Contours simplifiés des 8 départements (IGN Admin Express, Licence ouverte),
    avec la position de leur nom."""
    f = DOSSIER_STATIC / "departements_idf.geojson"
    if not f.exists():
        return {"type": "FeatureCollection", "features": []}
    g = json.loads(f.read_text(encoding="utf-8"))
    for x in g["features"]:
        x["properties"]["etiquette"] = list(POS_NOMS_DEPS.get(x["properties"]["code"],
                                                               (2.35, 48.85)))
    return g


# ── Carte du récit (1.1) : l'entonnoir, puis le relief des prix ─────────────
RAYON_ALVEOLE_M = 450      # rayon des alvéoles hexagonales du relief (m)
MIN_VENTES_ALVEOLE = 8     # une alvéole avec moins de ventes n'est pas dessinée
_KX, _KY = 111_320 * np.cos(np.radians(48.8)), 110_540   # mètres par degré en Île-de-France
# Rampes de prix à luminosité monotone : le prix élevé est clair sur fond sombre,
# foncé sur fond clair, pour ressortir du fond dans les deux cas.
RAMPE_PRIX = {True: ["#34409f", "#6a43b8", "#b9409a", "#ef6a63", "#ffae4f", "#ffe6a0"],
              False: ["#f3dc94", "#f2a550", "#e2625c", "#aa388d", "#5e3299", "#271d63"]}
# Repères écrits au sommet du relief (nom et prix médian de la commune), par ordre
# de priorité : quand deux étiquettes se chevauchent, la première l'emporte.
REPERES_RELIEF = ["Paris 7e Arrondissement", "Versailles", "Vincennes", "Saint-Denis",
                  "Neuilly-sur-Seine", "Créteil", "Massy", "Cergy", "Meaux", "Melun",
                  "Évry-Courcouronnes", "Saint-Germain-en-Laye", "Serris", "Paris 19e Arrondissement",
                  "Boulogne-Billancourt", "Montreuil", "Mantes-la-Jolie", "Fontainebleau",
                  "Argenteuil", "Nanterre"]
# Position des noms des cours d'eau (Natural Earth 1:10m, domaine public)
NOMS_COURS_EAU = [{"nom": "Seine", "pos": [1.80, 48.945]}, {"nom": "Marne", "pos": [3.12, 48.995]},
                  {"nom": "Seine", "pos": [3.33, 48.415]}]


def _alveole(lon, lat):
    """Coordonnées (q, r) de l'alvéole hexagonale « pointe en haut » contenant le point."""
    x, y = np.asarray(lon, float) * _KX, np.asarray(lat, float) * _KY
    q = (np.sqrt(3) / 3 * x - y / 3) / RAYON_ALVEOLE_M
    r = (2 / 3 * y) / RAYON_ALVEOLE_M
    s = -q - r
    rq, rr, rs = np.round(q), np.round(r), np.round(s)
    dq, dr, ds = np.abs(rq - q), np.abs(rr - r), np.abs(rs - s)
    m1 = (dq > dr) & (dq > ds)
    m2 = ~m1 & (dr > ds)
    rq = np.where(m1, -rr - rs, rq)
    rr = np.where(m2, -rq - rs, rr)
    return rq.astype(int), rr.astype(int)


@st.cache_data(show_spinner=False)
def donnees_relief():
    """Ventes regroupées par alvéoles hexagonales : prix médian au m², nombre de
    ventes et commune la plus représentée ; et le prix médian par département."""
    t = lire_sql("SELECT latitude, longitude, prix_m2, code_departement, code_commune "
                 "FROM transactions")
    if t.empty:
        return None, None
    t["q"], t["r"] = _alveole(t.longitude, t.latitude)
    g = (t.groupby(["q", "r"])
          .agg(prix=("prix_m2", "median"), n=("prix_m2", "size"),
               commune=("code_commune", lambda s: s.mode().iat[0])).reset_index())
    g = g[g.n >= MIN_VENTES_ALVEOLE].copy()
    g["longitude"] = RAYON_ALVEOLE_M * np.sqrt(3) * (g.q + g.r / 2) / _KX
    g["latitude"] = RAYON_ALVEOLE_M * 1.5 * g.r / _KY
    g["commune"] = g.commune.astype(str)
    dep = (t.assign(d=t.code_departement.astype(str).str.zfill(2))
            .groupby("d").prix_m2.median().to_dict())
    return g, dep


def _melange(c1, c2, part):
    """Couleur intermédiaire entre c1 et c2 (part de c2)."""
    a, b = np.array(mcolors.to_rgb(c1)), np.array(mcolors.to_rgb(c2))
    return mcolors.to_hex(a + (b - a) * part)


def _rvb(c, alpha=None):
    v = [int(round(x * 255)) for x in mcolors.to_rgb(c)]
    return v if alpha is None else v + [alpha]


@st.cache_data(show_spinner="Préparation de la carte…")
def page_carte_recit(nom_style):
    """Page HTML autonome de la carte du récit (deck.gl embarqué, aucun appel
    réseau) : l'entonnoir DVF étape par étape, puis les ventes retenues en relief.

    Renvoie (page, points affichés, points au total, rapport Paris / Seine-et-Marne,
    nombre d'alvéoles), ou None s'il manque un fichier ou une table.
    """
    pts = lire_sql("SELECT longitude, latitude, etape_sortie FROM entonnoir_points")
    et = lire_table("entonnoir")
    modele = DOSSIER_STATIC / "carte_recit.html"
    lib = DOSSIER_STATIC / "deckgl-9.0.38.min.js"
    g, dep = donnees_relief()
    if pts.empty or et.empty or g is None or not modele.exists() or not lib.exists():
        return None
    sombre = bool(S["sombre"])
    et = et.sort_values("ordre")
    frac = min(1.0, POINTS_ENTONNOIR_MAX / len(pts))
    e = pts.sample(frac=frac, random_state=0) if frac < 1 else pts
    plat = np.column_stack([e.longitude.round(4), e.latitude.round(4),
                            e.etape_sortie]).ravel()
    points = "[" + ",".join(f"{v:.4f}".rstrip("0").rstrip(".") for v in plat) + "]"
    etapes = [{"nom": r.etape, "lignes": int(r.lignes),
               "texte": TEXTES_ENTONNOIR.get(int(r.ordre), "")} for r in et.itertuples()]

    # Relief : une alvéole = une colonne. Hauteur proportionnelle au prix médian
    # (depuis zéro, plafonnée au centile 99,5) ; couleur sur une échelle logarithmique,
    # pour distinguer aussi les prix de la grande couronne.
    bas, haut = (float(v) for v in np.quantile(g.prix, [0.01, 0.995]))
    rampe = mcolors.LinearSegmentedColormap.from_list("prix", RAMPE_PRIX[sombre])
    part = lambda p: np.log(np.clip(p, bas, haut) / bas) / np.log(haut / bas)
    rvb = (rampe(part(g.prix.values))[:, :3] * 255).round().astype(int)
    # éloignement de Notre-Dame, de 0 à 1 : ordre de levée des alvéoles
    loin = np.hypot((g.longitude - 2.3499) * _KX, (g.latitude - 48.8530) * _KY)
    loin = (loin / loin.max()).round(3)
    com = lire_sql("SELECT code_commune, nom_commune, lat, lon, prix_median_m2 FROM communes")
    com["code_commune"] = com.code_commune.astype(str)
    court = lambda nom: str(nom).replace(" Arrondissement", "")
    noms = sorted(set(g.commune))
    rang = {c: i for i, c in enumerate(noms)}
    nom_de = dict(zip(com.code_commune, com.nom_commune))
    alveoles = [[round(float(lo), 4), round(float(la), 4), int(round(p)), int(n_),
                 int(c[0]), int(c[1]), int(c[2]), float(d), rang[k_]]
                for lo, la, p, n_, c, d, k_ in zip(g.longitude, g.latitude, g.prix, g.n, rvb,
                                                   loin, g.commune)]
    # Repères : au sommet de l'alvéole qui contient le centre de la commune
    prix_alv = {(int(a), int(b)): (float(lo), float(la), float(p))
                for a, b, lo, la, p in zip(g.q, g.r, g.longitude, g.latitude, g.prix)}
    reperes = []
    for nom in REPERES_RELIEF:
        c = com[com.nom_commune == nom].dropna(subset=["lat", "lon", "prix_median_m2"])
        if c.empty:
            continue
        c = c.iloc[0]
        q_, r_ = _alveole([c.lon], [c.lat])
        a = prix_alv.get((int(q_[0]), int(r_[0])))
        if a is None:
            continue
        reperes.append({"n": court(nom), "p": f"{milliers(round(c.prix_median_m2, -2))} €",
                        "pos": [round(a[0], 4), round(a[1], 4)], "prix": round(a[2])})
    noms_deps = {x["properties"]["code"]: x["properties"]["nom"]
                 for x in departements_idf()["features"]}
    classement = [{"nom": noms_deps.get(d, d), "v": float(v),
                   "c": mcolors.to_hex(rampe(float(part(v))))}
                  for d, v in sorted(dep.items(), key=lambda x: -x[1])]
    rapport = float(dep.get("75", np.nan) / dep.get("77", np.nan))
    graduations = [[round(float(part(v)), 4), f"{milliers(v)} €"]
                   for v in (3000, 6000) if bas * 1.4 < v < haut * 0.7]
    graduations = ([[0, f"{milliers(round(bas, -2))} €"]] + graduations
                   + [[1, f"{milliers(round(haut, -2))} €"]])
    relief = {
        "nom": "Le relief des prix",
        "texte": f"Les ventes retenues, regroupées par <b>alvéoles de "
                 f"{round(RAYON_ALVEOLE_M * np.sqrt(3), -2):.0f} m</b> : la hauteur et la "
                 f"couleur donnent le prix médian au m².",
        "rapport": virgule(rapport, 1), "plafond": round(haut),
        "graduations": graduations, "classement": classement,
        "silhouette": [[h, mcolors.to_hex(rampe(x))] for h, x in
                       zip((24, 38, 56, 100, 70, 44, 30), (0.1, 0.3, 0.55, 1.0, 0.72, 0.4, 0.2))],
    }
    eau = DOSSIER_STATIC / "cours_eau_idf.geojson"
    cours = (json.loads(eau.read_text(encoding="utf-8")) if eau.exists()
             else {"type": "FeatureCollection", "features": []})
    cours["noms"] = NOMS_COURS_EAU if cours["features"] else []
    garde = [52, 98, 255, 36] if sombre else [38, 92, 150, 110]
    sort = [255, 80, 34, 74] if sombre else [214, 64, 52, 200]
    bord_scene = _melange(FOND, "#000000", 0.35) if sombre else FOND
    couleurs = {
        "garde": garde, "sort": sort, "voile": ",".join(str(v) for v in _rvb(bord_scene)),
        "plaque": _rvb(BLEU2, 13) if sombre else _rvb(CARTE, 235),
        "trait": _rvb(TEXTE3, 95) if sombre else _rvb(TEXTE3, 120),
        "paris": _rvb(RECIT_ACCENT, 230),
        "eau": [84, 142, 222, 165] if sombre else [108, 160, 215, 235],
        "survol": [255, 255, 255, 90] if sombre else [16, 26, 43, 70],
        "sol": 26 if sombre else 60, "rayon": 1.0 if sombre else 0.85,
        "rayonSort": 1.25 if sombre else 1.45,
    }
    remplir = {
        "__FOND__": FOND, "__TEXTE__": TEXTE, "__TEXTE2__": TEXTE2, "__TEXTE3__": TEXTE3,
        "__BORD__": BORDURE, "__RECIT__": RECIT_ACCENT, "__SUR_RECIT__": SUR_ACCENT,
        "__GARDE__": "#6f9dff" if sombre else "rgb({},{},{})".format(*garde[:3]),
        "__SORT__": "#ff7046" if sombre else "rgb({},{},{})".format(*sort[:3]),
        "__VOILE__": couleurs["voile"],
        "__HALO__": CARTE2 if sombre else CARTE, "__BORD_SCENE__": bord_scene,
        "__EAU_TEXTE__": "#6f9fdc" if sombre else "#4f86c6",
        "__ZOOM__": ECHELLE_WIDGETS,
        "__POLICE__": POLICE_WIDGETS,
        "__POLICE_TITRE__": ('"Fraunces", Georgia, serif' if MODE_SCENES
                             else f'{POLICE_WIDGETS}, "Segoe UI", system-ui, sans-serif'),
        "__DEGRADE_CSS__": "linear-gradient(90deg, " + ", ".join(
            mcolors.to_hex(rampe(float(x))) for x in np.linspace(0, 1, 9)) + ")",
        "__RAYON__": RAYON_ALVEOLE_M,
        "__ETAPES__": json.dumps(etapes, ensure_ascii=False),
        "__POINTS__": points,
        "__ALVEOLES__": json.dumps(alveoles, separators=(",", ":")),
        "__COMMUNES__": json.dumps([court(nom_de.get(c, "")) for c in noms], ensure_ascii=False,
                                   separators=(",", ":")),
        "__REPERES__": json.dumps(reperes, ensure_ascii=False),
        "__RELIEF__": json.dumps(relief, ensure_ascii=False),
        "__COULEURS__": json.dumps(couleurs),
        "__SOMBRE__": "true" if sombre else "false",
        "__DEPARTEMENTS__": json.dumps(departements_idf(), ensure_ascii=False,
                                       separators=(",", ":")),
        "__EAU__": json.dumps(cours, ensure_ascii=False, separators=(",", ":")),
    }
    page = modele.read_text(encoding="utf-8")
    page = page.replace("<style>", "<style>\n" + POLICES_EMBARQUEES, 1)
    for k_, v_ in remplir.items():
        page = page.replace(k_, str(v_))
    # bibliothèque en dernier (elle ne doit pas être touchée par les remplacements)
    page = page.replace("/*__DECK_JS__*/",
                        lib.read_text(encoding="utf-8").replace("</script", "<\\/script"))
    return page, len(e), len(pts), rapport, len(g)


def section_carte_recit():
    """1.1 — une seule carte : nettoyer DVF, puis regarder ce qui reste."""
    with carte("carte_recit"):
        et = lire_table("entonnoir")
        if et.empty or "lignes" not in et:
            st.info(MSG_BASE_ABSENTE)
            return
        et = et.sort_values("ordre")
        brut, garde = int(et.lignes.iloc[0]), int(et.lignes.iloc[-1])
        res = page_carte_recit(NOM_STYLE)
        bandeau_recit(
            "1.1 · Nettoyer, puis observer",
            f"De {milliers(brut)} lignes au relief des prix",
            "<b>Pourquoi ?</b> Une ligne DVF est un local dans une vente, pas une vente : "
            "le prix n'est attribuable que si la vente porte sur un seul logement. Sept "
            "règles plus tard, les ventes retenues dessinent le marché.",
            pct(garde / brut, d=1),
            f"des lignes gardées, soit {milliers(garde)} ventes."
            + (f" À l'arrivée, le m² vaut {virgule(res[3], 1)} fois plus cher à Paris "
               f"qu'en Seine-et-Marne." if res else ""),
            "chaque point est une ligne brute DVF · → pour avancer, ou clic sur la frise · "
            "au relief, glisser pour tourner")
        if res is None:
            st.info("Carte animée indisponible : il faut  static/carte_recit.html, "
                    "static/deckgl-9.0.38.min.js  et la table des points — appli fermée, "
                    "lance  python pipeline/charger_dvf.py --points-seuls  (1 min).")
            return
        page, n_aff, n_tot, _, n_alv = res
        iframe_html(page, round(600 * (1.06 if MODE_SCENES else 1)), mobile=760)
        annexe_regles()
        st.caption(f"{milliers(n_aff)} points tirés au hasard parmi les "
                   f"{milliers(n_tot)} lignes géolocalisées ; les compteurs portent "
                   f"sur toutes les lignes. Relief : {milliers(n_alv)} alvéoles d'au moins "
                   f"{MIN_VENTES_ALVEOLE} ventes, hauteur proportionnelle au prix médian "
                   f"(plafonnée au centile 99,5), couleur en échelle logarithmique. "
                   f"Contours IGN, cours d'eau Natural Earth.")


def milliers(x):
    """12345 -> « 12 345 » (espace fine insécable)."""
    return f"{x:,.0f}".replace(",", "\u202f")


def virgule(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


@st.cache_data(show_spinner=False)
def courbes_apprentissage():
    """Courbes d'apprentissage des modèles ABC, lues dans les modèles sauvegardés.

    Avec early_stopping, scikit-learn garde la perte (moitié de l'erreur
    quadratique, sur le log du prix au m²) après chaque arbre, sur l'échantillon
    d'entraînement et sur les 10 % mis de côté pour le contrôle. L'indice 0 est
    le point de départ (prédiction constante) : R² = 1 - perte / perte de départ.
    """
    sortie = {}
    for type_bien in TYPES:
        f = DOSSIER_MODELES / f"{type_bien.lower()}_ABC.joblib"
        if not f.exists():
            return None
        d = joblib.load(f)
        m = d["modele"]
        tr = np.asarray(getattr(m, "train_score_", []), dtype=float)
        va = np.asarray(getattr(m, "validation_score_", []), dtype=float)
        if len(tr) < 2 or len(va) < 2:
            return None
        sortie[type_bien] = {
            "r2_train": 1 - tr / tr[0], "r2_val": 1 - va / va[0],
            "n_arbres": int(m.n_iter_), "n_variables": len(d["colonnes"]),
            "feuilles": m.max_leaf_nodes, "pas": m.learning_rate,
            "min_feuille": m.min_samples_leaf, "l2": m.l2_regularization,
            "patience": m.n_iter_no_change, "max_iter": m.max_iter,
            "part_val": m.validation_fraction}
    return sortie


@FRAGMENT
def section_moteur_gb():
    with carte("moteur_gb"):
        if not tuile("moteur_gb", "Le moteur — gradient boosting",
                     "HistGradientBoostingRegressor (scikit-learn) · un modèle par "
                     "type de bien", "⟲"):
            return
        courbes = courbes_apprentissage()
        meta = lire_table("modeles_meta")
        if courbes is None or meta.empty:
            st.info(MSG_MODELES_ABSENTS); return
        type_bien = st.radio("Type de bien", TYPES, horizontal=True,
                             label_visibility="collapsed", key="gb_type")
        c = courbes[type_bien]
        mt = meta[meta.type == type_bien].iloc[0]
        prix_depart = float(np.exp(mt.base_log_prix_m2))
        n_val = round(mt.n_entrainement * c["part_val"])
        r2v, r2t = c["r2_val"][-1], c["r2_train"][-1]

        g, d = st.columns([1, 1.35], gap="large")
        with g:
            etapes = [
                ("Départ",
                 f"chaque bien vaut le prix moyen : "
                 f"<b>{milliers(round(prix_depart, -1))} €/m²</b>. R² = 0."),
                ("Arbre 1",
                 f"il apprend l'erreur de chaque vente à partir des "
                 f"<b>{c['n_variables']} variables</b>, en {c['feuilles']} "
                 f"groupes au plus. On n'ajoute que <b>{c['pas']:.0%}</b> de sa "
                 f"correction.".replace("%", " %")),
                ("Arbres 2 à " + f"{c['n_arbres']:,}".replace(",", " "),
                 "chacun corrige ce qui reste de l'erreur. Les petits pas "
                 "évitent qu'un arbre isolé apprenne le bruit."),
                ("Arrêt",
                 f"{c['part_val']:.0%} des ventes d'entraînement "
                 f"(≈ {milliers(n_val)}) servent de contrôle. Le modèle s'arrête "
                 f"quand {c['patience']} arbres de suite ne l'améliorent plus."
                 .replace("%", " %")),
                ("Résultat",
                 f"R² <b>{virgule(r2t)}</b> sur les ventes apprises, "
                 f"<b>{virgule(r2v)}</b> sur les ventes de contrôle. L'écart "
                 f"mesure le surapprentissage."),
            ]
            html_etapes = "".join(
                f'<div class="gb-e"><span class="gb-n">{i}</span>'
                f'<div><p class="gb-t">{t}</p><p class="gb-d">{txt}</p></div></div>'
                for i, (t, txt) in enumerate(etapes, 1))
            st.markdown(f'<div class="gb-liste">{html_etapes}</div>',
                        unsafe_allow_html=True)
        with d:
            i95 = int(np.argmax(c["r2_val"] >= 0.95 * r2v))
            n_a = len(c["r2_val"])
            pas_x = next((p for p in (50, 100, 200, 250, 500, 1000, 2000) if n_a / p <= 7), 5000)
            graphique({
                "type": "courbes",
                "series": [{"nom": "ventes apprises (entraînement)", "court": "apprises",
                            "c": _melange(TEXTE3, TEXTE, 0.3) if S["sombre"]
                                 else _melange(TEXTE3, FOND, 0.35),
                            "y": [round(float(v), 4) for v in c["r2_train"]]},
                           {"nom": f"ventes de contrôle ({pct(c['part_val'])})",
                            "court": "contrôle", "c": BLEU if S["sombre"] else "#2a78d6",
                            "y": [round(float(v), 4) for v in c["r2_val"]]}],
                "ymin": 0, "ymax": 1, "ty": [0, 0.2, 0.4, 0.6, 0.8, 1],
                "tx": list(range(0, n_a, pas_x)),
                "xlabel": "nombre d'arbres", "ylabel": "R² (log du prix au m²)",
                "arret": f"arrêt : {c['n_arbres']} arbres",
                "ecart": ["écart = surapprentissage", f"{virgule(r2t - r2v)} point de R²"],
                "point": {"x": i95, "y": round(float(c["r2_val"][i95]), 4), "serie": 1,
                          "texte": ["95 % du R² final", f"dès {i95} arbres"]},
            }, 400)
        st.caption(
            f"Modèle A + B + C · {milliers(int(mt.n_entrainement))} ventes d'entraînement, "
            f"{milliers(int(mt.n_test))} de test · cible : log du prix au m².")


@FRAGMENT
def section_regression():
    with carte("regression"):
        if not tuile("regression", "Prédit contre réel",
                     "3 modèles, un bloc de variables ajouté à chaque fois · prix "
                     "au m² réel contre prédit, 2 000 ventes jamais vues", "◈"):
            return
        preds = lire_table("predictions_test")
        r2 = lire_table("modeles_r2")
        if preds.empty or r2.empty:
            st.info(MSG_MODELES_ABSENTS); return
        type_bien = st.radio("Type de bien", TYPES, horizontal=True,
                             label_visibility="collapsed", key="reg_type")
        preds = preds[preds.type == type_bien]
        # prix au m² (mesure commune à toute l'appli) ; repli sur le prix total
        # si predictions_test date d'avant l'ajout des colonnes au m²
        au_m2 = "log_prix_m2_obs" in preds.columns
        if au_m2:
            obs, pred = preds.log_prix_m2_obs, preds.log_prix_m2_pred
            r2 = r2[r2.type == type_bien].set_index("sous_ensemble")["r2_prix_m2"]
            unite, reperes_k = "k€/m²", (1, 2, 3, 5, 8, 10, 15, 20)
        else:
            st.warning("Nuages au prix total : relance  python pipeline/entrainer.py "
                       "--predictions-seules  (1 min) pour passer au prix au m².")
            obs, pred = preds.log_prix_obs, preds.log_prix_pred
            r2 = r2[r2.type == type_bien].set_index("sous_ensemble")["r2_prix"]
            unite, reperes_k = "k€", (50, 100, 200, 500, 1000, 2000, 5000)
        preds = preds.assign(_obs=obs, _pred=pred)
        etapes = [("A", "A · physique"), ("AB", "A + B · + localisation"),
                  ("ABC", "A + B + C · + socio-éco")]
        bornes = np.exp(np.percentile(preds._obs, [0.5, 99.5]))
        gains = {"A": "", "AB": f"+{virgule(r2['AB'] - r2['A'])} de R² avec la localisation",
                 "ABC": f"+{virgule(r2['ABC'] - r2['AB'])} de R² avec le socio-économique"}
        plans = []
        for sous, titre in etapes:
            p = preds[preds.sous_ensemble == sous]
            dans_bande = float((np.abs(p._pred - p._obs) <= np.log(1.2)).mean())
            plans.append({"nom": titre.split(" · ")[0], "titre": titre, "sous": gains[sous],
                          "y": [round(float(v)) for v in np.exp(p._pred.values)],
                          "chiffres": [round(float(r2[sous]), 3), round(dans_bande * 100)]})
        base = preds[preds.sous_ensemble == etapes[0][0]]
        graphique({
            "type": "nuage", "cote": True, "log": True, "plans": plans,
            "x": [round(float(v)) for v in np.exp(base._obs.values)],
            "chiffres": [{"nom": "R² sur des ventes jamais vues", "d": 2},
                         {"nom": "des ventes à ±20 % du prix réel", "d": 0, "suffixe": " %"}],
            "dom": [float(bornes[0]), float(bornes[1])],
            "ticks": [v * 1000 for v in reperes_k if bornes[0] <= v * 1000 <= bornes[1]],
            "div": 1000, "dec": 1 if au_m2 else 0, "unite": unite, "nx": "réel", "ny": "prédit",
            "xlabel": f"prix réel ({unite})", "ylabel": f"prix prédit ({unite})",
            "bande": 1.2, "bande_nom": "±20 %", "diag": "prédiction parfaite",
            "rampe": [[round(255 * v) for v in DEGRADE_POINTS(1 - t)[:3]]
                      for t in np.linspace(0, 1, 5)],
            "infos": ([f"{n_} · {s_:.0f} m²" for n_, s_ in zip(base.nom_commune, base.surface)]
                      if "nom_commune" in base.columns else None),
        }, 470)

        st.caption(
            "→ pour ajouter un bloc de variables : les points glissent vers la diagonale. "
            "R² sur 20 % de ventes jamais vues · bande grise : ±20 %. Les gains "
            "dépendent de l'ordre A → B → C : la part juste de chaque bloc est en 1.4.")


@FRAGMENT
def section_importance():
    with carte("importance"):
        if not tuile("importance", "Importance des variables",
                     "permutation · classement général, ou bloc par bloc", "▤"):
            return
        imp = lire_table("importance_variables")
        if imp.empty:
            st.info(MSG_MODELES_ABSENTS); return
        type_bien = st.radio("Type de bien", TYPES, horizontal=True,
                             label_visibility="collapsed", key="imp_type")
        imp = imp[imp.type == type_bien]
        ligne = lambda l_, v_, c_, rang=None: {
            "nom": l_, "v": float(v_), "txt": virgule(v_, 3), "c": c_, "rang": rang,
            "bulle": [["perte de R² quand on mélange la variable", virgule(v_, 4)]]}
        tete_ = imp.nlargest(10, "perte_r2")
        groupes = []
        for bloc in "ABC":
            sous = imp[imp.bloc == bloc].nlargest(6, "perte_r2")
            n_b = len(sous)
            groupes.append({
                "titre": LIBELLES_BLOCS[bloc], "c": COULEURS_BLOCS[bloc],
                "lignes": [ligne(l_, v_, melange(COULEURS_BLOCS[bloc], FOND_FENETRE,
                                                 0.55 * i / max(n_b - 1, 1)))
                           for i, (l_, v_) in enumerate(zip(sous.libelle, sous.perte_r2))]})
        graphique({"type": "barres", "vues": [
            {"nom": "Classement général", "libelle": 250, "valeur": 52,
             "legende": [{"nom": LIBELLES_BLOCS[b_], "c": COULEURS_BLOCS[b_]} for b_ in "ABC"],
             "groupes": [{"c": BLEU, "lignes": [
                 dict(ligne(l_, v_, COULEURS_BLOCS[b_], i + 1), fort=i == 0)
                 for i, (l_, v_, b_) in enumerate(zip(tete_.libelle, tete_.perte_r2, tete_.bloc))]}],
             "xlabel": "perte de R² quand on mélange la variable · même échelle pour toutes"},
            {"nom": "Bloc par bloc", "colonnes": 3, "par_groupe": True, "groupes": groupes,
             "libelle": 178, "valeur": 46,
             "xlabel": "perte de R² · échelle propre à chaque bloc"}]}, 372)
        st.caption(
            "Des variables corrélées se remplacent en partie : la perte se lit comme un "
            "classement, pas comme une mesure exacte.")


# ── Types de territoire (1.6) ────────────────────────────────────────────────
# Couleurs des six types, dans l'ordre du centre vers la périphérie. La luminosité
# est monotone (du clair au foncé sur fond sombre, l'inverse sur fond clair) : deux
# types voisins se distinguent par la teinte ET par la clarté.
COULEURS_TERRITOIRES = {True: ["#ffe08a", "#ffa64d", "#ee6078", "#b058cc", "#4a60cf", "#30497f"],
                        False: ["#dba424", "#e8742e", "#cf4268", "#96389a", "#523d9c", "#252e68"]}
LARGEUR_CARTE_SVG = 1000
# Les deux communes de la troisième étape : même type, prix très différents
COMMUNES_ECHAPPE = ["75120", "93066"]          # Paris 20e, Saint-Denis


def _code5(v):
    return str(int(v)).zfill(5)


@st.cache_data(show_spinner=False)
def contours_communes():
    """Contours des communes d'Île-de-France, projetés dans un dessin SVG de
    1000 px de large : ({code: (nom, chemin)}, départements, cours d'eau, projection,
    viewBox). None si le fichier des contours manque."""
    f = DOSSIER_STATIC / "communes_idf.geojson"
    if not f.exists():
        return None
    lon0, lat0 = 1.435, 49.25
    ech = LARGEUR_CARTE_SVG / ((3.565 - lon0) * _KX)

    def xy(p):
        return (p[0] - lon0) * _KX * ech, (lat0 - p[1]) * _KY * ech

    def chemin(lignes, fermer=True):
        return "".join("M" + "L".join(f"{x:.1f},{y:.1f}" for x, y in map(xy, l))
                       + ("Z" if fermer else "") for l in lignes)

    def anneaux(geo):
        polys = geo["coordinates"] if geo["type"] == "MultiPolygon" else [geo["coordinates"]]
        return [a for p in polys for a in p]

    communes = {}
    for ft in json.loads(f.read_text(encoding="utf-8"))["features"]:
        an = anneaux(ft["geometry"])
        cx, cy = np.mean([xy(p) for p in max(an, key=len)], axis=0)
        communes[ft["properties"]["code"]] = (ft["properties"]["nom"], chemin(an),
                                              round(float(cx), 1), round(float(cy), 1))
    deps = [chemin(anneaux(ft["geometry"])) for ft in departements_idf()["features"]]
    eau_f = DOSSIER_STATIC / "cours_eau_idf.geojson"
    eau = ([chemin(ft["geometry"]["coordinates"], fermer=False)
            for ft in json.loads(eau_f.read_text(encoding="utf-8"))["features"]]
           if eau_f.exists() else [])
    hauteur = (lat0 - 48.115) * _KY * ech
    return communes, deps, eau, f"0 0 {LARGEUR_CARTE_SVG} {hauteur:.0f}"


VARIABLES_KMEANS = ["niveau de vie", "éloignement du métro", "éloignement du train",
                    "lignes à 800 m", "densité", "part de maisons", "logement social",
                    "bâti d'avant 1945"]


@st.cache_data(show_spinner=False)
def plan_kmeans():
    """Les communes classées, projetées sur les deux premiers axes d'une ACP des
    huit variables du K-means (mêmes variables centrées-réduites que
    pipeline/segmenter.py). Renvoie ({code: (axe 1, axe 2)}, parts de variance,
    variables qui tirent chaque axe), ou None si la table manque."""
    t = lire_sql("SELECT code_commune, niveau_vie, dist_metro, dist_train, nb_lignes_800m, "
                 "densite_hab, tx_maison, tx_log_soc, tx_bati_av45 FROM transactions_enrichies")
    seg = lire_sql("SELECT code_commune FROM segments_communes")
    if t.empty or seg.empty:
        return None
    g = t.groupby("code_commune")
    c = g.median(numeric_only=True)
    c["nb_lignes_800m"] = g.nb_lignes_800m.mean()
    c = c[c.index.isin(seg.code_commune)].dropna()
    if len(c) < 10:
        return None
    X = np.column_stack([c.niveau_vie, np.log(c.dist_metro.clip(lower=50)),
                         np.log(c.dist_train.clip(lower=50)), c.nb_lignes_800m,
                         np.log1p(c.densite_hab), c.tx_maison, c.tx_log_soc, c.tx_bati_av45])
    Z = (X - X.mean(0)) / X.std(0)
    _, s, vt = np.linalg.svd(Z, full_matrices=False)
    # sens des axes : la densité vers la droite, le niveau de vie vers le haut
    vt = vt[:2] * np.array([[np.sign(vt[0, 4]) or 1], [np.sign(vt[1, 0]) or 1]])
    coords = Z @ vt.T
    parts = (s ** 2 / (s ** 2).sum())[:2]
    tirent = []
    for axe in vt:
        ordre = np.argsort(axe)
        tirent.append(([VARIABLES_KMEANS[i] for i in ordre[::-1][:2]],
                       [VARIABLES_KMEANS[i] for i in ordre[:2]]))
    return ({_code5(k): (round(float(a), 3), round(float(b), 3))
             for k, (a, b) in zip(c.index, coords)}, [float(v) for v in parts], tirent)


@st.cache_data(show_spinner=False)
def page_territoires(nom_style, cible=None, bien=None):
    """Visuel interactif de la fenêtre 1.6 (HTML autonome, SVG) : la carte des
    communes par type de territoire, puis les prix dévoilés type par type.

    cible : code de la commune à mettre en avant (fenêtre 2.1), le visuel s'ouvre
    alors sur les prix. None s'il manque une table ou un fichier.
    bien : code de la commune du bien estimé (fenêtre 2.2) : visuel complet,
    en deux étapes (son type, son prix), la commune suivie à chaque étape.
    """
    modele = DOSSIER_STATIC / "widget_territoires.html"
    geo = contours_communes()
    seg = lire_sql("SELECT code_commune, segment FROM segments_communes")
    com = lire_sql("SELECT code_commune, nom_commune, prix_median_m2, revenu_median, "
                   "nb_ventes FROM communes")
    profil = lire_table("segments")
    meta = lire_table("segments_meta")
    if geo is None or seg.empty or profil.empty or meta.empty or not modele.exists():
        return None
    contours, deps, eau, viewbox = geo
    sombre = bool(S["sombre"])
    couleurs = COULEURS_TERRITOIRES[sombre]
    m = meta.iloc[0]
    type_de = {_code5(c): int(s) for c, s in zip(seg.code_commune, seg.segment)}
    infos = {_code5(r.code_commune): r for r in com.itertuples()}
    court = lambda nom: str(nom).replace(" Arrondissement", "")
    entier = lambda v: None if v is None or pd.isna(v) else int(round(v))
    acp = plan_kmeans()
    plan = acp[0] if acp else {}
    communes = []
    for code, (nom, chemin, cx, cy) in contours.items():
        r = infos.get(code)
        communes.append([code, court(r.nom_commune) if r is not None else nom, chemin,
                         type_de.get(code, -1),
                         entier(r.prix_median_m2) if r is not None else None,
                         entier(r.revenu_median) if r is not None else None,
                         entier(r.nb_ventes) if r is not None else None, cx, cy,
                         *plan.get(code, (None, None))])

    profil = profil.sort_values("segment")
    types = [{"nom": r.segment_nom, "n": int(r.nb_communes), "c": couleurs[int(r.segment)],
              "prix": float(r.prix_median_m2)} for r in profil.itertuples()]
    # communes classées sans coordonnées dans le plan (ne devrait pas arriver) : au centre
    for c_ in communes:
        if c_[3] >= 0 and c_[9] is None:
            c_[9], c_[10] = 0.0, 0.0
    if acp:
        (px, nx), (py, ny) = acp[2]
        plan1 = {"x": f"axe 1 · {pct(acp[1][0])} de la variance",
                 "xs": f"← {', '.join(nx)}  ·  {', '.join(px)} →",
                 "y": f"axe 2 · {pct(acp[1][1])}",
                 "ys": f"← {ny[0]}  ·  {py[0]} →"}
    else:
        plan1 = {"x": "", "xs": "", "y": "", "ys": ""}
    classees = [c_ for c_ in communes if c_[3] >= 0 and c_[4] and c_[5]]
    nv = [c_[5] for c_ in classees]
    px_max = max(c_[4] for c_ in classees)
    plan2 = {"x": [min(nv) - 1500, max(nv) + 1500], "y": [0, px_max * 1.06],
             "gx": [v for v in range(10000, 80001, 10000) if min(nv) - 1000 < v < max(nv) + 1000],
             "gy": [v for v in range(2000, 30001, 2000) if v < px_max * 1.04]}
    r2 = pct(m.r2_prix_explique)
    nb = int(m.nb_communes)
    # ce qui échappe : deux communes du même type aux prix très différents
    e = [c for c in COMMUNES_ECHAPPE if c in type_de and c in infos]
    meme = len(e) == 2 and type_de[e[0]] == type_de[e[1]]
    if meme:
        a, b = infos[e[0]], infos[e[1]]
        phrase3 = (f"<b>{court(a.nom_commune)}</b> ({milliers(round(a.prix_median_m2, -2))} €/m²) et "
                   f"<b>{court(b.nom_commune)}</b> ({milliers(round(b.prix_median_m2, -2))} €/m²) ont le "
                   f"même profil, « {types[type_de[e[0]]]['nom']} ». L'adresse parisienne "
                   f"elle-même n'est dans aucune variable.")
    else:
        phrase3 = "Au sein d'un même type, les prix varient encore : le type ne dit pas tout."
    phrase2 = ("Les mêmes communes, replacées selon leur niveau de vie et leur <b>prix médian "
               "au m²</b> : les types, formés sans les prix, s'étagent du moins cher au plus cher.")
    if cible:
        ici = infos.get(cible)
        nom_ici = court(ici.nom_commune) if ici is not None else "Cette commune"
        phrase2 = (f"<b>{nom_ici}</b> appartient au type « {types[type_de[cible]]['nom']} ». "
                   if cible in type_de else
                   f"<b>{nom_ici}</b> compte moins de {int(m.ventes_min)} ventes : elle n'est "
                   f"pas classée. ") + "Un point = une commune : son niveau de vie et son prix médian au m²."
    pied2 = (f"Taille d'un point = nombre de ventes · {r2} : part de la dispersion du prix "
             f"médian (en log) expliquée par le type")
    textes = [
        {"bouton": "1 · Sans les prix", "etape": "Sans les prix",
         "titre": f"{['Zéro', 'Un', 'Deux', 'Trois', 'Quatre', 'Cinq', 'Six', 'Sept', 'Huit'][min(len(types), 8)]} "
                  f"types de territoire",
         "phrase": f"Le K-means n'a reçu <b>ni prix ni coordonnées</b> : seulement huit variables "
                   f"(niveau de vie, desserte, densité, bâti) pour {nb} communes. À droite, ces "
                   f"communes dans le plan qui résume le mieux ces variables ; à gauche, la "
                   f"géographie réapparaît d'elle-même.",
         "pied": "Taille d'un point = nombre de ventes · projection ACP des 8 variables · "
                 "survoler ou cliquer un type pour l'isoler"},
        {"bouton": "2 · Les prix", "etape": "On dévoile les prix",
         "titre": f'<span class="gros">{r2}</span><span class="suite">des écarts de prix entre '
                  f'communes tiennent au seul type de territoire.</span>',
         "phrase": phrase2, "pied": pied2},
        {"bouton": "3 · Ce qui échappe", "etape": "Ce qui échappe",
         "titre": "Même type, prix du simple au double" if meme else "Ce que le type ne dit pas",
         "phrase": phrase3, "pied": pied2},
    ]
    if bien and not cible:
        textes = textes_bien(bien, infos.get(bien), type_de, types, profil, m, court)
    donnees = {"r2": r2, "nb": nb, "ventes_min": int(m.ventes_min), "plan1": plan1, "plan2": plan2,
               "echappe": e if meme else [], "type_echappe": type_de[e[0]] if meme else None,
               "cible": cible, "bien": bien if not cible else None, "textes": textes}
    remplir = {
        "__FOND__": FOND if cible else FOND_FENETRE, "__TEXTE__": TEXTE, "__TEXTE2__": TEXTE2,
        "__TEXTE3__": TEXTE3, "__BORD__": BORDURE, "__RECIT__": RECIT_ACCENT,
        "__SUR_RECIT__": SUR_ACCENT,
        "__HALO__": FOND if cible else (CARTE2 if MODE_SCENES and sombre else FOND_FENETRE),
        "__VIDE__": _melange(FOND, TEXTE3, 0.16 if sombre else 0.2),
        "__TRAIT__": _melange(FOND, TEXTE3, 0.75), "__EAU__": "#5a94e0" if sombre else "#7fb0e6",
        "__ZOOM__": ECHELLE_WIDGETS, "__POLICE__": POLICE_WIDGETS,
        "__POLICE_TITRE__": ('"Fraunces", Georgia, serif' if MODE_SCENES
                             else f'{POLICE_WIDGETS}, "Segoe UI", system-ui, sans-serif'),
        "__VIEWBOX__": viewbox, "__VENTES_MIN__": int(m.ventes_min),
        "__COMMUNES__": json.dumps(communes, ensure_ascii=False, separators=(",", ":")),
        "__DEPS__": json.dumps(deps, separators=(",", ":")),
        "__COURS_EAU__": json.dumps(eau, separators=(",", ":")),
        "__TYPES__": json.dumps(types, ensure_ascii=False),
        "__META__": json.dumps(donnees, ensure_ascii=False),
    }
    page = modele.read_text(encoding="utf-8").replace("<style>", "<style>\n" + POLICES_EMBARQUEES, 1)
    for k_, v_ in remplir.items():
        page = page.replace(k_, str(v_))
    return page


def textes_bien(code, r, type_de, types, profil, m, court):
    """Les deux étapes du visuel de la fenêtre 2.2 : le type de la commune du
    bien (sans les prix), puis son prix face à celui de son type."""
    nom = court(r.nom_commune) if r is not None else "Cette commune"
    pied1 = ("Taille d'un point = nombre de ventes · projection ACP des 8 variables · "
             "survoler ou cliquer un type pour l'isoler")
    pied2 = ("Taille d'un point = nombre de ventes · un point = une commune : son niveau de "
             "vie et son prix médian au m²")
    if code not in type_de:
        return [{"bouton": "1 · Son type", "etape": "Sans les prix",
                 "titre": f"{nom} n'est pas classée",
                 "phrase": f"<b>{nom}</b> compte moins de {int(m.ventes_min)} ventes en 2025 : "
                           f"trop peu pour un prix médian fiable, le K-means l'a laissée de côté. "
                           f"L'estimation, elle, reste possible : elle part du bien et de son "
                           f"adresse.", "pied": pied1},
                {"bouton": "2 · Son prix", "etape": "On dévoile les prix",
                 "titre": f"{nom} n'est pas classée",
                 "phrase": "Les communes classées, replacées selon leur niveau de vie et leur "
                           "prix médian au m².", "pied": pied2}]
    t = type_de[code]
    ty = types[t]
    ligne = profil[profil.segment == t].iloc[0]
    autres = ty["n"] - 1
    prix_c = r.prix_median_m2 if r is not None else None
    phrase1 = (f"Le K-means range <b>{nom}</b> avec {autres} autres communes, sur ses seules "
               f"huit variables (niveau de vie, desserte, densité, bâti), <b>sans voir un seul "
               f"prix</b>. À droite, sa place dans le plan de l'ACP ; à gauche, les communes "
               f"du même profil.")
    if prix_c is None or pd.isna(prix_c):
        titre2, phrase2 = f"Type « {ty['nom']} »", "Prix médian de la commune indisponible."
    else:
        ecart = prix_c / ty["prix"] - 1
        p25, p75 = float(ligne.prix_p25), float(ligne.prix_p75)
        if prix_c > p75:
            place = "dans le quart le plus cher de son type"
        elif prix_c < p25:
            place = "dans le quart le moins cher de son type"
        else:
            place = "dans la moitié centrale de son type"
        titre2 = (f'<span class="gros">{milliers(round(prix_c, -2))} €</span>'
                  f'<span class="suite">le m² médian à {nom}, contre '
                  f'{milliers(round(ty["prix"], -2))} € pour son type.</span>')
        phrase2 = (f"<b>{nom}</b> est {pct(abs(ecart))} {'au-dessus' if ecart >= 0 else 'en dessous'} "
                   f"de la médiane de son type, {place} (de {milliers(round(p25, -2))} à "
                   f"{milliers(round(p75, -2))} €/m² pour la moitié centrale). Le type situe "
                   f"le bien ; le modèle d'estimation affine ensuite, à l'adresse.")
    return [{"bouton": "1 · Son type", "etape": "Sans les prix",
             "titre": f"Type « {ty['nom']} »", "phrase": phrase1, "pied": pied1},
            {"bouton": "2 · Son prix", "etape": "On dévoile les prix",
             "titre": titre2, "phrase": phrase2, "pied": pied2}]


def section_situer(code=None):
    """Fenêtre 2.2 : le visuel de la 1.6, la commune du bien estimé suivie.

    code : commune du bien (passée par la fenêtre 2.1 dans le design à onglets) ;
    sinon celle retenue lors du dernier passage en 2.1, sinon l'adresse par défaut."""
    code = _code5(code or st.session_state.get("bien_code") or COORD_DEFAUT[3])
    with carte("situer"):
        seg = lire_sql("SELECT s.segment_nom, s.nb_communes FROM segments_communes c "
                       "JOIN segments s USING (segment) WHERE CAST(c.code_commune AS TEXT) "
                       "IN (?, ?)", (code, code.lstrip("0")))
        nom = lire_sql("SELECT nom_commune FROM communes WHERE CAST(code_commune AS TEXT) "
                       "IN (?, ?)", (code, code.lstrip("0")))
        nom = str(nom.nom_commune.iloc[0]).replace(" Arrondissement", "") if not nom.empty \
            else "Cette commune"
        if seg.empty:
            chiffre, texte = "—", (f"{nom} n'est pas classée : trop peu de ventes pour un "
                                   f"prix médian fiable.")
        else:
            chiffre = seg.segment_nom.iloc[0]
            texte = (f"le type de territoire de {nom}, partagé avec "
                     f"{int(seg.nb_communes.iloc[0]) - 1} autres communes.")
        bandeau_recit(
            "2.2 · Situer", "Le bien dans les types de territoire",
            f"<b>Comment ?</b> On reprend le K-means de l'étape 1.6 (541 communes, huit "
            f"variables, aucun prix) et on y suit la commune du bien : <b>{nom}</b>.",
            f'<span style="font-size:0.62em;line-height:1.15;display:block">{chiffre}</span>',
            texte, "K-means sur 541 communes · le prix n'est pas utilisé")
        page = page_territoires(NOM_STYLE, None, code)
        if page is None:
            st.info(MSG_SEGMENTS_ABSENTS + "  (et static/communes_idf.geojson)")
            return
        iframe_html(page, 640 if MODE_SCENES else 600, mobile=1080)


def section_clustering(surbrillance_code=None):
    # dans la fenêtre de pricing (surbrillance) : sans cadre ni bandeau, sous le volet
    with (st.container() if surbrillance_code else carte("segments")):
        if not surbrillance_code:
            tuile("clustering", "Types de territoire",
                  "K-means sur 541 communes · le prix n'est pas utilisé")
        page = page_territoires(NOM_STYLE, _code5(surbrillance_code) if surbrillance_code else None)
        if page is None:
            st.info(MSG_SEGMENTS_ABSENTS + "  (et static/communes_idf.geojson)")
            return
        iframe_html(page, 500 if surbrillance_code else 640 if MODE_SCENES else 600,
                    mobile=1040)


# ---------------------------------------------------------------------------
# 5. ONGLET 2 — PRICING D'UN BIEN
# ---------------------------------------------------------------------------
ADRESSE_DEFAUT = "12 rue de Fontenay, 94300 Vincennes"
COORD_DEFAUT = (48.8479441, 2.4450573, "Vincennes", "94080")


def carte_bien(lat, lon, poi):
    couches = [
        pdk.Layer("ScatterplotLayer", data=[{"lat": lat, "lon": lon}],
                  get_position="[lon, lat]", get_radius=500, stroked=True,
                  filled=True, get_fill_color=[74, 148, 224, 20],
                  get_line_color=[74, 148, 224, 150], line_width_min_pixels=1),
        pdk.Layer("ScatterplotLayer",
                  data=[{"lat": lat, "lon": lon, "nom": "Votre bien"}],
                  get_position="[lon, lat]", get_radius=24,
                  get_fill_color=[111, 176, 240, 255], pickable=True),
    ]
    if not poi.empty:
        pal = {"ecole": [47, 174, 126], "station": [224, 122, 74],
               "commerce": [217, 160, 43]}
        p = poi.copy()
        p["col"] = p["categorie"].map(lambda c: pal.get(c, [138, 138, 133]))
        couches.append(pdk.Layer("ScatterplotLayer", data=p,
                                 get_position="[lon, lat]", get_radius=13,
                                 get_fill_color="col", pickable=True))
    st.pydeck_chart(pdk.Deck(
        map_provider="carto", map_style=pdk.map_styles.CARTO_ROAD,   # en couleurs
        initial_view_state=pdk.ViewState(latitude=lat, longitude=lon,
                                         zoom=13.9),
        layers=couches, tooltip={"text": "{nom}"}), height=300)


@FRAGMENT
def section_pricer():
    tuile("pricer", "Pricing d'un bien", "gradient boosting · 7 modèles par type de bien")
    com = lire_table("communes")
    g, d = st.columns([1, 2.3], gap="medium")

    with g, cadre("pricer_saisie"):
        st.markdown('<p class="tt-t" style="margin:6px 2px 8px">'
                    'Caractéristiques du bien</p>', unsafe_allow_html=True)
        adresse = st.text_input("Adresse", ADRESSE_DEFAUT)
        geo = geocoder_ban(adresse) if adresse.strip() else None
        if geo:
            lat, lon, ville, code = geo
            st.markdown(f'<p style="color:#4fbf7a;font-size:11.5px;margin:-6px '
                        f'0 4px">✓ géocodée · {lat:.4f} N, {lon:.4f} E · '
                        f'{ville} · API BAN</p>', unsafe_allow_html=True)
        else:
            lat, lon, ville, code = COORD_DEFAUT
            st.markdown('<p style="color:#c98a2b;font-size:11.5px;margin:-6px '
                        '0 4px">⚠ géocodage indisponible — adresse par '
                        'défaut</p>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        type_bien = c1.selectbox("Type", ["Appartement", "Maison"])
        surface = c2.slider("Surface (m²)", 15, 200, 68)
        pieces = c1.slider("Pièces", 1, 8, 3)
        nb_dep = c2.slider("Dépendances", 0, 4, 1,
                           help="Cave, parking, box… DVF ne les distingue pas.")
        terrain = (c1.slider("Terrain (m²)", 50, 3000, 400)
                   if type_bien == "Maison" else np.nan)
    if com.empty:
        st.warning(MSG_BASE_ABSENTE)
        return
    modeles = charger_modeles()
    meta = lire_table("modeles_meta")
    if modeles is None or meta.empty:
        st.warning(MSG_MODELES_ABSENTS)
        return
    if "residu_p25" not in meta.columns:
        st.warning("Modèles à mettre à jour — relance :  python pipeline/entrainer.py")
        return
    meta = meta.set_index("type")
    if meta["sklearn"].iloc[0] != sklearn.__version__:
        st.warning(f"Modèles entraînés avec scikit-learn {meta['sklearn'].iloc[0]}, "
                   f"version installée {sklearn.__version__} — relance "
                   f"python pipeline/entrainer.py.")
    com["code_commune"] = com["code_commune"].astype(str).str.zfill(5)
    com = com.set_index("code_commune")
    code = str(code).zfill(5)
    if code not in com.index:
        st.warning(f"« {ville} » est hors du périmètre du modèle "
                   f"(Île-de-France, ventes 2025).")
        return
    ref = com.loc[code]
    commune = ref["nom_commune"]
    st.session_state["bien_code"] = code      # pour la fenêtre 2.2 (Situer)

    # --- estimation ---
    emplacement = variables_emplacement(lat, lon, float(ref["p95_dist_station"]))
    m = meta.loc[type_bien]
    v, contrib = estimer(type_bien, surface, pieces, nb_dep, terrain,
                         emplacement, modeles, m["base_log_prix_m2"])
    ppm = v["ABC"]
    prix = ppm * surface
    base = v[""] * surface                    # ce bien au prix moyen du m² IDF
    euros = {b: contrib[b] * surface for b in "ABC"}
    bas, haut = prix * np.exp(m["residu_p10"]), prix * np.exp(m["residu_p90"])
    bas50, haut50 = prix * np.exp(m["residu_p25"]), prix * np.exp(m["residu_p75"])

    # --- points d'intérêt (affichage) ---
    gares = charger_sources()["gares"]
    eqp = lire_proches("src_equipements", lat, lon, RAYON_POI)
    gares = gares.assign(dist=haversine_m(lat, lon, gares["lat"].values,
                                          gares["lon"].values))
    stations = gares.sort_values("dist").drop_duplicates("id_ref_ZdA")
    n_st = int((stations["dist"] < 800).sum())
    n_lignes = int(gares.loc[gares["dist"] < 800, "res_com"].nunique())
    if not eqp.empty:
        eqp = eqp.assign(dist=haversine_m(lat, lon, eqp["lat"].values,
                                          eqp["lon"].values))
    ecoles = (eqp[eqp["sous_domaine"] == "Enseignement du premier degré"]
              if not eqp.empty else eqp)
    commerces = (eqp[eqp["sous_domaine"] == "Commerces alimentaires"]
                 if not eqp.empty else eqp)
    n_ec = int((ecoles["dist"] < 500).sum()) if not ecoles.empty else 0
    n_co = int((commerces["dist"] < 500).sum()) if not commerces.empty else 0
    couches = [stations[stations["dist"] < RAYON_POI]
               .assign(nom=lambda x: x["nom_ZdA"], categorie="station")]
    if not ecoles.empty:
        couches.append(ecoles[ecoles["dist"] < RAYON_POI]
                       .assign(nom=lambda x: x["type_equipement"], categorie="ecole"))
    if not commerces.empty:
        couches.append(commerces[commerces["dist"] < 500]
                       .assign(nom=lambda x: x["type_equipement"], categorie="commerce"))
    poi_proches = pd.concat([c[["lat", "lon", "nom", "categorie"]] for c in couches],
                            ignore_index=True)

    # --- résultat : le prix, sa fourchette, et d'où il vient ---
    # Comparaison aux ventes de taille voisine : le prix au m² baisse avec la
    # surface, comparer un 70 m² à des studios le placerait artificiellement bas.
    ventes = lire_sql("SELECT prix_m2, surface_reelle_bati FROM transactions "
                      "WHERE code_commune = ? AND type_local = ?",
                      (int(code), type_bien))
    taille_voisine = ventes[ventes["surface_reelle_bati"]
                            .between(surface * 0.75, surface * 1.33)] if not ventes.empty else ventes
    comparables = taille_voisine if len(taille_voisine) >= 20 else ventes
    ppm_com = comparables["prix_m2"] if not comparables.empty else pd.Series(dtype=float)
    libelle_comp = (f"{len(ppm_com)} ventes de {surface * 0.75:.0f} à "
                    f"{surface * 1.33:.0f} m²" if len(taille_voisine) >= 20
                    else f"{len(ppm_com)} ventes, toutes surfaces")
    seg_ici = lire_sql("SELECT segment_nom FROM segments_communes "
                       "WHERE code_commune = ?", (int(code),))
    segment_txt = (seg_ici.segment_nom.iloc[0] if not seg_ici.empty
                   else "commune non classée (moins de 20 ventes)")
    k = lambda x: f"{milliers(round(x / 1000))} k"

    with d, cadre("pricer_resultat"):
        gauche, droite = st.columns([1, 1.25], gap="large")
        with gauche:
            st.markdown(
                f'<p class="grp" style="margin-top:6px">Prix estimé</p>'
                f'<p class="big" style="margin:2px 0 6px">{milliers(round(prix / 1000) * 1000)} €</p>'
                f'<p class="sub" style="margin:0 0 8px">{milliers(ppm)} €/m² × {surface} m² · '
                f'{commune} <span class="pill pill-demo" style="margin-left:6px">'
                f'{segment_txt}</span></p>'
                + barre_fourchette(
                    prix, bas, bas50, haut50, haut,
                    f"Erreur mesurée sur {milliers(m['n_test'])} ventes jamais vues : "
                    f"<b>une vente sur deux</b> entre {pct(bas50 / prix - 1, True)} et "
                    f"{pct(haut50 / prix - 1, True)} du prix estimé (bande foncée), "
                    f"<b>huit sur dix</b> entre {pct(bas / prix - 1, True)} et "
                    f"{pct(haut / prix - 1, True)} (bande claire)."),
                unsafe_allow_html=True)
            with st.expander("Pourquoi cette fourchette ?"):
                st.markdown(
                    f"Mesurée sur 20 % de ventes réelles tenues à l'écart de "
                    f"l'entraînement : **une vente sur deux** tombe entre "
                    f"{k(bas50)}€ et {k(haut50)}€ autour de l'estimation, "
                    f"**quatre sur cinq** entre {k(bas)}€ et {k(haut)}€.\n\n"
                    f"Cette dispersion ne vient pas du modèle mais des données : DVF "
                    f"ne décrit ni l'état du bien, ni l'étage, ni l'extérieur, ni la "
                    f"luminosité. Des biens voisins de même surface peuvent se vendre "
                    f"du simple au double. Une fourchette de ±5 %, comme en affichent "
                    f"de nombreux sites, ne contiendrait le vrai prix qu'une fois sur "
                    f"quatre.")
        with droite:
            detail_a = ("pièces, dépendances, terrain" if type_bien == "Maison"
                        else "pièces, dépendances")
            lignes = [
                (f"{surface} m² au prix moyen francilien", f"{milliers(v[''])} €/m²",
                 base, GRIS, "base"),
                ("Le bien", detail_a, euros["A"], COULEURS_BLOCS["A"], "delta"),
                ("La localisation", "transports, équipements", euros["B"],
                 COULEURS_BLOCS["B"], "delta"),
                ("Le socio-économique", "revenus, profil du quartier", euros["C"],
                 COULEURS_BLOCS["C"], "delta"),
                ("Prix estimé", "", prix, BLEU, "total")]
            st.markdown('<p class="grp" style="margin-top:6px">D\'où vient ce prix <span>— '
                        'Shapley, en euros : les lignes s\'additionnent</span></p>'
                        + cascade_html(lignes, depuis_zero=False, etroit=not MODE_SCENES)
                        + lecture_recouvrement(v, contrib, surface, prix),
                        unsafe_allow_html=True)

    with carte("pricer_lieu"):
        st.markdown('<div class="tt"><span class="tt-ico">◎</span>'
                    '<div style="flex:1"><p class="tt-t">Ce que le modèle voit autour</p>'
                    f'<p class="tt-s">{commune} · cercle de 500 m · sources IDFM et BPE</p>'
                    '</div></div>', unsafe_allow_html=True)
        c_carte, c_poi = st.columns([2.6, 1], gap="medium")
        with c_carte:
            carte_bien(lat, lon, poi_proches)
        un = lambda n, singulier, pluriel: singulier if n <= 1 else pluriel
        tuiles = [(n_ec, un(n_ec, "école primaire", "écoles primaires") + " à moins de 500 m"),
                  (n_st, un(n_st, "gare ou station", "gares et stations") + " à moins de 800 m"),
                  (n_lignes, un(n_lignes, "ligne ferrée", "lignes ferrées") + " à moins de 800 m"),
                  (n_co, un(n_co, "commerce alimentaire", "commerces alimentaires")
                   + " à moins de 500 m")]
        c_poi.markdown('<div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">'
                       + "".join(f'<div class="poi"><span class="poi-n">{n}</span>'
                                 f'<p class="poi-l">{lab}</p></div>' for n, lab in tuiles)
                       + "</div>", unsafe_allow_html=True)

    with st.expander(f"Situer ce bien : les ventes comparables à {commune}"):
        st.markdown(f'<p class="tt-s" style="margin:2px">{commune} · {libelle_comp} '
                    f'({type_bien.lower()}s, 2025) — l\'estimation est le trait bleu</p>',
                    unsafe_allow_html=True)
        if len(ppm_com):
            comptes, bords = np.histogram(ppm_com, bins=30)
            dom = [float(min(bords[0], ppm * 0.97)), float(max(bords[-1], ppm * 1.03))]
            pas_t = next(p for p in (500, 1000, 2000, 5000, 10000) if (dom[1] - dom[0]) / p <= 9)
            graphique({
                "type": "histo", "unite": "€/m²", "quoi": "ventes", "div": 1000,
                "bins": [[round(float(a_)), round(float(b_)), int(n_)]
                         for a_, b_, n_ in zip(bords[:-1], bords[1:], comptes)],
                "couleurs": [_hex(c_) for c_ in couleurs_degrade(len(comptes))[::-1]],
                "dom": dom,
                "ticks": [v for v in range(0, 60001, pas_t) if dom[0] <= v <= dom[1]],
                "traits": [{"x": float(ppm), "c": BLEU2,
                            "nom": f"estimation : {milliers(ppm)} €/m²"}],
                "xlabel": "prix au m² (milliers d'euros)"}, 220, fond=FOND)
    if not MODE_SCENES:
        # dans le fragment : la fenêtre 2.2 suit l'adresse saisie sans recalcul de la page
        section_situer(code)


def lecture_recouvrement(v, contrib, surface, prix):
    """Phrase d'explication quand un bloc d'environnement pèse ≈ 0 dans la
    décomposition alors que, pris seul, il déplace nettement le prix : c'est le
    recouvrement entre localisation et socio-économique, vu sur un bien."""
    blocs_env = {"B": ("La localisation", "Seule, elle", "le socio-économique", "AC"),
                 "C": ("Le socio-économique", "Seul, il", "la localisation", "AB")}
    k = lambda x: ("+" if x >= 0 else "−") + f"{milliers(round(abs(x) / 1000))} k€"
    for b, (nom, sujet, autre, sans) in blocs_env.items():
        part = contrib[b] * surface
        seul = (v[b] - v[""]) * surface
        dernier = (v["ABC"] - v[sans]) * surface
        if abs(part) < 0.02 * prix and abs(seul) > 0.03 * prix:
            return (f'<p class="fr-txt"><b>{nom} ≈ 0 ne veut pas dire sans effet.</b> '
                    f'{sujet} déplacerait le prix de {k(seul)} ; une fois le bien et {autre} '
                    f'connus, de {k(dernier)}. Les deux blocs d\'environnement se recoupent : '
                    f'Shapley fait la moyenne sur tous les ordres.</p>')
    return ""


# ---------------------------------------------------------------------------
# 5 bis. ONGLET 3 — ANNONCES PARIS : CE QUE DVF NE VOIT PAS
# ---------------------------------------------------------------------------
# Base séparée de dvf.db (charger_dvf.py purge dvf.db à chaque reconstruction).
DB_ANNONCES = Path(__file__).parent / "data" / "annonces" / "annonces.db"
if not DB_ANNONCES.exists():
    DB_ANNONCES = Path(__file__).parent / "data" / "resultats_annonces.db"
MSG_ANNONCES_ABSENTES = ("Base annonces absente — lance :  "
                         "python annonces/charger_annonces.py  puis  "
                         "localiser_annonces.py  et  enrichir_annonces.py")
BLOCS_ANNONCES = [("A", "Physique", "#2a78d6"), ("A'", "Équipements", "#7fb2ea"),
                  ("B", "Localisation", "#eb6834"), ("C", "Socio-éco", "#1baf7a"),
                  ("D", "Texte", "#d99a2b"), ("E", "Photos", "#8a6fd1")]
COULEURS_PRECISION = {"gps": "#1baf7a", "rue": "#4a94e0", "quartier": "#d99a2b",
                      "arrondissement": "#e05a5a"}


@st.cache_data
def lire_annonces(requete: str, params: tuple = ()) -> pd.DataFrame:
    if not DB_ANNONCES.exists():
        return pd.DataFrame()
    try:
        with sqlite3.connect(DB_ANNONCES) as con:
            return pd.read_sql(requete, con, params=params)
    except Exception:
        return pd.DataFrame()


def section_collecte_annonces():
    with carte("ann_collecte"):
        if not tuile("ann_collecte", "Collecte, nettoyage et localisation",
                     "même règle d'anomalie que DVF · adresse jamais publiée → cascade",
                     "⛃"):
            return
        ent = lire_annonces("SELECT * FROM entonnoir")
        loc = lire_annonces("SELECT precision, COUNT(*) n FROM localisation "
                            "GROUP BY precision")
        if ent.empty:
            st.info(MSG_ANNONCES_ABSENTES); return
        avant = [None] + list(ent.nb_annonces[:-1])
        entonnoir = {
            "type": "barres", "libelle": 262, "valeur": 64,
            "entete": "De la collecte au jeu d'étude <span>— hachuré : écarté à cette étape</span>",
            "groupes": [{"c": BLEU, "lignes": [
                {"nom": et, "v": int(v_), "txt": milliers(v_),
                 "fantome": int(avant[i]) if i and avant[i] > v_ else None,
                 "txt2": f"− {milliers(avant[i] - v_)}" if i and avant[i] > v_ else None,
                 "fort": i in (0, len(ent) - 1),
                 "bulle": [["annonces restantes", milliers(v_)]]
                          + ([["écartées à cette étape", milliers(avant[i] - v_)]] if i else [])}
                for i, (et, v_) in enumerate(zip(ent.etape, ent.nb_annonces))]}]}
        droite = []
        if not loc.empty:
            ordre = ["gps", "rue", "quartier", "arrondissement"]
            loc = loc.set_index("precision").reindex(ordre).fillna(0)
            total = loc.n.sum()
            noms_p = {"gps": ("GPS affiché par l'annonce", "position exacte"),
                      "rue": ("sinon, rue citée dans le texte", "géocodage IGN · écart médian 180 m"),
                      "quartier": ("sinon, centre du quartier", "écart médian 290 m"),
                      "arrondissement": ("sinon, centre de l'arrondissement", "en dernier recours")}
            droite.append({"type": "parts", "colonnes": 1, "quoi": "annonces",
                           "entete": "Où est le bien ? <span>— l'adresse n'est jamais publiée</span>",
                           "parts": [{"nom": noms_p[k][0], "detail": noms_p[k][1],
                                      "v": float(loc.loc[k, "n"]), "c": COULEURS_PRECISION[k],
                                      "txt": pct(loc.loc[k, "n"] / total)} for k in ordre]})
        rep = representativite()
        if not rep.empty:
            ecart = (rep.annonces / rep.dvf - 1)
            corr = np.corrcoef(rep.annonces, rep.dvf)[0, 1]
            droite.append({"type": "tuiles",
                           "entete": "Représentativité <span>— prix au m² médian, annonces contre ventes DVF</span>",
                           "tuiles": [{"v": pct(ecart.mean(), signe=True, d=1),
                                       "nom": "au-dessus des ventes : négociation et décalage de dates"},
                                      {"v": virgule(corr),
                                       "nom": f"de corrélation sur {len(rep)} arrondissements"}]})
        if loc.empty:
            st.info("Lance  python annonces/localiser_annonces.py")
        # egal : gauche et droite calées sur la même hauteur, sans vide en bas
        graphique({"type": "compose", "largeurs": "minmax(0, 1.25fr) minmax(0, 1fr)",
                   "egal": True, "colonnes": [[entonnoir], droite]},
                  max(34 * len(ent) + 50, 385))


@st.cache_data
def representativite():
    a = lire_annonces("SELECT arrondissement, prix_m2 FROM annonces")
    d = lire_sql("SELECT code_commune, prix_m2 FROM transactions_enrichies "
                 "WHERE type_local = 'Appartement' AND code_commune BETWEEN 75101 "
                 "AND 75120")
    if a.empty or d.empty:
        return pd.DataFrame()
    d["arrondissement"] = d.code_commune.astype(int) - 75100
    return pd.DataFrame({"annonces": a.groupby("arrondissement").prix_m2.median(),
                         "dvf": d.groupby("arrondissement").prix_m2.median()}).dropna()


GALERIE_HTML = """
<style>
  html, body {{ margin:0; overflow:hidden; font-family:Inter,'Source Sans Pro',sans-serif; background:transparent; }}
  .piste::-webkit-scrollbar {{ display:none; }}
  .g {{ position:relative; }}
  .piste {{ display:flex; gap:10px; overflow-x:auto; scroll-snap-type:x mandatory;
           scroll-behavior:smooth; scrollbar-width:none; }}
  .piste img {{ flex:0 0 calc((100% - 30px) / 4); height:{h}px; object-fit:cover;
               border-radius:10px; scroll-snap-align:start; cursor:zoom-in;
               background:#16161c; transition:filter .15s; }}
  .piste img:hover {{ filter:brightness(1.12); }}
  .fl {{ position:absolute; top:calc({h}px / 2 - 18px); width:36px; height:36px;
        border-radius:50%; border:none; background:rgba(11,11,14,.78); color:#f2f2f0;
        font-size:18px; cursor:pointer; backdrop-filter:blur(4px); }}
  .fl:hover {{ background:#4a94e0; }}
  #g {{ left:8px; }} #d {{ right:8px; }}
  .nb {{ position:absolute; top:10px; right:12px; font-size:11px; color:#f2f2f0;
        background:rgba(11,11,14,.7); padding:3px 9px; border-radius:20px; }}
</style>
<div class="g">
  <div class="piste" id="p">{images}</div>
  <button class="fl" id="g" onclick="defiler(-1)">‹</button>
  <button class="fl" id="d" onclick="defiler(1)">›</button>
  <span class="nb">{n} photos</span>
</div>
<script>
  const urls = {urls}; let k = 0;
  const p = document.getElementById('p');
  function defiler(s) {{ p.scrollBy({{left: s * p.clientWidth, behavior: 'smooth'}}); }}
  // L'agrandissement s'affiche dans la fenêtre « Explorer une annonce »
  // (le cadre de la section), pas dans le petit cadre de la galerie.
  let D, Z, ZI, CARTE;
  try {{ D = window.parent.document; D.body; }} catch (e) {{ D = null; }}
  function bouton(txt, f) {{
    const b = D.createElement('button'); b.textContent = txt;
    b.style.cssText = 'flex:0 0 46px;height:46px;border-radius:50%;border:none;'
      + 'background:rgba(255,255,255,.12);color:#f2f2f0;font-size:24px;cursor:pointer';
    b.onclick = e => {{ e.stopPropagation(); f(); }}; return b; }}
  function construire() {{
    const f = window.frameElement;
    CARTE = f && (f.closest('[data-testid="stLayoutWrapper"]')
               || f.closest('[data-testid="stVerticalBlockBorderWrapper"]')
               || f.parentElement);
    if (!CARTE) return false;
    Z = D.getElementById('galerie-zoom'); if (Z) Z.remove();
    if (getComputedStyle(CARTE).position === 'static') CARTE.style.position = 'relative';
    Z = D.createElement('div'); Z.id = 'galerie-zoom';
    Z.style.cssText = 'display:none;position:absolute;inset:0;z-index:1000;border-radius:12px;'
      + 'background:rgba(8,8,11,.96);flex-direction:column;align-items:center;'
      + 'justify-content:flex-start;padding-top:52px;gap:12px';
    const rang = D.createElement('div');
    rang.style.cssText = 'display:flex;align-items:center;gap:18px;width:100%;'
      + 'justify-content:center;padding:0 18px;box-sizing:border-box';
    ZI = D.createElement('img');
    const hmax = Math.min(CARTE.getBoundingClientRect().height - 110, window.parent.innerHeight * 0.78);
    ZI.style.cssText = 'max-width:calc(100% - 140px);max-height:' + Math.max(hmax, 250) + 'px;'
      + 'border-radius:10px;box-shadow:0 10px 40px rgba(0,0,0,.6)';
    ZI.onclick = e => e.stopPropagation();
    rang.append(bouton('‹', () => voir(-1)), ZI, bouton('›', () => voir(1)));
    const x = D.createElement('span'); x.textContent = '×';
    x.style.cssText = 'position:absolute;top:10px;right:18px;color:#f2f2f0;'
      + 'font-size:32px;cursor:pointer';
    const c = D.createElement('span'); c.id = 'galerie-compteur';
    c.style.cssText = 'color:#f2f2f0;font:13px Inter,sans-serif;opacity:.8';
    Z.append(x, rang, c);
    Z.onclick = fermer; x.onclick = fermer;
    CARTE.appendChild(Z);
    const touches = e => {{ if (Z.style.display !== 'flex') return;
      if (e.key === 'Escape') fermer();
      if (e.key === 'ArrowRight') voir(1); if (e.key === 'ArrowLeft') voir(-1); }};
    D.onkeydown = touches; document.onkeydown = touches;
    return true;
  }}
  function afficher() {{ ZI.src = urls[k];
    D.getElementById('galerie-compteur').textContent = (k + 1) + ' / ' + urls.length; }}
  function ouvrir(i) {{ k = i;
    if (!D || !construire()) {{ window.open(urls[k], '_blank'); return; }}
    afficher(); Z.style.display = 'flex';
    CARTE.scrollIntoView({{behavior: 'smooth', block: 'start'}}); }}
  function fermer() {{ if (Z) Z.style.display = 'none'; }}
  function voir(s) {{ k = (k + s + urls.length) % urls.length; afficher(); }}
</script>
"""


@st.cache_data(show_spinner=False, max_entries=30)
def sources_photos(id_annonce):
    """Photos d'une annonce pour la galerie : la copie locale si elle existe (photos
    réduites de telecharger_photos.py, hors Drive), sinon le lien de l'annonce.

    Les liens des annonces finissent par expirer et demandent Internet : avec les
    copies locales, l'explorateur marche hors ligne le jour de la soutenance.
    """
    p = lire_annonces("SELECT p.rang, p.url, f.fichier FROM photos p LEFT JOIN "
                      "photos_fichiers f ON f.id_annonce = p.id_annonce AND f.rang = p.rang "
                      "WHERE p.id_annonce = ? ORDER BY p.rang", (str(id_annonce),))
    if p.empty:
        p = lire_annonces("SELECT rang, url, NULL AS fichier FROM photos "
                          "WHERE id_annonce = ? ORDER BY rang", (str(id_annonce),))
    sources = []
    for r in p.itertuples():
        f = Path(r.fichier) if isinstance(r.fichier, str) and r.fichier else None
        try:
            if f is not None and f.exists() and f.stat().st_size < 3_000_000:
                sources.append("data:image/jpeg;base64,"
                               + base64.b64encode(f.read_bytes()).decode())
                continue
        except OSError:
            pass
        sources.append(r.url)
    return sources


def galerie(urls, hauteur=210):
    """Galerie défilante : 4 photos visibles, flèches, clic = agrandissement."""
    import json as _json
    import html as _html
    urls = [u for u in urls if str(u).startswith(("http", "data:image"))]
    images = "".join(f'<img src="{_html.escape(u)}" loading="lazy" onclick="ouvrir({i})">'
                     for i, u in enumerate(urls))
    hf = hauteur + 4
    page = GALERIE_HTML.format(images=images, n=len(urls), h=hauteur,
                               urls=_json.dumps(urls).replace("</", "<\\/"))
    iframe_html(page, hf)


@st.cache_data(show_spinner=False)
def estimation_dvf(id_annonce):
    """Prix de VENTE estimé par le modèle DVF (onglet 2) pour cette annonce.

    Même modèle, mêmes variables : l'emplacement vient de annonces_enrichies,
    calculé avec les fonctions de enrichir.py. Dépendances DVF = cave + parking.
    Le modèle DVF ne voit ni l'étage, ni l'ascenseur, ni le DPE, ni l'état.
    """
    modeles, meta = charger_modeles(), lire_table("modeles_meta")
    ligne = lire_annonces("SELECT * FROM annonces_enrichies WHERE id_annonce = ?",
                          (id_annonce,))
    if modeles is None or meta.empty or ligne.empty:
        return None
    r = ligne.iloc[0]
    v, _ = estimer("Appartement", float(r.surface), float(r.nb_pieces),
                   float(r.cave + r.parking), np.nan, ligne, modeles,
                   meta.set_index("type").loc["Appartement", "base_log_prix_m2"])
    return v["ABC"] * float(r.surface)


MSG_MODELES_ANNONCES = ("Résultats absents — lance :  python annonces/entrainer_annonces.py"
                        "  puis  caracteristiques_texte.py, caracteristiques_photos.py, "
                        "expliquer_ecarts.py")
NOMS_MODELES = {"gb": "gradient boosting", "mlp": "réseau de neurones"}
LIBELLE_BLOC = {k: n for k, n, _ in BLOCS_ANNONCES}
COULEUR_BLOC = {k: c for k, _, c in BLOCS_ANNONCES}
COULEURS_GROUPE = {"texte": "#d99a2b", "photos": "#8a6fd1", "annonce": "#6f8f99"}


def _virgule(x, fmt="{:.3f}"):
    return fmt.format(x).replace(".", ",")


@FRAGMENT
def section_decomposition_annonces():
    with carte("ann_decomposition"):
        if not tuile("ann_decomposition", "Ce que le texte et les photos ajoutent",
                     "part du R² du prix au m² de chaque bloc · Shapley sur les 63 "
                     "combinaisons · validation croisée", "◔"):
            return
        parts = lire_annonces("SELECT * FROM parts_blocs_annonces")
        gains = lire_annonces("SELECT * FROM gains_dernier_annonces")
        rob = lire_annonces("SELECT * FROM robustesse_annonces")
        if parts.empty:
            st.info(MSG_MODELES_ANNONCES); return
        modele = st.radio("Modèle", list(NOMS_MODELES), horizontal=True,
                          format_func=NOMS_MODELES.get, label_visibility="collapsed",
                          key="ann_dec_modele")
        p = parts[parts.modele == modele].set_index("bloc").part.reindex(
            [b[0] for b in BLOCS_ANNONCES])
        total = p.sum()
        bloc_ = lambda k: {"nom": f"{k} · {LIBELLE_BLOC[k]}", "v": float(p[k]),
                           "txt": _virgule(p[k]), "c": COULEUR_BLOC[k]}
        dans_dvf = [k for k in ("A", "B", "C") if k in p.index]
        de_l_annonce = [k for k in p.index if k not in dans_dvf]
        graphique({
            "type": "decomposition", "titre": f"R² {_virgule(total, '{:.2f}')}",
            "sous": "du prix au m², réparti entre les six blocs (parts de Shapley)",
            "groupes": [
                {"nom": "Ce que DVF voit déjà", "detail": "surface, adresse, quartier",
                 "blocs": [bloc_(k) for k in dans_dvf]},
                {"nom": "Ce que seule l'annonce apporte", "detail": "étage, DPE, texte, photos",
                 "blocs": [bloc_(k) for k in de_l_annonce]}]}, 268)
        autre = parts[parts.modele != modele].set_index("bloc").part.reindex(p.index)
        if autre.notna().all():
            ecart_max = float((p - autre).abs().max())
            st.caption(f"Avec l'autre modèle ({NOMS_MODELES.get(parts[parts.modele != modele].modele.iloc[0])}) : "
                       f"R² {_virgule(autre.sum(), '{:.2f}')}, et aucune part ne bouge de plus de "
                       f"{_virgule(ecart_max, '{:.3f}')} : les conclusions ne dépendent pas du modèle.")
        st.markdown('<p class="grp">Gain ajouté en dernier <span>— ce que seuls '
                    'le texte et les photos expliquent, une fois tout le reste connu</span></p>',
                    unsafe_allow_html=True)
        gm = gains[gains.modele == modele].set_index("ajout").gain
        c1, c2, c3 = st.columns(3)
        for col, k in zip((c1, c2, c3), ("D", "E", "D+E")):
            col.metric(k, f"+{_virgule(gm.get(k, np.nan))}")
        if not rob.empty:
            r = rob.set_index("sous_ensemble").r2_prix_m2
            base_, avec_d, avec_e = (r.get(k) for k in
                                     ("A+A'+B+C", "A+A'+B+C+D", "A+A'+B+C+E"))
            nb = f"{int(rob.nb_annonces.iloc[0]):,}".replace(",", " ")
            st.markdown(
                f'<p style="font-size:12px;color:{DOUX};margin:4px 2px">Robustesse — '
                f'sur les {nb} annonces localisées au GPS ou à la rue, le texte '
                f'n\'apporte plus rien ({_virgule(base_)} → {_virgule(avec_d)}), les '
                f'photos un peu ({_virgule(avec_e)}) : une partie de l\'apport du texte '
                f'compense une localisation approximative.</p>', unsafe_allow_html=True)
        tableau_dvf_annonces()
        st.caption(
            f"R² du prix au m², parts de Shapley (somme = R² total). Texte et photos : "
            f"{(p['D'] + p['E']) / total:.0%} de l'expliqué, en grande partie redondant "
            f"avec la localisation.".replace("%", " %"))


def section_modeles_annonces():
    with carte():
        if not tuile("ann_modeles", "Gradient boosting ou réseau de neurones ?",
                     "mêmes entrées, même validation croisée · R² du prix au m²", "◈"):
            return
        r2 = lire_annonces("SELECT * FROM modeles_r2_annonces")
        meta = lire_annonces("SELECT * FROM ecarts_meta")
        if r2.empty:
            st.info(MSG_MODELES_ANNONCES); return
        etapes = [("A", "A"), ("A+A'", "+A'"), ("A+A'+B", "+B"), ("A+A'+B+C", "+C"),
                  ("A+A'+B+C+D", "+D texte"), ("A+A'+B+C+D+E", "+E photos")]
        v = r2.set_index(["modele", "sous_ensemble"]).r2_prix_m2
        gb = [v.get(("gb", s), np.nan) for s, _ in etapes]
        nn = [v.get(("mlp", s), np.nan) for s, _ in etapes]
        x = np.arange(len(etapes))
        nomme = (meta.filter(like="informations nommées").iloc[0, 0]
                 if not meta.empty and meta.filter(like="informations nommées").shape[1]
                 else np.nan)
        net = lambda v_: None if pd.isna(v_) else round(float(v_), 4)
        spec = {"type": "colonnes", "ymax": 0.8, "ty": [0, 0.2, 0.4, 0.6, 0.8],
                "ylabel": "R² du prix au m²",
                "categories": [{"nom": e_, "long": s_} for s_, e_ in etapes],
                "series": [{"nom": "gradient boosting", "c": BLEU, "v": [net(v_) for v_ in gb]},
                           {"nom": "réseau de neurones (MLP)", "c": "#8a6fd1",
                            "v": [net(v_) for v_ in nn]}]}
        if not np.isnan(nomme):
            spec["extra"] = {"nom": "gradient boosting, informations nommées", "c": "#1baf7a",
                             "v": float(nomme), "etiquette": "+C + infos nommées",
                             "long": "A + A' + B + C + informations nommées"}
        graphique(spec, 310)
        st.caption(
            "Jeu égal ; le réseau de neurones exploite un peu mieux texte et photos. "
            "Barre verte : 30 informations nommées font mieux que les vecteurs bruts.")


@FRAGMENT
def section_effets_annonces():
    with carte("ann_effets"):
        if not tuile("ann_effets", "Ce qui fait monter ou baisser le prix",
                     "écart au prix attendu (caractéristiques + emplacement) expliqué "
                     "par des informations nommées · IC 95 %", "±"):
            return
        e = lire_annonces("SELECT * FROM effets_ecarts")
        meta = lire_annonces("SELECT * FROM ecarts_meta")
        if e.empty:
            st.info(MSG_MODELES_ANNONCES); return
        e = e.sort_values("effet_pct")
        # par défaut : effets significatifs ou d'au moins 1 % ; le reste sur demande
        notable = (e.p_valeur < 0.05) | (e.effet_pct.abs() >= 1)
        n_masques = int((~notable).sum())
        tout_voir = n_masques > 0 and st.toggle(
            f"Afficher aussi les {n_masques} informations sans effet notable",
            value=False, key="effets_tout")
        if not tout_voir:
            e = e[notable]
        signif = e.p_valeur < 0.05
        groupes_vus = set(e.groupe[signif])
        graphique({
            "type": "barres", "libelle": 340, "valeur": 66,
            "legende": [{"nom": g_, "c": c_} for g_, c_ in COULEURS_GROUPE.items() if g_ in groupes_vus]
                       + ([{"nom": "non significatif (p ≥ 5 %)", "c": NEUTRE}] if (~signif).any() else []),
            "groupes": [{"c": NEUTRE, "lignes": [
                {"nom": l_.libelle, "v": float(l_.effet_pct), "lo": float(l_.ic_bas_pct),
                 "hi": float(l_.ic_haut_pct), "txt": pct(l_.effet_pct / 100, signe=True, d=1),
                 "c": COULEURS_GROUPE[l_.groupe] if l_.p_valeur < 0.05 else NEUTRE,
                 "doux": bool(l_.p_valeur >= 0.05),
                 "bulle": [["effet sur le prix", pct(l_.effet_pct / 100, signe=True, d=1)],
                           ["intervalle de confiance à 95 %",
                            f"{pct(l_.ic_bas_pct / 100, signe=True, d=1)} à "
                            f"{pct(l_.ic_haut_pct / 100, signe=True, d=1)}"],
                           ["information tirée de", l_.groupe]]}
                for l_ in e.iloc[::-1].itertuples()]}],
            "xlabel": "effet sur le prix, à caractéristiques et emplacement égaux · trait fin : "
                      "intervalle de confiance à 95 %"}, 29 * len(e) + 62)
        if not meta.empty:
            m = meta.iloc[0]
            st.caption(
                ("Effets significatifs ou d'au moins 1 %. " if not tout_voir else "") +
                f"Ces informations expliquent {m.r2_ecart_cv * 100:.0f} % de l'écart au "
                f"prix attendu. « Lumineux » écrit dans l'annonce n'a aucun effet.")


@st.cache_data(show_spinner=False)
def annonce_par_defaut():
    """(arrondissement, annonce) affichés à l'ouverture de l'explorateur : l'annonce
    dont l'écart au prix attendu est le mieux expliqué (décote la plus forte venant
    d'informations nommées), parmi les 40-100 m² bien illustrés. Sans cela, la
    première de la liste était un studio de 9 m² du 1er."""
    a = lire_annonces(
        "SELECT a.id_annonce, a.arrondissement, e.ecart_explique_pct, "
        "e.ecart_inexplique_pct FROM annonces a JOIN ecarts_annonces e USING (id_annonce) "
        "JOIN (SELECT id_annonce FROM photos GROUP BY id_annonce HAVING COUNT(*) >= 8) "
        "USING (id_annonce) "
        "WHERE a.surface BETWEEN 40 AND 100 AND ABS(e.ecart_inexplique_pct) <= 6")
    if a.empty:
        return None
    c = a.loc[a.ecart_explique_pct.idxmin()]
    return int(c.arrondissement), str(c.id_annonce)      # identifiant : texte en base


@FRAGMENT
def section_explorer_annonce():
    with carte("ann_explorer"):
        if not tuile("ann_explorer", "Explorer une annonce",
                     "prix affiché, prix attendu et ce qui explique l'écart", "⌕"):
            return
        a = lire_annonces("SELECT a.id_annonce, a.arrondissement, a.titre, a.prix, "
                          "a.surface, a.nb_pieces, a.etage, a.dpe, a.ascenseur, a.balcon, "
                          "a.cave, a.description, e.prix_attendu, e.ecart_pct "
                          "FROM annonces a JOIN ecarts_annonces e USING (id_annonce) "
                          "ORDER BY a.arrondissement, a.prix")
        if a.empty:
            st.info(MSG_MODELES_ANNONCES); return
        defaut = annonce_par_defaut() or (None, None)   # une annonce parlante d'abord
        arrs = [int(v) for v in sorted(a.arrondissement.unique())]
        f1, f2 = st.columns([1, 3])
        arr = f1.selectbox("Arrondissement", arrs,
                           index=arrs.index(defaut[0]) if defaut[0] in arrs else 0,
                           format_func=lambda v: f"Paris {v}e" if v > 1 else "Paris 1er",
                           key="ann_arr")
        sous = a[a.arrondissement == arr]
        libelles = {r.id_annonce: f"{r.nb_pieces:.0f} p. · {r.surface:.0f} m² · "
                    f"{r.prix / 1000:,.0f} k€ ({r.ecart_pct:+.0f} %) — "
                    f"{str(r.titre)[:55]}".replace(",", " ")
                    for r in sous.itertuples()}
        ids = list(libelles)
        choix = f2.selectbox("Annonce (écart au prix attendu entre parenthèses)", ids,
                             index=ids.index(defaut[1]) if defaut[1] in ids else 0,
                             format_func=libelles.get, key="ann_id")
        r = sous.set_index("id_annonce").loc[choix]
        photos = sources_photos(choix)
        if photos:
            galerie(photos)
        g, d = st.columns([1, 1.4])
        with g:
            grand = f"color:{TEXTE};font-weight:500;line-height:1.1;margin:0 0 10px"
            ecart = r.prix / r.prix_attendu - 1
            euros = lambda v: f"{v:,.0f} €".replace(",", " ")      # noqa: E731
            st.markdown(
                f'<p class="sub" style="margin:0">Prix affiché</p>'
                f'<p style="{grand};font-size:34px">{euros(r.prix)}</p>'
                f'<p class="sub" style="margin:0">Prix attendu (caractéristiques, '
                f'équipements, emplacement)</p><p style="{grand};font-size:26px">'
                f'{euros(r.prix_attendu)} <span style="font-size:15px;color:'
                f'{"#1baf7a" if ecart < 0 else "#e07a4a"}">affiché {ecart:+.0%}</span>'
                f'</p>', unsafe_allow_html=True)
            dvf = estimation_dvf(choix)
            if dvf is not None:
                st.markdown(f'<p class="sub" style="margin:0">Prix de vente estimé par '
                            f'le modèle DVF</p><p style="{grand};font-size:22px">'
                            f'{dvf:,.0f} €</p>'.replace(",", " "), unsafe_allow_html=True)
            st.caption(f"{r.surface:.0f} m² · étage {r.etage:.0f} · DPE {r.dpe} · "
                       f"{'ascenseur' if r.ascenseur else 'sans ascenseur'}"
                       f"{' · balcon' if r.balcon else ''}{' · cave' if r.cave else ''}")
        with d:
            st.markdown('<p class="grp">Ce qui explique l\'écart</p>',
                        unsafe_allow_html=True)
            c = lire_annonces("SELECT c.variable, c.contribution_log, e.libelle, e.groupe "
                              "FROM contributions_ecarts c JOIN effets_ecarts e "
                              "USING (variable) WHERE id_annonce = ?", (choix,))
            ecart_log = np.log(r.prix / r.prix_attendu)
            c = c[c.contribution_log.abs() >= 0.005].sort_values("contribution_log")
            reste = ecart_log - c.contribution_log.sum()
            lignes = pd.concat([c[["libelle", "contribution_log", "groupe"]],
                                pd.DataFrame([{"libelle": "Inexpliqué (vendeur, "
                                               "négociation, ce que l'annonce ne dit pas)",
                                               "contribution_log": reste,
                                               "groupe": "reste"}])])
            # libellés entiers, sur deux lignes au besoin (ils étaient coupés net)
            graphique({
                "type": "barres", "anime": False, "libelle": 290, "valeur": 62,
                "groupes": [{"c": GRIS, "lignes": [
                    {"nom": l_, "v": float(v_), "txt": pct(v_ / 100, signe=True, d=1),
                     "c": COULEURS_GROUPE.get(g_, GRIS), "fort": g_ == "reste"}
                    for l_, v_, g_ in zip(lignes.libelle, np.expm1(lignes.contribution_log) * 100,
                                          lignes.groupe)]}],
                "xlabel": "contribution à l'écart entre prix affiché et prix attendu"},
                # hauteur au plus juste : 26 px par ligne, +9 px quand le libellé
                # passe sur deux lignes (plus de 47 caractères), + la légende de l'axe
                26 * len(lignes) + 9 * int((lignes.libelle.str.len() > 47).sum()) + 36)
        with st.expander("Description de l'annonce"):
            st.write(r.description)
        rep = representativite()
        au_dessus = (f"environ {(rep.annonces / rep.dvf - 1).mean() * 100:.0f} % au-dessus "
                     if not rep.empty else "un peu au-dessus ")
        st.caption("Prix attendu hors échantillon, sans texte ni photos. Le modèle DVF "
                   f"estime un prix de vente ; les prix affichés sont {au_dessus}des "
                   "ventes, à arrondissement égal (voir 3.1).")


@FRAGMENT
def section_bonnes_affaires():
    with carte("ann_affaires"):
        if not tuile("ann_affaires", "Détecteur de bonnes affaires",
                     "nettement sous le prix attendu, et sans raison visible dans "
                     "l'annonce · validation croisée", "★"):
            return
        a = lire_annonces("SELECT a.id_annonce, a.arrondissement, a.surface, a.url, "
                          "e.prix, e.prix_attendu, e.ecart_pct, e.ecart_explique_pct, "
                          "e.ecart_inexplique_pct FROM annonces a "
                          "JOIN ecarts_annonces e USING (id_annonce)")
        if a.empty:
            st.info(MSG_MODELES_ANNONCES); return
        seuil = st.slider("Écart inexpliqué maximal", -40, -5, -20, format="%d %%",
                          key="ann_seuil")
        bon = a.ecart_inexplique_pct <= seuil
        explique = (a.ecart_pct <= seuil) & ~bon
        g, d = st.columns([1.2, 1])
        with g:
            dom = [float(min(a.prix_attendu.min(), a.prix.min())) * 0.93,
                   float(max(a.prix_attendu.max(), a.prix.max())) * 1.07]
            graphique({
                "type": "nuage", "anime": False, "log": True,
                "x": [round(float(v_)) for v_ in a.prix_attendu],
                "plans": [{"y": [round(float(v_)) for v_ in a.prix]}],
                "cat": [2 if b_ else 1 if e_ else 0 for b_, e_ in zip(bon, explique)],
                "categories": [
                    {"nom": "", "c": GRIS, "r": 1.7, "a": 0.4},
                    {"nom": "sous le prix attendu, mais expliqué (à rénover, loué…)",
                     "c": "#d99a2b", "r": 2.6, "a": 0.9},
                    {"nom": f"candidates ({int(bon.sum())})", "c": "#1baf7a", "r": 3.3, "a": 0.95}],
                "dom": dom,
                "ticks": [v for v in (50e3, 100e3, 200e3, 500e3, 1e6, 2e6, 5e6, 1e7)
                          if dom[0] <= v <= dom[1]],
                "div": 1000, "dec": 0, "unite": "k€", "nx": "prix attendu", "ny": "prix affiché",
                "xlabel": "prix attendu (k€)", "ylabel": "prix affiché (k€)",
                "diag": "prix affiché = prix attendu",
                **({} if EN_LIGNE else {"infos": [
                    f"Paris {int(ar_)}e · {s_:.0f} m²"
                    for ar_, s_ in zip(a.arrondissement, a.surface)]}),
            }, 400)
        with d:
          if EN_LIGNE:
            # version publique : la répartition des candidates, pas les annonces
            par_arr = a[bon].arrondissement.value_counts().head(8)
            graphique({"type": "barres", "libelle": 150, "valeur": 40,
                       "entete": "Où sont les candidates ? <span>— arrondissements</span>",
                       "groupes": [{"c": "#1baf7a", "lignes": [
                           {"nom": f"Paris {NOMS_ARR.get(int(k), k)}", "v": int(v_),
                            "txt": str(int(v_))} for k, v_ in par_arr.items()]}]}, 400)
          else:
            top = a[bon].nsmallest(10, "ecart_inexplique_pct")
            lignes = "".join(
                f'<tr><td style="padding:3px 6px 3px 0">{NOMS_ARR.get(int(t.arrondissement), t.arrondissement)}</td>'
                f'<td>{t.surface:.0f} m²</td>'
                f'<td style="text-align:right">{t.prix / 1000:,.0f} k€</td>'
                f'<td style="text-align:right">{pct(t.ecart_pct / 100, True)}</td>'
                f'<td style="text-align:right;color:#1baf7a">'
                f'{pct(t.ecart_inexplique_pct / 100, True)}</td>'
                f'<td style="text-align:right"><a href="{t.url}" target="_blank" '
                f'style="color:{BLEU2}">voir</a></td></tr>'.replace(",", " ")
                for t in top.itertuples())
            st.markdown(
                f'<table style="font-size:11.5px;color:{DOUX};width:100%">'
                f'<tr style="color:{TEXTE3}"><td>arr.</td><td>surface</td>'
                f'<td style="text-align:right">affiché</td><td style="text-align:right">'
                f'écart</td><td style="text-align:right">inexpliqué</td><td></td></tr>'
                f'{lignes}</table>', unsafe_allow_html=True)
        st.caption(
            f"{explique.sum()} annonces sous le seuil ont une explication (à rénover, "
            f"vendu loué…). Restent {bon.sum()} candidates, à vérifier sur l'annonce.")


# ---------------------------------------------------------------------------
# 6. MISE EN PAGE
# ---------------------------------------------------------------------------
# 7. ONGLET 4 — ASSISTANT DE PRICING (agent conversationnel + pricer annonces)
# ---------------------------------------------------------------------------
# L'assistant (un modèle de langue Claude, via l'API) ne calcule AUCUN prix : il
# pose les questions, remplit la fiche par un outil, et commente ce que renvoie
# le pricer (gradient boosting entraîné sur les annonces). La fiche reste
# modifiable à la main ; sans clé API, elle sert de pricer classique.
sys.path.insert(0, str(Path(__file__).parent / "annonces"))
try:
    import pricer_annonces as pa                                    # noqa: E402
except Exception:                                    # module absent : onglet inactif
    pa = None

MODELE_LLM_DEFAUT = "claude-haiku-5-5"
# Prix publics par million de jetons (entrée, sortie), en dollars, pour l'affichage
# du coût de la session. À vérifier sur la Console Anthropic.
TARIFS_LLM = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.0, 10.0)}
ETAPES_MAX_OUTIL = 4         # appels d'outil enchaînés au plus par réponse
NOMS_ARR = {i: ("1er" if i == 1 else f"{i}e") for i in range(1, 21)}
CHAMPS_BOOL = {"ascenseur": "Ascenseur", "dernier_etage": "Dernier étage",
               "cave": "Cave", "balcon": "Balcon", "terrasse": "Terrasse",
               "jardin": "Jardin", "parking": "Parking", "gardien": "Gardien",
               "calme": "Calme"}
OUI_NON = ["inconnu", "oui", "non"]
DPE_CHOIX = ["inconnu", "A", "B", "C", "D", "E", "F", "G"]


def secret(nom, defaut=None):
    """st.secrets sans planter si .streamlit/secrets.toml n'existe pas."""
    try:
        return st.secrets.get(nom, defaut)
    except Exception:
        import os
        return os.environ.get(nom, defaut)


@st.cache_resource(show_spinner="Chargement du pricer des annonces…")
def charger_pricer():
    if pa is None or not pa.FICHIER_PRICER.exists():
        return None
    return joblib.load(pa.FICHIER_PRICER)


@st.cache_resource(show_spinner="Chargement de CamemBERT (une fois par session)…")
def charger_camembert(nom_modele):
    try:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(nom_modele, device="cpu")
        m.max_seq_length = min(512, m.max_seq_length or 512)
        return m
    except Exception:
        return None


@st.cache_data(show_spinner="Lecture de la description par CamemBERT…")
def vecteur_description(texte, nom_modele):
    m = charger_camembert(nom_modele)
    if m is None:
        return None
    v = m.encode([pa.preparer_description(texte)], normalize_embeddings=True,
                 convert_to_numpy=True)[0]
    return v.astype(float).tolist()


try:
    import photos_bien as pb                                        # noqa: E402
except Exception:                     # CLIP ou modules photos absents : option masquée
    pb = None


@st.cache_data(show_spinner=False)
def reference_photos():
    """Moyennes et effets des photos d'annonces (None si indisponible)."""
    if pb is None or not pb.FICHIER_PAR_PHOTO.exists():
        return None
    try:
        return pb.reference()
    except Exception as e:
        print("Photos — référence indisponible :", e, flush=True)
        return None


@st.cache_resource(show_spinner="Chargement de CLIP (une fois par session)…")
def charger_clip():
    try:
        return pb.charger_clip()
    except Exception as e:
        print("Photos — CLIP indisponible :", e, flush=True)
        return None


@st.cache_data(show_spinner="Lecture des photos par CLIP…")
def lire_photos(contenus):
    m = charger_clip()
    return None if m is None else pb.analyser(m, list(contenus))


def cle_photos():
    return f"photos_bien_{st.session_state.get('photos_nonce', 0)}"


def photos_de_la_fiche():
    fichiers = st.session_state.get(cle_photos()) or []
    if not fichiers or reference_photos() is None:
        return None
    ph = lire_photos(tuple(f.getvalue() for f in fichiers[:pb.NB_PHOTOS_MAX]))
    return ph if ph is not None and len(ph) else None


def localiser_adresse(adresse):
    """Adresse -> (arrondissement, variables d'emplacement, libellé) ou erreur."""
    g = geocoder_ban(adresse if "paris" in adresse.lower() else adresse + ", Paris")
    if g is None:
        return None, None, "adresse introuvable (ou pas de réseau)"
    lat, lon, ville, code = g
    code = str(code)
    if not code.startswith("751") or len(code) != 5:
        return None, None, f"« {ville} » n'est pas dans Paris : le modèle ne couvre que Paris"
    arr = int(code[-2:])
    com = lire_sql("SELECT p95_dist_station FROM communes WHERE "
                   "CAST(code_commune AS TEXT) = ?", (code,))
    if com.empty:
        return arr, None, "arrondissement sans référence DVF"
    emp = variables_emplacement(lat, lon, float(com.p95_dist_station.iloc[0]))
    return arr, emp, f"{NOMS_ARR[arr]} arrondissement"


# ---------------------------------------------------------------- la fiche
CLE_FICHE = "af_"


def fiche_vers_etat(maj):
    """Écrit des valeurs (venant de l'assistant) dans les widgets de la fiche.

    Appelé AVANT la création des widgets dans l'exécution en cours : Streamlit
    l'autorise et les widgets affichent directement les nouvelles valeurs.
    """
    for k, v in maj.items():
        if v is None:
            continue
        if k in CHAMPS_BOOL:
            st.session_state[CLE_FICHE + k] = "oui" if v else "non"
        elif k == "dpe":
            st.session_state[CLE_FICHE + k] = str(v).upper() if str(v).upper() in "ABCDEFG" else "inconnu"
        elif k == "arrondissement":
            if 1 <= int(v) <= 20:
                st.session_state[CLE_FICHE + k] = int(v)
        elif k in ("surface", "surface_exterieure"):
            st.session_state[CLE_FICHE + k] = float(v)
        elif k in ("nb_pieces", "nb_chambres", "etage"):
            st.session_state[CLE_FICHE + k] = int(v)
        elif k in ("adresse", "description"):
            st.session_state[CLE_FICHE + k] = str(v)


def etat_vers_fiche():
    """Valeurs actuelles des widgets -> fiche brute (None = inconnu)."""
    s = st.session_state
    f = {}
    for k in ("surface", "nb_pieces", "nb_chambres", "etage", "surface_exterieure"):
        f[k] = s.get(CLE_FICHE + k)
    for k in CHAMPS_BOOL:
        v = s.get(CLE_FICHE + k, "inconnu")
        f[k] = None if v == "inconnu" else (v == "oui")
    d = s.get(CLE_FICHE + "dpe", "inconnu")
    f["dpe"] = None if d == "inconnu" else d
    f["arrondissement"] = s.get(CLE_FICHE + "arrondissement")
    f["adresse"] = (s.get(CLE_FICHE + "adresse") or "").strip()
    f["description"] = (s.get(CLE_FICHE + "description") or "").strip()
    return f


def calculer(fiche, pricer):
    """Estimation de la fiche, ou (None, message) s'il manque l'essentiel."""
    emp, lieu, alerte = None, None, None
    arr = fiche.get("arrondissement")
    if fiche.get("adresse"):
        arr_adr, emp, lieu = localiser_adresse(fiche["adresse"])
        if arr_adr is None:
            alerte, emp = lieu, None
        else:
            if arr and arr != arr_adr:
                alerte = f"l'adresse est dans le {NOMS_ARR[arr_adr]} : arrondissement corrigé"
            arr = arr_adr
    if not arr or not fiche.get("surface"):
        return None, alerte or "il faut au moins l'arrondissement et la surface", arr
    vec, desc = None, fiche.get("description", "")
    if desc and pa.nombre_mots(desc) >= pa.MOTS_MIN_DESCRIPTION:
        vec = vecteur_description(desc, pricer["modele_texte"])
    biens = {k: fiche.get(k) for k in pa.CHAMPS_BIEN}
    biens["surface"] = float(fiche["surface"])
    r = pa.estimer(pricer, biens, arr, emplacement=emp,
                   vecteur_texte=np.array(vec) if vec is not None else None)
    r["arrondissement"], r["lieu"], r["alerte"] = arr, lieu, alerte
    r["description_utilisee"] = vec is not None
    # Photos (facultatif) : effets mesurés sur les annonces, appliqués au prix
    r["photos"] = None
    ph = photos_de_la_fiche()
    if ph is not None:
        a = pb.ajustement(ph, reference_photos())
        f = float(np.exp(a["effet_log"]))
        r["contributions"]["Photos (CLIP)"] = r["prix"] * (f - 1)
        r["prix"] *= f
        r["prix_m2"] *= f
        r["fourchette_50"] = tuple(x * f for x in r["fourchette_50"])
        r["fourchette_80"] = tuple(x * f for x in r["fourchette_80"])
        r["photos"] = a
    return r, None, arr


def resume_estimation(r):
    """Ce que l'assistant reçoit de l'outil : chiffres arrondis, rien d'autre."""
    k = lambda x: int(round(x / 1000) * 1000)
    return {
        "prix_affiche_attendu": k(r["prix"]),
        "prix_m2": int(round(r["prix_m2"], -1)),
        "une_annonce_sur_deux_entre": [k(r["fourchette_50"][0]), k(r["fourchette_50"][1])],
        "huit_annonces_sur_dix_entre": [k(r["fourchette_80"][0]), k(r["fourchette_80"][1])],
        "appartement_de_reference": {
            "description": (f"appartement typique du {NOMS_ARR[r['arrondissement']]} de "
                            f"{r['reference']['surface']:.0f} m², {r['reference']['nb_pieces']} "
                            f"pièces, étage {r['reference']['etage']}, "
                            f"{'avec' if r['reference']['ascenseur'] else 'sans'} ascenseur, "
                            f"DPE {r['reference']['dpe']}"),
            "prix": k(r["prix_reference"])},
        "ce_qui_fait_l_ecart_en_euros": {g: int(round(v, -2))
                                         for g, v in r["contributions"].items()},
        "prix_median_m2_des_annonces_de_l_arrondissement": int(round(r["mediane_arr_m2"], -1)),
        "champs_inconnus_remplaces_par_la_reference": r["champs_completes"],
        "description_prise_en_compte": r["description_utilisee"],
        "photos": (None if not r.get("photos") else {
            "nombre": r["photos"]["nb_photos"],
            "ce_que_clip_voit": {d["libelle"]: d["lecture"]
                                 for d in r["photos"]["detail"]}}),
        "alerte": r["alerte"],
    }


# ---------------------------------------------------------------- l'agent
OUTIL_FICHE = {
    "name": "mettre_a_jour_fiche",
    "description": (
        "Enregistre dans la fiche du bien les informations données par "
        "l'utilisateur, puis renvoie l'estimation recalculée par le modèle de "
        "prix (gradient boosting entraîné sur 4 633 annonces immobilières de Paris). "
        "N'envoyer que les champs nouveaux ou corrigés. À appeler dès que "
        "l'utilisateur donne une information."),
    "input_schema": {
        "type": "object",
        "properties": {
            "arrondissement": {"type": "integer", "minimum": 1, "maximum": 20},
            "adresse": {"type": "string",
                        "description": "rue et numéro si donnés, dans Paris"},
            "surface": {"type": "number", "description": "surface habitable en m²"},
            "nb_pieces": {"type": "integer"},
            "nb_chambres": {"type": "integer"},
            "etage": {"type": "integer", "description": "0 = rez-de-chaussée"},
            "ascenseur": {"type": "boolean"},
            "dernier_etage": {"type": "boolean"},
            "cave": {"type": "boolean"}, "balcon": {"type": "boolean"},
            "terrasse": {"type": "boolean"}, "jardin": {"type": "boolean"},
            "parking": {"type": "boolean"}, "gardien": {"type": "boolean"},
            "calme": {"type": "boolean"},
            "surface_exterieure": {"type": "number",
                                   "description": "m² de balcon, terrasse ou jardin"},
            "dpe": {"type": "string", "enum": list("ABCDEFG")},
            "description": {
                "type": "string",
                "description": (
                    "Description du bien rédigée comme un paragraphe d'annonce "
                    "immobilière, en reprenant UNIQUEMENT ce que l'utilisateur a "
                    "dit (état, rénovation, luminosité, vue, cachet, travaux…). "
                    "Réécrire le paragraphe complet à chaque nouvelle information "
                    "qualitative. Ne rien inventer, aucun prix.")},
        },
    },
}

CONSIGNES_AGENT = """Tu t'appelles Bob, l'assistant de pricing d'une application de projet de fin \
de formation en IA (CentraleSupélec). Tu aides à estimer le prix AFFICHÉ attendu \
d'un appartement à Paris, en tutoyant l'utilisateur, en français. Ton : sympathique, un brin d'humour \
d'agent immobilier, mais toujours bref et précis.

Règles :
- Pose UNE question à la fois, courte. Ordre à suivre : 1) emplacement (adresse \
ou arrondissement) ; 2) surface, nombre de pièces ET nombre de chambres, demandés \
ensemble dans la même question ; 3) étage et ascenseur ; 4) état du bien et ses \
qualités ; 5) extérieurs et annexes (cave, parking, balcon…) ; 6) DPE.
- Si l'utilisateur ne donne qu'une partie (par exemple la surface sans les \
pièces), redemande tout de suite ce qui manque avant de passer à la suite.
- L'outil renvoie « questions_restantes » : ne fais pas le récapitulatif final \
tant que la liste n'est pas vide, sauf si l'utilisateur dit qu'il ne sait pas \
ou veut s'arrêter.
- Dès que l'utilisateur donne une information, appelle l'outil \
mettre_a_jour_fiche avec les champs concernés. Si une réponse est ambiguë, \
demande une précision au lieu de deviner.
- Tu ne calcules ni n'inventes JAMAIS de prix : tu cites uniquement les chiffres \
renvoyés par l'outil, arrondis au millier d'euros.
- Quand l'outil renvoie une estimation, donne-la en une phrase avec la fourchette \
« une annonce sur deux », puis pose la question suivante. Cite au plus un ou deux \
éléments de « ce qui fait l'écart ».
- Les informations inconnues sont remplacées par celles d'un appartement typique \
de l'arrondissement : dis-le si l'utilisateur demande pourquoi un champ ne compte pas.
- Quand la fiche est complète ou que l'utilisateur veut s'arrêter, fais un \
récapitulatif : prix, fourchette, les 3 contributions les plus fortes, et rappelle \
qu'il s'agit d'un prix d'annonce (pas un prix de vente signé) estimé par un modèle \
dont une annonce sur deux tombe à moins de 9 % environ.
- Réponses de 3 phrases au plus, sans titres ni listes, sauf pour le récapitulatif.
- Les photos sont FACULTATIVES : une fois la fiche complète, propose une seule \
fois d'en déposer dans la fiche (à droite) pour affiner, sans insister. Si \
l'outil renvoie « photos », commente en une phrase ce que CLIP y voit.
- Hors sujet (autre ville, maison, location) : explique poliment que le modèle \
ne couvre que les appartements à vendre à Paris.

Le premier message, déjà affiché, demandait où se trouve l'appartement."""

ACCUEIL = ("Salut, moi c'est **Bob** ! Je vais estimer le prix d'un appartement parisien en "
           "quelques questions. Pour commencer : **où se trouve-t-il ?** Une adresse, "
           "une rue ou juste l'arrondissement.")


def client_llm():
    cle = secret("ANTHROPIC_API_KEY")
    if not cle:
        return None, "clé absente"
    try:
        import anthropic
    except ImportError:
        return None, "bibliothèque anthropic absente"
    return anthropic.Anthropic(api_key=cle), None


QUESTIONS = [  # (champs, libellé) dans l'ordre où l'assistant doit les poser
    (("arrondissement",), "emplacement"),
    (("surface", "nb_pieces", "nb_chambres"), "surface, pièces et chambres"),
    (("etage", "ascenseur"), "étage et ascenseur"),
    (("description",), "état et qualités du bien"),
    (("cave", "parking", "balcon", "terrasse"), "extérieurs et annexes"),
    (("dpe",), "DPE"),
]


def questions_restantes(fiche):
    vide = lambda v: v is None or v == ""
    return [lib for champs, lib in QUESTIONS
            if any(vide(fiche.get(c)) for c in champs)]


def executer_outil(entree, pricer):
    fiche_vers_etat(entree)
    r, manque, arr = calculer(etat_vers_fiche(), pricer)
    if arr:                       # arrondissement déduit de l'adresse
        st.session_state[CLE_FICHE + "arrondissement"] = int(arr)
    complete = etat_vers_fiche()
    fiche = {k: v for k, v in complete.items() if v not in (None, "")}
    restantes = questions_restantes(complete)
    if r is None:
        return {"fiche": fiche, "estimation": None, "manque": manque,
                "questions_restantes": restantes}
    return {"fiche": fiche, "estimation": resume_estimation(r),
            "questions_restantes": restantes}


def blocs_pour_historique(contenu):
    """Blocs de réponse -> format minimal accepté en entrée par l'API.

    On ne renvoie que les champs documentés (type, text / id, name, input) : les
    objets de la bibliothèque portent des champs de sortie que l'API peut refuser
    en entrée, et un bloc de texte vide ou fait d'espaces est rejeté
    (BadRequestError sur TOUTES les requêtes suivantes de la conversation).
    """
    out = []
    for b in contenu:
        if b.type == "text" and (b.text or "").strip():
            out.append({"type": "text", "text": b.text})
        elif b.type == "tool_use":
            out.append({"type": "tool_use", "id": b.id, "name": b.name,
                        "input": b.input})
    return out or [{"type": "text", "text": "…"}]


def repondre(client, pricer, modele_llm):
    """Fait parler l'agent jusqu'à une réponse texte (outil appelé au besoin)."""
    s = st.session_state
    systeme = (CONSIGNES_AGENT + "\n\nFiche actuelle (l'utilisateur a pu la modifier "
               "à la main) : " + json.dumps(
                   {k: v for k, v in etat_vers_fiche().items() if v not in (None, "")},
                   ensure_ascii=False))
    for _ in range(ETAPES_MAX_OUTIL + 1):
        rep = client.messages.create(model=modele_llm, max_tokens=700, system=systeme,
                                     tools=[OUTIL_FICHE], messages=s["chat_api"])
        s["jetons"][0] += rep.usage.input_tokens
        s["jetons"][1] += rep.usage.output_tokens
        s["chat_api"].append({"role": "assistant",
                              "content": blocs_pour_historique(rep.content)})
        appels = [b for b in rep.content if b.type == "tool_use"]
        if not appels:
            texte = "".join(b.text for b in rep.content if b.type == "text").strip()
            return texte
        resultats = []
        for b in appels:
            sortie = executer_outil(b.input, pricer)
            s["appels_outil"].append({"entree": b.input, "sortie": sortie})
            resultats.append({"type": "tool_result", "tool_use_id": b.id,
                              "content": json.dumps(sortie, ensure_ascii=False,
                                                    default=str)})
        s["chat_api"].append({"role": "user", "content": resultats})
    return "Je n'ai pas réussi à terminer le calcul, peux-tu reformuler ?"


def reinitialiser_assistant():
    for k in list(st.session_state):
        if k.startswith(CLE_FICHE):
            del st.session_state[k]
    st.session_state["chat_api"] = []
    st.session_state["photos_nonce"] = st.session_state.get("photos_nonce", 0) + 1
    st.session_state["chat_affiche"] = [("assistant", ACCUEIL)]
    st.session_state["appels_outil"] = []
    st.session_state["jetons"] = [0, 0]
    st.session_state["derniere_erreur"] = None


def zone_conversation(pricer):
    s = st.session_state
    if "chat_affiche" not in s:
        reinitialiser_assistant()
    modele_llm = secret("ANTHROPIC_MODEL", MODELE_LLM_DEFAUT)
    client, raison = client_llm()
    with carte("bob_conversation"):
        h1, h2 = st.columns([3, 1])
        with h1:
            st.markdown('<p class="tt-t">✦ Bob · assistant de pricing</p><p class="tt-s">'
                        'une question à la fois · remplit la fiche · appelle le modèle '
                        'de prix</p>', unsafe_allow_html=True)
        with h2:
            if st.button("Nouvelle estimation", key="as_reset", type="secondary",
                         width="stretch"):
                reinitialiser_assistant()
                try:
                    st.rerun(scope="fragment")
                except Exception:
                    st.rerun()
        fil = st.container(height=420, border=False)
        if EN_LIGNE:
            fil.info(
                "**Bob n'est pas opérationnel dans la version en ligne** : il converse "
                "grâce à l'API Claude, branchée seulement dans la version locale du projet. "
                "Le pricer, lui, fonctionne : remplis la fiche à droite (adresse, surface, "
                "étage, état…) pour obtenir un prix, une fourchette et ce qui le fait "
                "monter ou baisser 😊", icon=":material/info:")
            return
        if client is None:
            fil.info(
                "Bob a besoin d'une clé API Claude (" + raison + "). Mets-la "
                "dans le fichier `secrets.toml` du dossier `.streamlit` de ton profil "
                "Windows (hors Google Drive), avec la ligne  "
                "`ANTHROPIC_API_KEY = \"sk-ant-…\"`, puis relance l'appli. "
                "En attendant, la fiche à droite fonctionne comme un pricer classique.")
            return
        question = st.chat_input("Réponds librement, ex. « 3e sans ascenseur, refait à neuf »",
                                 key="as_saisie")
        avatar = {"assistant": ":material/auto_awesome:", "user": ":material/person:"}
        with fil:
            for role, texte in s["chat_affiche"]:
                with st.chat_message(role, avatar=avatar[role]):
                    st.markdown(texte)
            if question:
                # la question s'affiche tout de suite, la réponse arrive dans sa bulle
                with st.chat_message("user", avatar=avatar["user"]):
                    st.markdown(question)
                n0 = len(s["chat_api"])
                s["chat_api"].append({"role": "user", "content": question})
                with st.chat_message("assistant", avatar=avatar["assistant"]):
                    bulle = st.empty()
                    bulle.markdown('<span class="pense">Bob réfléchit'
                                   '<i>.</i><i>.</i><i>.</i></span>',
                                   unsafe_allow_html=True)
                    try:
                        texte = repondre(client, pricer, modele_llm)
                    except Exception as e:             # réseau, clé invalide, quota…
                        s["chat_api"] = s["chat_api"][:n0]   # historique cohérent
                        detail = getattr(e, "message", None) or str(e)
                        s["derniere_erreur"] = f"{type(e).__name__} : {detail}"
                        print("Assistant de pricing —", s["derniere_erreur"], flush=True)
                        texte = (f"⚠ L'API n'a pas répondu ({type(e).__name__}). "
                                 "Réessaie ; le détail est sous la discussion.")
                    bulle.markdown(texte)
                s["chat_affiche"] += [("user", question), ("assistant", texte)]
        prix = TARIFS_LLM.get(modele_llm)
        cout = (f" · ≈ {(s['jetons'][0] * prix[0] + s['jetons'][1] * prix[1]) / 1e6:.4f} $"
                .replace(".", ",") if prix else "")
        st.caption(f"{modele_llm} · {milliers(s['jetons'][0])} jetons envoyés, "
                   f"{milliers(s['jetons'][1])} reçus{cout} cette session")
        if s.get("derniere_erreur"):
            with st.expander("Détail de la dernière erreur de l'API"):
                st.code(s["derniere_erreur"][:1500], language=None)
        if s["appels_outil"]:
            with st.expander("Dernier appel d'outil (ce que Bob a envoyé au modèle)"):
                st.json(s["appels_outil"][-1]["entree"])


def zone_fiche(pricer):
    s = st.session_state
    p = CLE_FICHE
    with carte("bob_fiche"):
        st.markdown('<p class="tt-t">Fiche du bien</p><p class="tt-s">remplie par '
                    "Bob ou à la main · « inconnu » = comme l'appartement "
                    "typique de l'arrondissement</p>", unsafe_allow_html=True)
        c1, c2 = st.columns([1, 2])
        c1.selectbox("Arrondissement", list(NOMS_ARR), format_func=NOMS_ARR.get,
                     index=None, placeholder="choisir", key=p + "arrondissement")
        c2.text_input("Adresse (facultatif)", key=p + "adresse",
                      placeholder="ex. 12 rue Oberkampf")
        c1, c2, c3, c4 = st.columns(4)
        c1.number_input("Surface (m²)", min_value=9.0, max_value=400.0, step=1.0,
                        value=None, format="%.0f", key=p + "surface")
        c2.number_input("Pièces", min_value=1, max_value=12, step=1, value=None,
                        key=p + "nb_pieces")
        c3.number_input("Chambres", min_value=0, max_value=10, step=1, value=None,
                        key=p + "nb_chambres")
        c4.number_input("Étage", min_value=0, max_value=40, step=1, value=None,
                        key=p + "etage")
        c1, c2, c3 = st.columns(3)
        c1.selectbox("Ascenseur", OUI_NON, key=p + "ascenseur")
        c2.selectbox("Dernier étage", OUI_NON, key=p + "dernier_etage")
        c3.selectbox("DPE", DPE_CHOIX, key=p + "dpe")
        with st.expander("Extérieurs et annexes"):
            cols = st.columns(4)
            for i, k in enumerate(["cave", "parking", "balcon", "terrasse", "jardin",
                                   "gardien", "calme"]):
                cols[i % 4].selectbox(CHAMPS_BOOL[k], OUI_NON, key=p + k)
            cols[3].number_input("Extérieur (m²)", min_value=0.0, step=1.0, value=None,
                                 key=p + "surface_exterieure")
        st.text_area("Description (lue par CamemBERT en version locale ; ignorée en ligne)" if EN_LIGNE else "Description (facultatif — lue par CamemBERT)", key=p + "description",
                     height=90, placeholder="ex. Entièrement rénové en 2025, très lumineux, "
                     "parquet et moulures, vue dégagée sur les toits…")
        if reference_photos() is not None:
            st.file_uploader("Photos (facultatif — lues par CLIP, 10 au plus)",
                             type=["jpg", "jpeg", "png", "webp"],
                             accept_multiple_files=True, key=cle_photos())
        fiche = etat_vers_fiche()
        remplis = sum(fiche[k] is not None for k in pa.CHAMPS_BIEN) + bool(fiche["arrondissement"])
        st.progress(remplis / (len(pa.CHAMPS_BIEN) + 1),
                    text=f"{remplis} informations sur {len(pa.CHAMPS_BIEN) + 1}")
    return fiche


def zone_estimation(fiche, pricer):
    r, manque, _ = calculer(fiche, pricer)
    with carte("bob_estimation"):
        st.markdown('<p class="tt-t">Estimation</p><p class="tt-s">prix affiché attendu · '
                    'gradient boosting · mise à jour à chaque information</p>',
                    unsafe_allow_html=True)
        if r is None:
            st.info(manque.capitalize() + ".")
            return
        if r["alerte"]:
            st.warning(r["alerte"].capitalize() + ".")
        m = lambda x: milliers(round(x / 1000) * 1000)
        b50, h50 = r["fourchette_50"]
        b80, h80 = r["fourchette_80"]
        st.markdown(f'<p class="big" style="margin:4px 0 0">{m(r["prix"])} €</p>'
                    f'<p class="tt-s" style="margin-top:6px">{milliers(round(r["prix_m2"], -1))}'
                    f' €/m² · médiane du {NOMS_ARR[r["arrondissement"]]} : '
                    f'{milliers(round(r["mediane_arr_m2"], -1))} €/m²</p>',
                    unsafe_allow_html=True)
        st.markdown(barre_fourchette(
            r["prix"], b80, b50, h50, h80,
            f"Erreur mesurée sur {milliers(pricer.get('nb_annonces', 4633))} annonces, "
            f"chacune estimée sans l'avoir vue : <b>une sur deux</b> entre "
            f"{pct(b50 / r['prix'] - 1, True)} et {pct(h50 / r['prix'] - 1, True)}, "
            f"<b>huit sur dix</b> entre {pct(b80 / r['prix'] - 1, True)} et "
            f"{pct(h80 / r['prix'] - 1, True)}."), unsafe_allow_html=True)
        # cascade : appartement typique -> ce que chaque information change -> prix estimé
        contrib = {g: v for g, v in r["contributions"].items() if abs(v) >= 500}
        lignes = ([("Appartement typique, même surface", "", r["prix_reference"], GRIS, "base")]
                  + [(g, "", v, None, "delta")
                     for g, v in sorted(contrib.items(), key=lambda kv: -abs(kv[1]))]
                  + [("Prix estimé", "", r["prix"], BLEU, "total")])
        st.markdown(cascade_html(lignes, depuis_zero=False, en_euros=True, etroit=True),
                    unsafe_allow_html=True)
        if r.get("photos"):
            a = r["photos"]
            types = ", ".join(f"{n} {t.replace('_', ' ')}" for t, n in a["types"].items())
            with st.expander(f"Ce que CLIP voit sur les {a['nb_photos']} photos "
                             f"({pct(np.exp(a['effet_log']) - 1, True, 1)})"):
                st.markdown(
                    '<table class="ep"><tr><th>Information</th><th>Tes photos</th>'
                    '<th>Effet</th></tr>' + "".join(
                        f"<tr><td>{d['libelle']}</td><td>{d['lecture']}</td>"
                        f"<td>{pct(np.exp(d['effet_log']) - 1, True, 1)}</td></tr>"
                        for d in a["detail"]) + "</table>", unsafe_allow_html=True)
                st.caption(f"Photos reconnues : {types}. Effets mesurés sur les "
                           f"annonces, à caractéristiques et emplacement égaux (seuls "
                           f"les effets significatifs sont gardés). Par rapport à une "
                           f"annonce moyenne.")
        ref = r["reference"]
        st.caption(
            f"Référence : appartement typique du {NOMS_ARR[r['arrondissement']]} à la même "
            f"surface ({ref['nb_pieces']} p., étage {ref['etage']}, "
            f"{'avec' if ref['ascenseur'] else 'sans'} ascenseur, DPE {ref['dpe']}). "
            f"Écarts : Shapley, en €" + (" ; photos : effets mesurés sur les annonces"
                                          if r.get("photos") else "") +
            f". Prix d'annonce · R² {virgule(r['r2_prix_m2'])}.")


# Fragment : une question, une modification de la fiche ou un clic ne relancent
# QUE cet onglet, pas les graphiques des trois autres (sinon toute la page se
# recalcule et s'assombrit à chaque message).
_fragment = getattr(st, "fragment", None) or (lambda f: f)


@_fragment
def onglet_assistant():
    if pa is None:
        st.info("Module annonces/pricer_annonces.py absent.")
        return
    pricer = charger_pricer()
    if pricer is None:
        st.info("Pricer des annonces absent — lance :  "
                "python annonces/sauver_pricer_annonces.py")
        return
    if pricer.get("sklearn") != sklearn.__version__:
        st.warning(f"Pricer entraîné avec scikit-learn {pricer.get('sklearn')}, version "
                   f"installée {sklearn.__version__} — relance "
                   "python annonces/sauver_pricer_annonces.py.")
    # Bob et la fiche côte à côte, de même hauteur ; l'estimation dessous, en largeur
    st.markdown("""<style>
    [data-testid="stHorizontalBlock"]:has(.st-key-carte_bob_fiche) > [data-testid="stColumn"]
      > [data-testid="stVerticalBlock"] { height:100%; }
    [data-testid="stHorizontalBlock"]:has(.st-key-carte_bob_fiche) > [data-testid="stColumn"]
      > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"],
    .st-key-carte_bob_conversation, .st-key-carte_bob_fiche { flex:1 1 auto; height:100%; }
    </style>""", unsafe_allow_html=True)
    gauche, droite = st.columns([1.25, 1], gap="medium")
    with gauche:
        zone_conversation(pricer)          # AVANT la fiche : l'agent peut la remplir
    with droite:
        fiche = zone_fiche(pricer)
    zone_estimation(fiche, pricer)


# ---------------------------------------------------------------------------
# 8. RÉCIT DE LA PRÉSENTATION — onglets « Le projet » et « Enseignements »
# ---------------------------------------------------------------------------
# La soutenance se fait dans l'application, sans diapositives : on lit les
# onglets de gauche à droite. Chaque onglet s'ouvre sur un message clé.
# Encadrés info / avertissement : couleurs fixées par l'appli, pour qu'ils restent
# lisibles quel que soit le thème Streamlit du visiteur (clair, sombre, système)
CSS_ALERTES = f"""<style>
[data-testid="stAlert"] [data-testid="stAlertContainer"] {{
  background:linear-gradient({rgba(BLEU2 if S["sombre"] else BLEU, .16)},
    {rgba(BLEU2 if S["sombre"] else BLEU, .16)}), {CARTE2} !important;
  border:1px solid {rgba(BLEU2 if S["sombre"] else BLEU, .35)}; border-radius:{RAYON}px; }}
[data-testid="stAlert"] [data-testid="stAlertContainer"] *,
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] p {{ color:{TEXTE} !important; }}
</style>"""

CSS_RECIT = f"""
<style>
.mc {{ display:flex; gap:12px; align-items:flex-start; margin:2px 0 14px;
  padding:12px 16px; border-radius:{RAYON}px; background:{rgba(BLEU, .10)};
  border-left:3px solid {BLEU}; }}
.mc-e {{ color:{BLEU2 if S["sombre"] else BLEU}; font-size:10.5px; font-weight:600;
  letter-spacing:.07em; text-transform:uppercase; white-space:nowrap; margin-top:2px; }}
.mc-t {{ color:{TEXTE}; font-size:14.5px !important; line-height:1.45; margin:0; }}
.pj-q {{ color:{TEXTE}; font-size:26px !important; font-weight:500; line-height:1.3;
  letter-spacing:-.01em; margin:6px 0 6px; max-width:980px; }}
.pj-s {{ color:{TEXTE2}; font-size:13.5px !important; line-height:1.5; margin:0 0 4px; max-width:980px; }}
.pj-et {{ background:{CARTE2}; border-radius:{RAYON}px; padding:14px 16px; height:100%; }}
.pj-n {{ color:{TEXTE3}; font-size:10.5px !important; letter-spacing:.07em; text-transform:uppercase; }}
.pj-t {{ color:{TEXTE}; font-size:15px !important; font-weight:600; margin:4px 0 2px; }}
.pj-c {{ color:{TEXTE}; font-size:26px !important; font-weight:500; margin:8px 0 0;
  font-variant-numeric:tabular-nums; }}
.pj-cl {{ color:{TEXTE3}; font-size:11.5px !important; margin:0 0 8px; }}
.pj-d {{ color:{TEXTE2}; font-size:12.5px !important; line-height:1.45; margin:0; }}
.pj-o {{ color:{BLEU2 if S["sombre"] else BLEU}; font-size:11.5px !important; margin:10px 0 0; }}
.pj-grille {{ display:grid; gap:12px; margin:0 0 16px; }}
.pj-fl {{ color:{TEXTE3}; font-size:22px; display:flex; align-items:center;
  justify-content:center; height:100%; }}
.pj-barre {{ display:flex; height:30px; border-radius:{RAYON_PETIT}px; overflow:hidden;
  margin:10px 0 6px; }}
.pj-barre div {{ display:flex; align-items:center; justify-content:center;
  color:#fff; font-size:12px; font-weight:600; }}
.pj-leg {{ display:flex; gap:14px; flex-wrap:wrap; color:{TEXTE2}; font-size:11.5px; }}
.pj-leg span::before {{ content:""; display:inline-block; width:9px; height:9px;
  border-radius:2px; margin-right:5px; background:var(--c); }}
.pj-gros {{ color:{TEXTE}; font-size:40px; font-weight:500; line-height:1.05;
  font-variant-numeric:tabular-nums; }}
.pj-u {{ color:{TEXTE}; font-size:13.5px !important; font-weight:600; margin:0 0 3px; }}
.pj-ud {{ color:{TEXTE2}; font-size:12.5px !important; line-height:1.45; margin:0; }}
.pj-ico {{ font-size:20px; margin-bottom:6px; }}
.pj-li {{ color:{TEXTE2}; font-size:12.5px; line-height:1.5; margin:0; padding-left:16px; }}
.pj-li li {{ margin:0 0 4px; }}
.pj-li b {{ color:{TEXTE}; }}
.fr {{ margin:14px 4px 4px; max-width:760px; }}
.fr-piste {{ position:relative; height:14px; border-radius:7px; background:{CARTE2}; }}
.fr-80 {{ position:absolute; top:0; bottom:0; border-radius:7px; background:{rgba(BLEU, .28)}; }}
.fr-50 {{ position:absolute; top:0; bottom:0; border-radius:7px; background:{rgba(BLEU, .75)}; }}
.fr-pt {{ position:absolute; top:-4px; width:4px; height:22px; margin-left:-2px;
  border-radius:2px; background:{TEXTE}; }}
.fr-et {{ position:relative; height:34px; margin-top:6px; }}
.fr-et span {{ position:absolute; transform:translateX(-50%); text-align:center;
  font-size:11px; color:{TEXTE3}; line-height:1.3; white-space:nowrap;
  font-variant-numeric:tabular-nums; }}
.fr-et span b {{ color:{TEXTE}; font-weight:500; font-size:12px; }}
.fr-txt {{ color:{TEXTE2}; font-size:12.5px !important; line-height:1.5; margin:8px 4px 2px; }}
.fr-txt b {{ color:{TEXTE}; }}
.ep {{ width:100%; font-size:12.5px; font-variant-numeric:tabular-nums; }}
.ep th {{ color:{TEXTE3}; font-weight:500; font-size:11px; text-align:right; }}
.ep td {{ color:{TEXTE}; text-align:right; }}
.ep td:first-child, .ep th:first-child {{ text-align:left; }}
.ep .ok {{ color:{"#4fbf7a" if S["sombre"] else "#1c6b46"}; }}
.ep .ko {{ color:{"#e07a4a" if S["sombre"] else "#a8481c"}; }}
</style>
"""

# Chiffres de repli si une base manque (valeurs de la version présentée)
REPLI_PARTS = {"A": 0.071, "B": 0.411, "C": 0.406, "N": 0.113}
REPLI_ERREUR = (-0.101, 0.110, -0.224, 0.212)        # p25, p75, p10, p90 (log)


def pct(x, signe=False, d=0):
    if round(x * 100, d) == 0:           # ni « −0 % » ni « +0 % »
        x, signe = 0.0, False
    t = f"{x * 100:+.{d}f}" if signe else f"{x * 100:.{d}f}"
    t = t.replace(".", ",")
    return t.replace("-", "−") + "\u202f%"


def parts_marche():
    """Parts de Shapley du prix au m² des appartements DVF (camembert)."""
    p = lire_sql("SELECT bloc, part FROM parts_blocs WHERE type = 'Appartement' "
                 "AND echelle = 'prix_m2'")
    return dict(zip(p.bloc, p.part)) if len(p) == 4 else dict(REPLI_PARTS)


def erreur_dvf():
    """Fourchettes d'erreur du modèle DVF appartements, en % (hors échantillon)."""
    m = lire_sql("SELECT residu_p25, residu_p75, residu_p10, residu_p90 "
                 "FROM modeles_meta WHERE type = 'Appartement'")
    q = tuple(m.iloc[0]) if len(m) else REPLI_ERREUR
    return tuple(float(np.exp(v) - 1) for v in q)


def barre_parts(parts):
    noms = {"A": "Physique", "B": "Localisation", "C": "Socio-économique",
            "N": "Non expliqué"}
    seg = "".join(f'<div style="width:{parts[b] * 100:.1f}%;background:{COULEURS_BLOCS[b]}">'
                  f'{pct(parts[b]) if parts[b] >= 0.06 else ""}</div>' for b in "ABCN")
    leg = "".join(f'<span style="--c:{COULEURS_BLOCS[b]}">{noms[b]} {pct(parts[b])}</span>'
                  for b in "ABCN")
    return f'<div class="pj-barre">{seg}</div><div class="pj-leg">{leg}</div>'


def barre_fourchette(prix, b80, b50, h50, h80, texte=""):
    """Fourchettes d'erreur autour d'un prix : 8 sur 10 (clair), 1 sur 2 (foncé)."""
    lo, hi = b80 - (h80 - b80) * 0.06, h80 + (h80 - b80) * 0.06
    x = lambda v: (v - lo) / (hi - lo) * 100
    k = lambda v: f"{milliers(round(v / 1000))} k€"
    e = lambda v: pct(v / prix - 1, True)
    return (f'<div class="fr"><div class="fr-piste">'
            f'<div class="fr-80" style="left:{x(b80):.1f}%;width:{x(h80) - x(b80):.1f}%"></div>'
            f'<div class="fr-50" style="left:{x(b50):.1f}%;width:{x(h50) - x(b50):.1f}%"></div>'
            f'<div class="fr-pt" style="left:{x(prix):.1f}%"></div></div>'
            f'<div class="fr-et">'
            f'<span style="left:{x(b80):.1f}%"><b>{k(b80)}</b><br>{e(b80)}</span>'
            f'<span style="left:{x(b50):.1f}%"><b>{k(b50)}</b><br>{e(b50)}</span>'
            f'<span style="left:{x(h50):.1f}%"><b>{k(h50)}</b><br>{e(h50)}</span>'
            f'<span style="left:{x(h80):.1f}%"><b>{k(h80)}</b><br>{e(h80)}</span>'
            f'</div></div>' + (f'<p class="fr-txt">{texte}</p>' if texte else ""))


def cascade_html(lignes, depuis_zero=True, en_euros=False, etroit=False):
    """Construction d'un prix ligne par ligne : des barres qui poussent l'une après
    l'autre (CSS, sans JavaScript), avec les montants en grand.

    lignes : [(libellé, détail, valeur, couleur, genre)], genre = "base" (point de
    départ), "delta" (ce qu'un bloc ajoute ou retire) ou "total" (prix estimé).
    depuis_zero=False : axe resserré autour des valeurs (signalé sous le graphique),
    pour que de petits écarts restent visibles.
    """
    points, cumul = [], 0.0
    for _, _, v, _, genre in lignes:
        if genre == "delta":
            points += [cumul, cumul + v]
            cumul += v
        else:
            points.append(v)
            cumul = v
    hi, mini = max(points), min(points)
    lo = 0.0 if depuis_zero else max(0.0, mini - 0.5 * ((hi - mini) or hi * 0.1))
    etendue = (hi - lo) * 1.02 or 1.0
    x = lambda v: (v - lo) / etendue * 100
    if en_euros:
        montant = lambda v: f"{milliers(round(v, -3))} €"
        ecart = lambda v: ("+" if v >= 0 else "−") + f"{milliers(abs(round(v, -2)))} €"
    else:
        montant = lambda v: f"{milliers(round(v / 1000))} k€"
        ecart = lambda v: ("+" if v >= 0 else "−") + f"{milliers(round(abs(v) / 1000))} k€"
    base = next((v for _, _, v, _, g in lignes if g == "base"), None)
    plus, moins = mcolors.to_hex(DEGRADE(0.0)), mcolors.to_hex(DEGRADE_POINTS(1.0))
    html, cumul = "", 0.0
    for i, (lib, detail, v, coul, genre) in enumerate(lignes):
        if genre == "delta":
            g, d = sorted((cumul, cumul + v))
            neutre = abs(v) < 500
            coul = coul or (plus if v >= 0 else moins)
            barre = (f'<i class="cs-b{" neg" if v < 0 else ""}" style="left:{x(g):.2f}%;'
                     f'width:{max(x(d) - x(g), 0.5):.2f}%;background:{coul}"></i>')
            part = (f"<span>{pct(v / base, True)}</span>" if base and not neutre else "")
            valeur = ("≈ 0" if neutre else ecart(v)) + part
            cumul += v
        else:
            coul = coul or GRIS
            barre = (f'<i class="cs-b" style="left:0;width:{max(x(v), 0.5):.2f}%;'
                     f'background:{coul}"></i>')
            valeur = montant(v)
            cumul = v
        html += (f'<div class="cs-l {genre}" style="--i:{i}"><div class="cs-n"><b>{lib}</b>'
                 + (f"<span>{detail}</span>" if detail else "")
                 + f'</div><div class="cs-p">{barre}</div><div class="cs-v">{valeur}</div></div>')
    note = ("" if depuis_zero else '<p class="cs-note">Axe resserré autour du prix : les '
            'barres ne partent pas de zéro.</p>')
    return f'<div class="cs{" etroit" if etroit else ""}">{html}</div>{note}'


NB_EPREUVE = 10      # ventes tirées à chaque fois (5 : trop peu, le hasard dominait)


@FRAGMENT
def section_epreuve():
    """Des ventes réelles jamais vues par le modèle : estimé, réel, écart."""
    with carte("epreuve"):
        haut = st.container()
        c1, c2 = st.columns([3, 1], vertical_alignment="center")
        type_bien = c1.radio("Type de bien", TYPES, horizontal=True,
                             label_visibility="collapsed", key="ep_type")
        p = lire_sql("SELECT * FROM predictions_test WHERE sous_ensemble = 'ABC' "
                     "AND type = ?", (type_bien,))
        m = lire_sql("SELECT residu_p10, residu_p25, residu_p75, residu_p90, n_test "
                     "FROM modeles_meta WHERE type = ?", (type_bien,))
        ok_p = not (p.empty or m.empty or "nom_commune" not in p.columns)
        if ok_p:
            q = m.iloc[0]
            r = p.log_prix_m2_obs - p.log_prix_m2_pred
            dans50 = ((r >= q.residu_p25) & (r <= q.residu_p75)).mean()
            dans80 = ((r >= q.residu_p10) & (r <= q.residu_p90)).mean()
        with haut:
            bandeau_recit(
                "2.3 · Mettre à l'épreuve", "Le modèle à l'épreuve",
                f"{NB_EPREUVE} ventes réelles tirées au hasard parmi celles que le modèle "
                f"n'a jamais vues : en moyenne, 5 doivent tomber dans la fourchette "
                f"« 1 sur 2 » et 8 dans « 8 sur 10 ».",
                pct(dans80) if ok_p else "—",
                (f"des ventes de test dans la fourchette « 8 sur 10 », {pct(dans50)} dans "
                 f"« 1 sur 2 » : les fourchettes annoncées sont tenues.") if ok_p
                else "ventes de test à mettre à jour",
                f"{type_bien.lower()}s {'vendues' if type_bien == 'Maison' else 'vendus'} "
                f"en 2025 · prix estimé contre prix réel")
        if not ok_p:
            st.info("Ventes de test à mettre à jour — appli fermée, lance :  "
                    "python pipeline/entrainer.py --predictions-seules")
            return
        cle_g = f"ep_graine_{type_bien}"
        if cle_g not in st.session_state:
            st.session_state[cle_g] = graine_typique(type_bien)
        if c2.button(f"Tirer {NB_EPREUVE} autres ventes", key="ep_tirer", type="secondary",
                     width="stretch"):
            st.session_state[cle_g] += 1
        graine = st.session_state[cle_g]
        e = p.sample(min(NB_EPREUVE, len(p)), random_state=graine)

        # toutes les ventes de test d'un coup d'œil : c'est la preuve ; le tirage
        # (traits verticaux) n'en est qu'une illustration
        ecarts = (np.exp(r) - 1) * 100
        b10, b25, b75, b90 = ((np.exp(q[k]) - 1) * 100 for k in
                              ("residu_p10", "residu_p25", "residu_p75", "residu_p90"))
        bords = np.arange(-62, 84, 4)
        comptes, _ = np.histogram(np.clip(ecarts, -62, 82), bins=bords)
        tirage = (np.exp(e.log_prix_m2_obs - e.log_prix_m2_pred) - 1) * 100
        graphique({
            "type": "histo", "fmt": "pct", "anime": False, "quoi": "ventes de test",
            "bins": [[int(a_), int(a_) + 4, int(n_)] for a_, n_ in zip(bords[:-1], comptes)],
            "dom": [-62, 82], "ticks": [-60, -40, -20, 0, 20, 40, 60, 80], "zero": 0,
            "zones": [{"x0": float(b10), "x1": float(b90), "a": 0.13, "nom": "8 sur 10",
                       "ancre": "end"},
                      {"x0": float(b25), "x1": float(b75), "a": 0.2, "nom": "1 vente sur 2",
                       "fort": True}],
            "traits": [{"x": float(x_), "c": RECIT_ACCENT, "court": True} for x_ in tirage],
            "legende": [{"nom": f"les {milliers(len(p))} ventes de test", "c": TEXTE3},
                        {"nom": f"les {len(e)} ventes du tirage", "c": RECIT_ACCENT,
                         "forme": "trait"}],
            "xlabel": "prix vendu par rapport au prix estimé"}, 250)

        lignes, n50, n80 = "", 0, 0
        for _, v in e.iterrows():
            reel, est = np.exp(v.log_prix_obs), np.exp(v.log_prix_pred)
            ecart = v.log_prix_m2_obs - v.log_prix_m2_pred
            ok = q.residu_p25 <= ecart <= q.residu_p75
            ok80 = q.residu_p10 <= ecart <= q.residu_p90
            n50, n80 = n50 + ok, n80 + ok80
            verdict = ('<span class="ok">✓ 1 sur 2</span>' if ok else
                       '<span class="ok">✓ 8 sur 10</span>' if ok80 else
                       '<span class="ko">✗ hors fourchette</span>')
            lignes += (f"<tr><td>{v.nom_commune}</td><td>{v.surface:.0f} m² · "
                       f"{v.nb_pieces} p.</td><td>{milliers(round(est, -3))} €</td>"
                       f"<td>{milliers(round(reel, -3))} €</td>"
                       f"<td>{pct(reel / est - 1, True)}</td><td>{verdict}</td></tr>")
        st.markdown('<table class="ep"><tr><th>Commune</th><th>Bien</th>'
                    '<th>Estimé</th><th>Vendu</th><th>Écart</th><th>Fourchette</th></tr>'
                    + lignes + "</table>"
                    f'<p class="fr-txt">Ce tirage : <b>{n50} sur {len(e)}</b> dans « 1 sur 2 », '
                    f'<b>{n80} sur {len(e)}</b> dans « 8 sur 10 ».</p>',
                    unsafe_allow_html=True)
        st.caption(f"Le premier tirage affiché est un tirage typique ({NB_EPREUVE // 2} et "
                   f"{round(NB_EPREUVE * 0.8)}) ; les suivants sont tirés au hasard et s'en "
                   f"écartent, comme le montre la dispersion du graphique.")


@st.cache_data(show_spinner=False)
def graine_typique(type_bien):
    """Graine du premier tirage affiché : le premier tirage de NB_EPREUVE ventes qui
    reproduit les taux attendus (la moitié dans « 1 sur 2 », 8 sur 10 dans
    « 8 sur 10 »). Un tirage de 10 ventes peut s'en écarter beaucoup par hasard ;
    c'est dit sous le tableau, et les tirages suivants sont quelconques."""
    p = lire_sql("SELECT log_prix_m2_obs, log_prix_m2_pred FROM predictions_test WHERE "
                 "sous_ensemble = 'ABC' AND type = ?", (type_bien,))
    m = lire_sql("SELECT residu_p10, residu_p25, residu_p75, residu_p90 "
                 "FROM modeles_meta WHERE type = ?", (type_bien,))
    if p.empty or m.empty:
        return 0
    q, n = m.iloc[0], min(NB_EPREUVE, len(p))
    r = p.log_prix_m2_obs - p.log_prix_m2_pred
    d50 = (r >= q.residu_p25) & (r <= q.residu_p75)
    d80 = (r >= q.residu_p10) & (r <= q.residu_p90)
    for g in range(300):
        i = p.sample(n, random_state=g).index
        if d50[i].sum() == n // 2 and d80[i].sum() == round(n * 0.8):
            return g
    return 0


# Couleur du récit (bandeaux, intros, conclusions) : un ocre, distinct du bleu
# des actions et des données, pour qu'on voie d'un coup d'œil ce qui est
# « explication » et ce qui est résultat.
if S["sombre"]:
    RECIT_ACCENT, RECIT_FOND, RECIT_BOITE, RECIT_BORD = (
        "#f0b44c", "rgba(240,180,76,.06)", "rgba(240,180,76,.13)", "rgba(240,180,76,.32)")
else:
    RECIT_ACCENT, RECIT_FOND, RECIT_BOITE, RECIT_BORD = (
        "#8a5a10", "#fbf5ea", "#f4e6cb", "#e3cb9c")

CSS_RECIT = CSS_RECIT.replace("</style>", f"""
/* question du projet, sous le titre */
.qp {{ display:flex; gap:14px; align-items:baseline; flex-wrap:wrap; margin:-4px 2px 12px; }}
.qp-e {{ font-size:10.5px; font-weight:600; letter-spacing:.08em; text-transform:uppercase;
  color:{RECIT_ACCENT}; white-space:nowrap; }}
.qp-t {{ font-size:14px; color:{TEXTE}; }}
/* bandeau de récit au-dessus d'une fenêtre */
.rc {{ display:grid; grid-template-columns:1fr 300px; gap:28px; align-items:start;
  padding:14px 16px; margin:2px 0 14px; border-radius:{RAYON_PETIT}px;
  background:{RECIT_FOND}; border:{TRAIT}px solid {RECIT_BORD}; }}
.rc-h {{ display:flex; align-items:center; gap:10px; }}
.rc-e {{ font-size:10.5px; font-weight:600; letter-spacing:.07em; text-transform:uppercase;
  color:{RECIT_ACCENT}; }}
.rc-t {{ color:{TEXTE}; font-size:16px !important; font-weight:600; margin:4px 0 0 !important; }}
.rc-s {{ color:{TEXTE3}; font-size:11.5px !important; margin:1px 0 6px !important; }}
.rc-p {{ color:{TEXTE2}; font-size:13px !important; line-height:1.55; margin:0 !important; max-width:760px; }}
.rc-p b {{ color:{TEXTE}; }}
.rc-r {{ background:{RECIT_BOITE}; border-radius:{RAYON_PETIT}px; padding:12px 14px; }}
.rc-rl {{ font-size:10.5px !important; font-weight:600; letter-spacing:.07em; text-transform:uppercase;
  color:{RECIT_ACCENT}; margin:0 !important; }}
.rc-rc {{ color:{TEXTE}; font-size:26px !important; font-weight:500; line-height:1.2;
  margin:4px 0 2px !important; font-variant-numeric:tabular-nums; }}
.rc-rt {{ color:{TEXTE2}; font-size:12.5px !important; line-height:1.45; margin:0 !important; }}
/* intro et conclusion d'onglet */
.io {{ display:flex; gap:20px; align-items:flex-start; justify-content:space-between;
  margin:4px 0 14px; padding:16px 18px; border-radius:{RAYON}px;
  background:{RECIT_FOND}; border:{TRAIT}px solid {RECIT_BORD}; }}
.io-e {{ font-size:10.5px !important; font-weight:600; letter-spacing:.07em; text-transform:uppercase;
  color:{RECIT_ACCENT}; margin:0 !important; }}
.io-t {{ color:{TEXTE}; font-size:22px !important; font-weight:500; margin:4px 0 6px !important; }}
.io-d {{ color:{TEXTE2}; font-size:13.5px !important; line-height:1.55; margin:0 !important; max-width:900px; }}
.cc {{ display:grid; grid-template-columns:1fr auto; gap:24px; align-items:center;
  margin:18px 0 6px; padding:18px 22px; border-radius:{RAYON}px;
  background:{RECIT_BOITE}; border:{TRAIT}px solid {RECIT_BORD}; }}
.cc-e {{ font-size:10.5px !important; font-weight:600; letter-spacing:.07em; text-transform:uppercase;
  color:{RECIT_ACCENT}; margin:0 0 6px !important; }}
.cc-t {{ color:{TEXTE}; font-size:15px !important; line-height:1.5; margin:0 !important; }}
.va-onglet {{ display:inline-block; background:{BLEU}; color:{SUR_ACCENT} !important;
  text-decoration:none !important; font-size:13px; font-weight:600; padding:11px 18px;
  border-radius:{RAYON_PETIT}px; white-space:nowrap; cursor:pointer; }}
.va-onglet:hover {{ background:{BLEU2}; }}
/* plein écran */
.fs-btn {{ margin-left:auto; flex:none; display:inline-flex; align-items:center; gap:6px;
  background:transparent; border:{TRAIT}px solid {BORDURE}; color:{TEXTE3};
  border-radius:{RAYON_PETIT}px; padding:4px 10px; font-size:11.5px; cursor:pointer;
  font-family:inherit; }}
.fs-btn:hover {{ color:{TEXTE}; border-color:{BLEU}; }}
/* Plein écran : la fenêtre recouvre la page (et le navigateur passe en plein
   écran). Pas de plein écran natif sur la fenêtre elle-même : les listes
   déroulantes et le zoom des photos s'ouvrent hors d'elle et seraient invisibles. */
:fullscreen::backdrop {{ background:{FOND}; }}
.fs-repli {{ position:fixed !important; inset:0 !important; z-index:100000 !important;
  background:{FOND} !important; overflow:auto !important; padding:28px 44px !important;
  box-sizing:border-box; }}
[data-baseweb="popover"], [data-baseweb="layer"], [data-testid="stTooltipContent"],
#galerie-zoom {{ z-index:1000002 !important; }}
.st-key-script_plein_ecran {{ display:none !important; }}
/* dépôt de photos (Bob) : aux couleurs du style, libellés en français */
[data-testid="stFileUploaderDropzone"] {{ background:{CARTE2} !important;
  border:1px dashed {CHAMP} !important; border-radius:{RAYON_PETIT}px !important;
  padding:12px 14px !important; }}
[data-testid="stFileUploaderDropzone"]:hover {{ border-color:{BLEU} !important; }}
[data-testid="stFileUploaderDropzone"] button {{ background:{BLEU} !important;
  border:none !important; border-radius:{RAYON_PETIT}px !important; }}
[data-testid="stFileUploaderDropzone"] button:hover {{ background:{BLEU2} !important; }}
[data-testid="stFileUploaderDropzone"] button * {{ color:{SUR_ACCENT} !important; }}
[data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p {{
  font-size:0 !important; }}
[data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p::after {{
  content:"Ajouter des photos"; font-size:13px; font-weight:500; }}
[data-testid="stFileUploaderDropzoneInstructions"] span {{ font-size:0 !important; }}
[data-testid="stFileUploaderDropzoneInstructions"] span::after {{
  content:"ou glisse-les ici · JPG, PNG, WEBP"; font-size:12.5px; color:{TEXTE3}; }}
[data-testid="stFileUploaderFile"] * {{ color:{TEXTE2} !important; }}
</style>""")

BOUTON_PLEIN_ECRAN = ('<button class="fs-btn" type="button" aria-label="Plein écran">'
                      '⤢ Plein écran</button>')
BOUTON_PLEIN_ECRAN_ONGLET = ('<button class="fs-btn" type="button" data-cible="onglet" '
                             'aria-label="Onglet en plein écran">⤢ Onglet en plein écran</button>')


def bandeau_recit(etape, titre, pourquoi, chiffre, texte, sous_titre="", pastille="",
                  visuel=""):
    """Récit d'une fenêtre : ce qu'on fait, pourquoi, le chiffre à retenir, et un
    visuel facultatif (HTML) sous le « pourquoi »."""
    titre = titre.replace("'", "’")
    st.markdown(
        f'<div class="rc"><div><div class="rc-h"><span class="rc-e">{etape}</span>'
        f'{pastille}{BOUTON_PLEIN_ECRAN}</div><p class="rc-t">{titre}</p>'
        + (f'<p class="rc-s">{sous_titre}</p>' if sous_titre else '<p class="rc-s"></p>')
        + f'<p class="rc-p">{pourquoi}</p>{visuel}</div>'
        f'<div class="rc-r"><p class="rc-rl">À retenir</p><p class="rc-rc">{chiffre}</p>'
        f'<p class="rc-rt">{texte}</p></div></div>', unsafe_allow_html=True)


def _recit_moteur():
    m = lire_sql("SELECT iterations_abc FROM modeles_meta WHERE type = 'Appartement'")
    n = f"{milliers(int(m.iterations_abc.iloc[0]))} arbres" if len(m) else "—"
    return ("1.2 · Modéliser",
            "<b>Pourquoi lui ?</b> Le prix n'est pas linéaire (effets de seuil, "
            "interactions quartier × surface) : des centaines de petits arbres, chacun "
            "corrige l'erreur des précédents.",
            n,
            "fixés par l'arrêt anticipé : au-delà, l'erreur sur les ventes de contrôle "
            "ne baisse plus.", visuel_algorithmes)


def _recit_importance():
    v = lire_sql("SELECT libelle, perte_r2 FROM importance_variables WHERE type = "
                 "'Appartement' ORDER BY perte_r2 DESC LIMIT 3")
    if len(v) < 3:
        return ("1.5 · Détailler", "<b>Comment ?</b> On mélange une variable et on mesure "
                "ce que le modèle perd.", "—", "importance à calculer")
    return ("1.5 · Détailler",
            "<b>Comment ?</b> On mélange une variable et on mesure ce que le modèle perd : "
            "les variables qui portent le prix, bloc par bloc.",
            v.libelle.iloc[0],
            f"la variable qui pèse le plus : la mélanger fait perdre "
            f"{virgule(v.perte_r2.iloc[0])} de R². Viennent ensuite "
            f"« {v.libelle.iloc[1].lower()} » puis « {v.libelle.iloc[2].lower()} ».")


def _recit_segments():
    g = lire_sql("SELECT prix_median_m2 FROM segments")
    m = lire_sql("SELECT r2_prix_explique FROM segments_meta")
    if g.empty or m.empty:
        return ("1.6 · Segmenter", "<b>Comment ?</b> K-means sur les communes.", "—", "")
    return ("1.6 · Segmenter",
            "<b>Contre-épreuve :</b> un K-means regroupe les communes sur leurs seules "
            "caractéristiques (revenus, desserte, densité, bâti), <b>sans voir un seul "
            f"prix</b>. Les types vont de {milliers(round(g.prix_median_m2.min(), -2))} à "
            f"{milliers(round(g.prix_median_m2.max(), -2))} €/m².",
            pct(m.r2_prix_explique.iloc[0]),
            "des écarts de prix entre communes retrouvés par le seul type de territoire : "
            "l'environnement suffit à classer les prix.")


def _recit_regression():
    r = lire_sql("SELECT type, r2_prix_m2 FROM modeles_r2 WHERE sous_ensemble = 'ABC'")
    d = dict(zip(r.type, r.r2_prix_m2))
    return ("1.3 · Vérifier",
            "<b>Comment ?</b> On compare prix prédit et prix réel sur 20 % de ventes que "
            "le modèle n'a jamais vues.",
            f"R² {virgule(d.get('Appartement', 0))}",
            f"du prix au m² des appartements ({virgule(d.get('Maison', 0))} pour les "
            f"maisons). Les blocs sont ajoutés un à un : A, puis B, puis C.")


def _recit_pricer():
    p25, p75, p10, p90 = erreur_dvf()
    return ("2.1 · Estimer",
            "<b>Comment ?</b> Le modèle de l'étape 1 appliqué à un bien ; la décomposition "
            "de Shapley se fait en euros, pour ce bien.",
            f"{pct(p25, True)} / {pct(p75, True)}",
            f"une vente sur deux tombe dans cet écart autour du prix estimé ; huit sur dix "
            f"entre {pct(p10, True)} et {pct(p90, True)}.")


RECIT = {
    "moteur_gb": _recit_moteur,
    "regression": _recit_regression,
    "importance": _recit_importance,
    "clustering": _recit_segments,
    "pricer": _recit_pricer,
    "ann_collecte": ("3.1 · Collecter",
                     "<b>Comment ?</b> Une annonce ne donne jamais l'adresse : on la "
                     "reconstitue (GPS, rue citée dans le texte, quartier).",
                     "68 %",
                     "des annonces placées à la rue près ou mieux (GPS 38 %, rue citée 30 %) ; "
                     "écart médian de 180 m au GPS."),
    "ann_decomposition": ("3.2 · Mesurer",
                          "<b>Comment ?</b> Les blocs de DVF, plus le détail du bien (étage, "
                          "DPE…), le texte (CamemBERT) et les photos (ResNet-50), puis "
                          "Shapley sur 6 blocs.",
                          "R² 0,62",
                          "du prix au m², contre 0,89 en Île-de-France ; mais l'erreur est "
                          "plus faible : les prix parisiens sont 2,4 fois moins dispersés."),
    "ann_effets": ("3.3 · Expliquer",
                   "<b>Pourquoi ?</b> Les vecteurs prédisent sans expliquer : on extrait une "
                   "trentaine d'informations lisibles et on mesure leur effet à bien égal.",
                   "−7,5 %",
                   "pour un état « à rénover » lu dans le texte, à bien et emplacement "
                   "égaux.", lambda: visuel_effets()),
    "ann_modeles": ("3.4 · Comparer",
                    "<b>Pourquoi ?</b> Un réseau de neurones (perceptron 256-64) sur les "
                    "mêmes entrées, pour vérifier que les conclusions ne tiennent pas au "
                    "modèle.",
                    "0,621 · 0,622",
                    "gradient boosting · réseau de neurones : jeu égal. Les 30 informations "
                    "nommées font mieux : 0,645."),
    "ann_explorer": ("3.5 · Explorer",
                     "<b>Comment ?</b> Une annonce réelle : prix affiché, prix attendu, et "
                     "ce qui explique l'écart.",
                     "±9 %",
                     "une annonce sur deux est à moins de 9 % de son prix attendu."),
    "ann_affaires": ("3.6 · Détecter",
                     "<b>Pourquoi ?</b> Une bonne affaire est un écart que rien n'explique : "
                     "on retire ce qu'expliquent les travaux, la location, etc.",
                     "244",
                     "annonces à plus de 20 % sous leur prix attendu, sans explication."),
}
if EN_LIGNE:       # l'explorateur (3.5) reste en local : la détection devient 3.5
    RECIT["ann_affaires"] = ("3.5 · Détecter",) + RECIT["ann_affaires"][1:]


def page_shapley(r2):
    """Visuel interactif de la fenêtre 1.4 (HTML autonome, animations en JavaScript)."""
    modele = DOSSIER_STATIC / "widget_shapley.html"
    if not modele.exists():
        return None
    remplir = {"__CARTE__": CARTE, "__CARTE2__": CARTE2, "__TEXTE__": TEXTE,
               "__TEXTE2__": TEXTE2, "__TEXTE3__": TEXTE3, "__BORD__": BORDURE,
               "__ACCENT__": BLEU, "__SUR_ACCENT__": SUR_ACCENT,
               "__CA__": COULEURS_BLOCS["A"], "__CB__": COULEURS_BLOCS["B"],
               "__CC__": COULEURS_BLOCS["C"], "__CN__": COULEURS_BLOCS["N"],
               "__POLICE__": f'{POLICE_WIDGETS},"Source Sans 3","Source Sans Pro",'
                             f'system-ui,sans-serif',
               "__ZOOM__": str(ECHELLE_WIDGETS),
               "__R2__": json.dumps(r2)}
    page = modele.read_text(encoding="utf-8").replace("<style>", "<style>\n" + POLICES_EMBARQUEES, 1)
    for k_, v_ in remplir.items():
        page = page.replace(k_, v_)
    return page


def section_parts():
    """1.4 — la réponse à la question : le piège de l'ordre et Shapley, en un visuel."""
    with carte("parts"):
        pa_ = parts_marche()
        t = lire_sql("SELECT type, sous_ensemble, r2_prix_m2 FROM modeles_r2")
        r2 = {tb: {s: float(v) for s, v in zip(d.sous_ensemble, d.r2_prix_m2)}
              for tb, d in t.groupby("type", sort=False)} if not t.empty else {}
        r2 = {tb: v for tb, v in r2.items()
              if all(k in v for k in ("A", "B", "C", "AB", "AC", "BC", "ABC"))}
        r2 = {tb: r2[tb] for tb in TYPES if tb in r2}          # appartements d'abord
        ap = r2.get("Appartement")
        seuls = (f" Seuls, localisation et socio-économique donnent {virgule(ap['B'], 3)} "
                 f"et {virgule(ap['C'], 3)} ; ensemble, {virgule(ap['BC'], 3)} : ils "
                 f"portent presque la même information." if ap else "")
        bandeau_recit(
            "1.4 · Répondre à la question", "Ce qui fait le prix au m²",
            "<b>Comment ?</b> Shapley : on entraîne les 7 combinaisons de blocs et on "
            "moyenne l'apport de chaque bloc sur tous les ordres d'ajout." + seuls,
            pct(pa_["B"] + pa_["C"]),
            f"pour l'environnement (localisation + socio-économique), {pct(pa_['A'])} pour "
            f"le logement lui-même. À surface donnée, l'environnement fait le prix.",
            "part de la dispersion du prix au m² expliquée par chaque bloc · choisir un "
            "ordre, ou les faire défiler")
        if r2:
            graphique({
                "type": "shapley",
                "types": {tb + "s": v for tb, v in r2.items()},
                "blocs": [
                    {"k": "A", "nom": "Physique", "court": "Phys.", "c": COULEURS_BLOCS["A"],
                     "art": "le bien", "Art": "Le bien"},
                    {"k": "B", "nom": "Localisation", "court": "Loc.", "c": COULEURS_BLOCS["B"],
                     "art": "la localisation", "Art": "La localisation"},
                    {"k": "C", "nom": "Socio-économique", "court": "Socio", "c": COULEURS_BLOCS["C"],
                     "art": "le socio-économique", "Art": "Le socio-économique"}],
                "reste": {"nom": "Non expliqué", "c": COULEURS_BLOCS["N"]},
                "redondance": "localisation et socio-économique portent presque la même "
                              "information, le premier entré la prend.",
            }, 344)
        else:                              # repli : la seule barre des parts
            st.markdown('<p class="tt-s" style="margin:2px 2px 0">Appartements</p>'
                        + barre_parts(pa_), unsafe_allow_html=True)
        annexe_shapley()


# Palette de la carte : du bleu nuit au jaune (contraste fort sur les deux fonds)

def tableau_dvf_annonces():
    """Pourquoi le R² baisse à Paris alors que l'erreur baisse (chiffres validés)."""
    lignes = [
        ("Prix/m² q10 · médiane · q90", "2 664 · 5 794 · 11 257 €", "8 015 · 10 468 · 14 134 €"),
        ("Dispersion (écart-type du log prix/m²)", "0,56", "0,23"),
        ("R² du prix total", "0,92", "0,95"),
        ("R² du prix au m²", "0,89", "0,62"),
        ("Erreur (RMSE du log)", "0,189", "0,144"),
        ("Une vente sur deux entre", "−10 % / +12 %", "−8 % / +9 %"),
    ]
    st.markdown(
        '<p class="grp" style="margin-top:18px">DVF contre annonces <span>— pourquoi le R² '
        'baisse à Paris alors que l\'erreur baisse</span></p>'
        '<table class="ep"><tr><th></th><th>DVF · appartements IDF</th>'
        '<th>Annonces · Paris</th></tr>'
        + "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in lignes)
        + '</table><p class="fr-txt">R² = 1 − erreur² / dispersion² : à Paris, l\'erreur '
        'est plus faible (0,144 contre 0,189) mais les prix sont 2,4 fois moins dispersés, '
        'il reste moins à expliquer.</p>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 9. VISUELS DU RÉCIT — éléments graphiques dans les bandeaux et les intros
# ---------------------------------------------------------------------------
# Style clair : le thème de base de Streamlit est sombre (config.toml) ; l'interrupteur
# et les boutons radio non cochés gardaient ses couleurs sombres.
CSS_CLAIR = "" if S["sombre"] else f"""
[data-testid="stCheckbox"] label:has(input[role="switch"]:not(:checked)) > div:first-of-type {{
  background:{NEUTRE} !important; }}
[data-testid="stTooltipIcon"] svg {{ color:{TEXTE3} !important; stroke:{TEXTE3} !important; }}
[data-testid="stRadioOption"]:not([data-selected]) > div > div:first-child {{
  background:{CARTE} !important; box-shadow:inset 0 0 0 1.5px {GRIS}; }}
[data-testid="stRadioOption"]:not([data-selected]) > div > div:first-child > div {{
  background:{CARTE} !important; }}
"""

CSS_VISUELS = f"""
<style>
.vz {{ margin:10px 0 0; }}
.vz-ligne {{ display:flex; gap:10px; flex-wrap:wrap; align-items:stretch; }}
.vz-case {{ background:{CARTE}; border:{TRAIT}px solid {RECIT_BORD}; border-radius:{RAYON_PETIT}px;
  padding:8px 12px; min-width:0; }}
.vz-case.on {{ border-color:{RECIT_ACCENT}; box-shadow:inset 0 0 0 1px {RECIT_ACCENT}; }}
.vz-n {{ color:{TEXTE}; font-size:20px; font-weight:500; line-height:1.15;
  font-variant-numeric:tabular-nums; }}
.vz-l {{ color:{TEXTE3}; font-size:11.5px !important; line-height:1.35; }}
.vz-ok {{ display:flex; gap:8px; align-items:flex-start; color:{TEXTE2}; font-size:12px;
  line-height:1.4; }}
.vz-ok::before {{ content:"✓"; color:#1c9a63; font-weight:700; }}
.vz-t {{ width:100%; font-size:12px; border-collapse:collapse; }}
.vz-t th {{ color:{TEXTE3}; font-weight:500; text-align:left; font-size:11px;
  padding:4px 8px 4px 0; }}
.vz-t td {{ color:{TEXTE2}; padding:5px 8px 5px 0; vertical-align:top; line-height:1.4; }}
.vz-t td:first-child {{ color:{TEXTE}; font-weight:600; white-space:nowrap; }}
.vz-flux {{ display:grid; grid-template-columns:1fr 18px 1fr 18px 1fr 18px 1fr; gap:6px;
  align-items:center; }}
.vz-fl {{ color:{RECIT_ACCENT}; text-align:center; font-size:16px; }}
.vz-pastille {{ display:inline-flex; width:30px; height:30px; border-radius:15px;
  align-items:center; justify-content:center; color:#fff; font-weight:600; font-size:14px;
  flex:none; }}
/* énigme et blocs de l'intro */
.en {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; margin:14px 0 6px; }}
.en-c {{ background:{CARTE}; border:{TRAIT}px solid {BORDURE}; border-radius:{RAYON}px;
  padding:16px 18px; }}
.en-v {{ color:{TEXTE3}; font-size:11px !important; letter-spacing:.08em; text-transform:uppercase; margin:0; }}
.en-p {{ color:{TEXTE}; font-size:34px !important; font-weight:500; line-height:1.1; margin:6px 0 10px;
  font-variant-numeric:tabular-nums; }}
.en-r {{ display:flex; justify-content:space-between; border-top:{TRAIT}px solid {SEPARATEUR};
  padding:6px 0 0; margin-top:6px; color:{TEXTE2}; font-size:13px; }}
.en-r b {{ color:{TEXTE}; font-weight:600; }}
.en-q {{ color:{TEXTE}; font-size:15px !important; line-height:1.5; margin:8px 0 2px; }}
.bl {{ display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin:12px 0 2px; }}
.bl-c {{ display:flex; gap:12px; align-items:flex-start; background:{CARTE};
  border:{TRAIT}px solid {BORDURE}; border-radius:{RAYON_PETIT}px; padding:12px 14px; }}
.bl-t {{ color:{TEXTE}; font-size:14px !important; font-weight:600; margin:0; }}
.bl-d {{ color:{TEXTE2}; font-size:12.5px !important; margin:2px 0 0; line-height:1.4; }}
.bl-s {{ color:{TEXTE3}; font-size:11px !important; margin:4px 0 0; }}
.me {{ display:grid; grid-template-columns:150px 1fr 1fr; gap:0; font-size:12.5px; }}
.me div {{ padding:7px 10px; border-bottom:{TRAIT}px solid {SEPARATEUR}; color:{TEXTE2}; }}
.me .h {{ color:{TEXTE3}; font-size:11px; text-transform:uppercase; letter-spacing:.06em; }}
.me .k {{ color:{TEXTE3}; }}
/* Tailles voulues. Streamlit donne 16 px à tout paragraphe du markdown : sans
   !important, les classes ci-dessous étaient ignorées (titre de l'appli à 16 px au
   lieu de 20, sous-titres et petits intitulés au même corps que les titres). */
.hdr-t {{ font-size:20px !important; }}
.hdr-s {{ font-size:12.5px !important; }}
.tt-t {{ font-size:15px !important; }}
.tt-s {{ font-size:12.5px !important; line-height:1.4; }}
.grp {{ font-size:11.5px !important; font-weight:600; }}
.grp span {{ font-size:12.5px; font-weight:400; }}
.gb-t {{ font-size:14px !important; }}
.gb-d {{ font-size:13.5px !important; }}
p.sub {{ font-size:13px !important; }}
.poi-l {{ font-size:12px !important; }}
.pj-li li {{ font-size:13px !important; }}
{CSS_CLAIR}
</style>
"""


# Cascade du prix (onglet 2 et Bob) : commune aux trois designs
CSS_VISUELS = CSS_VISUELS.replace("</style>", f"""
.cs {{ display:flex; flex-direction:column; gap:8px; margin:12px 2px 6px; }}
.cs-l {{ display:grid; grid-template-columns:minmax(170px, 250px) 1fr 132px; gap:14px;
  align-items:center; }}
.cs.etroit .cs-l {{ grid-template-columns:minmax(120px, 190px) 1fr 104px; gap:10px; }}
.cs-n b {{ display:block; color:{TEXTE}; font-size:13.5px; font-weight:600; line-height:1.3; }}
.cs-n span {{ display:block; color:{TEXTE3}; font-size:11.5px; line-height:1.3; }}
.cs-p {{ position:relative; height:30px; border-radius:6px; background:{CARTE2}; }}
.cs-b {{ position:absolute; top:0; bottom:0; border-radius:5px; transform-origin:left center;
  animation:cs-pousse .6s cubic-bezier(.2,.8,.2,1) both;
  animation-delay:calc(var(--i) * .17s); }}
.cs-b.neg {{ transform-origin:right center; }}
.cs-v {{ text-align:right; color:{TEXTE}; font-size:15px; font-weight:600; white-space:nowrap;
  font-variant-numeric:tabular-nums; animation:cs-app .45s both;
  animation-delay:calc(var(--i) * .17s + .3s); }}
.cs-v span {{ display:block; color:{TEXTE3}; font-size:11.5px; font-weight:400; }}
.cs-l.total {{ border-top:{TRAIT}px solid {NEUTRE}; padding-top:10px; margin-top:4px; }}
.cs-l.total .cs-n b {{ font-size:15px; }}
.cs-l.total .cs-v {{ font-size:20px; }}
.cs.etroit .cs-n b {{ font-size:12.5px; }}
.cs.etroit .cs-v {{ font-size:13.5px; }}
.cs.etroit .cs-l.total .cs-v {{ font-size:16px; }}
.cs-note {{ color:{TEXTE3}; font-size:11.5px !important; margin:2px 2px 0 !important; }}
p.big {{ font-size:38px !important; line-height:1.1 !important; }}
@keyframes cs-pousse {{ from {{ transform:scaleX(0); }} to {{ transform:scaleX(1); }} }}
@keyframes cs-app {{ from {{ opacity:0; }} to {{ opacity:1; }} }}
</style>""")

# Design « Soutenance » : rail, scènes, ouverture, et une échelle de texte lisible
# de loin. Polices embarquées (static/) : rendu identique sans Internet.
_TITRES = '"Fraunces", Georgia, "Times New Roman", serif'
CSS_SCENES = "" if not MODE_SCENES else f"""
<style>
{POLICES_EMBARQUEES}
.stApp, .stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stMarkdownContainer"] :not([data-testid="stIconMaterial"]):not(code),
.stApp input, .stApp textarea, .stApp [data-testid="stMetricValue"],
.stApp [data-testid="stMetricValue"] * {{
  font-family:"Inter", "Source Sans Pro", "Segoe UI", sans-serif !important; }}
.stApp [data-testid="stMarkdownContainer"] :is(.hero-t, .rc-t, .rc-rc, .io-t, .en-p, .big,
  .vz-n, .hero-n, .rl-m, .cs-l.total .cs-v):not(#x) {{
  font-family:{_TITRES} !important; font-weight:600 !important; letter-spacing:-.012em; }}
.block-container {{ max-width:min(1720px, 96vw) !important; padding-top:.9rem !important; }}
.st-key-styles {{ display:none !important; }}
/* fenêtres pleines : graphiques et visuels se fondent dans leur fenêtre */
[class*="st-key-carte_"] {{ background:{CARTE} !important; }}
[class*="st-key-carte_"] iframe {{ border-radius:{RAYON_PETIT}px; }}
/* la carte du récit occupe la hauteur de l'écran */
.st-key-carte_carte_recit iframe {{
  height:clamp(520px, calc(100vh - 412px), 860px) !important; }}
.st-key-carte_carte_recit div:has(> iframe) {{ height:auto !important; }}
.st-key-carte_segments iframe {{
  height:clamp(560px, calc(100vh - 440px), 800px) !important; }}
.st-key-carte_segments div:has(> iframe) {{ height:auto !important; }}
/* rail */
.st-key-rail {{ position:sticky; top:0; z-index:9990; background:{FOND};
  padding:10px 0 10px; margin-bottom:8px; border-bottom:{TRAIT}px solid {SEPARATEUR}; }}
.rl {{ display:flex; align-items:center; gap:26px; }}
.rl a {{ text-decoration:none !important; cursor:pointer; }}
.rl-m {{ color:{TEXTE} !important; font-size:18px; white-space:nowrap; }}
.rl-g {{ display:flex; gap:24px; min-width:0; }}
.rl-c {{ display:flex; flex-direction:column; gap:7px; min-width:0; }}
.rl-n {{ color:{TEXTE3} !important; font-size:11.5px; font-weight:600; letter-spacing:.06em;
  text-transform:uppercase; white-space:nowrap; }}
.rl-c.on .rl-n {{ color:{RECIT_ACCENT} !important; }}
.rl-pts {{ display:flex; gap:5px; }}
.rl-p {{ display:block; width:24px; height:6px; border-radius:3px; background:{NEUTRE};
  transition:background .2s, transform .15s; }}
.rl-p:hover {{ transform:scaleY(2); background:{TEXTE3}; }}
.rl-p.vu {{ background:{rgba(RECIT_ACCENT, .42)}; }}
.rl-p.on {{ background:{RECIT_ACCENT}; box-shadow:0 0 10px {rgba(RECIT_ACCENT, .6)}; }}
.rl-d {{ display:flex; align-items:center; gap:10px; margin-left:auto; white-space:nowrap; }}
.rl-k {{ color:{TEXTE3}; font-size:13px; font-variant-numeric:tabular-nums; }}
.rl-k b {{ color:{TEXTE}; font-weight:600; }}
.rl-b {{ display:inline-flex; width:34px; height:34px; align-items:center;
  justify-content:center; border-radius:{RAYON_PETIT}px; border:{TRAIT}px solid {BORDURE};
  color:{TEXTE2} !important; font-size:16px; }}
.rl-b:hover {{ color:{TEXTE} !important; border-color:{BLEU}; }}
.rl .fs-btn {{ margin-left:0; height:34px; font-size:12.5px; }}
.rl-h {{ color:{TEXTE2}; font-size:13px; font-variant-numeric:tabular-nums; cursor:pointer;
  padding:6px 10px; border-radius:{RAYON_PETIT}px; border:{TRAIT}px solid {BORDURE};
  min-width:54px; text-align:center; }}
.st-key-nav_cachee {{ display:none !important; }}
.st-key-pied {{ margin-top:34px; padding-top:14px; border-top:{TRAIT}px solid {SEPARATEUR};
  opacity:.7; }}
.pied-t {{ color:{TEXTE3}; font-size:12.5px !important; margin:0 !important; }}
/* la scène entre en fondu ; les fenêtres n'ont plus leur propre bouton plein écran */
[class*="st-key-scene_"] {{ animation:scene-entree .5s cubic-bezier(.2,.8,.2,1) both; }}
@keyframes scene-entree {{ from {{ opacity:0; transform:translateY(14px); }}
  to {{ opacity:1; transform:none; }} }}
.rc .fs-btn, .io .fs-btn, .tt .fs-btn {{ display:none; }}
.st-key-bas_prec button, .st-key-bas_suiv button {{ background:transparent !important;
  border:{TRAIT}px solid {BORDURE} !important; padding:10px 14px !important; }}
.st-key-bas_prec button p, .st-key-bas_suiv button p {{ color:{TEXTE2} !important;
  font-size:14px !important; }}
.st-key-bas_suiv button {{ border-color:{rgba(RECIT_ACCENT, .6)} !important; }}
.st-key-bas_suiv button p {{ color:{TEXTE} !important; }}
.st-key-bas_prec button:hover, .st-key-bas_suiv button:hover {{
  background:{SURVOL} !important; }}
/* ouverture */
.hero {{ padding:44px 6px 10px; }}
.hero-e {{ color:{RECIT_ACCENT}; font-size:13.5px !important; font-weight:600;
  letter-spacing:.1em; text-transform:uppercase; margin:0 !important; }}
.hero-t {{ color:{TEXTE}; font-size:84px !important; line-height:1.02 !important;
  margin:16px 0 18px !important; }}
.hero-q {{ color:{TEXTE2}; font-size:23px !important; line-height:1.45 !important;
  max-width:1040px; margin:0 !important; }}
.hero-q b {{ color:{TEXTE}; font-weight:500; }}
.hero-a {{ color:{TEXTE3}; font-size:15px !important; margin:20px 0 0 !important; }}
.hero-ch {{ display:grid; grid-template-columns:repeat(4, 1fr); gap:14px; margin:38px 0 14px;
  padding:22px 0; border-top:{TRAIT}px solid {SEPARATEUR};
  border-bottom:{TRAIT}px solid {SEPARATEUR}; }}
.hero-n {{ color:{TEXTE}; font-size:44px !important; line-height:1.1 !important;
  margin:0 !important; font-variant-numeric:tabular-nums; }}
.hero-l {{ color:{TEXTE3}; font-size:13.5px !important; margin:4px 0 0 !important; }}
.hero-pl {{ display:grid; grid-template-columns:repeat(4, 1fr); gap:14px; margin-top:22px; }}
.hero-c {{ display:block; background:{CARTE}; border:{TRAIT}px solid {BORDURE};
  border-radius:{RAYON}px; padding:16px 18px; cursor:pointer; text-decoration:none !important;
  transition:border-color .2s, transform .2s; }}
.hero-c:hover {{ border-color:{RECIT_ACCENT}; transform:translateY(-3px); }}
.hero-c span {{ display:block; color:{RECIT_ACCENT}; font-size:11.5px; font-weight:600;
  letter-spacing:.07em; text-transform:uppercase; }}
.hero-c b {{ display:block; color:{TEXTE}; font-size:18px; font-weight:600; margin:6px 0 4px; }}
.hero-c i {{ display:block; color:{TEXTE2}; font-size:14px; font-style:normal;
  line-height:1.4; }}
/* échelle de texte */
.rc {{ grid-template-columns:1fr 370px; gap:34px; padding:20px 24px; margin-bottom:18px; }}
.rc-e, .io-e, .cc-e, .rc-rl {{ font-size:12px !important; }}
.rc-t {{ font-size:28px !important; margin-top:6px !important; line-height:1.2 !important; }}
.rc-s {{ font-size:13.5px !important; }}
.rc-p {{ font-size:16px !important; max-width:920px; }}
.rc-r {{ padding:16px 20px; }}
.rc-rc {{ font-size:46px !important; line-height:1.1 !important; }}
.rc-rt {{ font-size:14.5px !important; }}
.io {{ padding:24px 28px; }}
.io-t {{ font-size:38px !important; line-height:1.15 !important; }}
.io-d {{ font-size:16.5px !important; max-width:1040px; }}
.en-c {{ padding:20px 24px; }}
.en-v {{ font-size:12.5px !important; }}
.en-p {{ font-size:60px !important; }}
.en-r {{ font-size:15.5px; padding-top:8px; }}
.en-q {{ font-size:19px !important; }}
.bl-t {{ font-size:16.5px !important; }} .bl-d {{ font-size:14.5px !important; }}
.bl-s {{ font-size:12.5px !important; }}
.cc {{ padding:20px 26px; }} .cc-t {{ font-size:18px !important; }}
.va-onglet {{ font-size:15px; padding:13px 20px; }}
.tt-t {{ font-size:18px !important; }} .tt-s {{ font-size:14px !important; }}
.grp {{ font-size:12.5px !important; }} .grp span {{ font-size:14px; }}
.gb-t {{ font-size:16.5px !important; }} .gb-d {{ font-size:15.5px !important; }}
.gb-n {{ width:30px; height:30px; border-radius:15px; font-size:14px; }}
.big, p.big {{ font-size:62px !important; }}
span.sub {{ font-size:15.5px; }} p.sub {{ font-size:15px !important; }}
.poi-n {{ font-size:24px; }} .poi-l {{ font-size:13.5px !important; }}
.ep {{ font-size:15px; }} .ep th {{ font-size:12.5px; }}
.ep td, .ep th {{ padding:8px 10px !important; }}
.vz-t {{ font-size:14px; }} .vz-t th {{ font-size:12.5px; }}
.vz-l {{ font-size:13.5px !important; }} .vz-n {{ font-size:30px; }}
.vz-ok {{ font-size:14px; }}
.pj-li li {{ font-size:15px !important; }} .pj-u {{ font-size:15.5px !important; }}
.pj-ud {{ font-size:14.5px !important; }} .pj-leg {{ font-size:13px; }}
.fr {{ max-width:920px; }} .fr-txt {{ font-size:15px !important; }}
.fr-et {{ height:40px; }} .fr-et span {{ font-size:12.5px; }}
.fr-et span b {{ font-size:14.5px; }}
.me {{ font-size:14.5px; }} .pill {{ font-size:12.5px; padding:5px 13px; }}
.stMarkdown table {{ font-size:14.5px !important; }}
[data-testid="stCaptionContainer"] p {{ font-size:13.5px !important; }}
div[data-testid="stMetricLabel"] p {{ font-size:13px !important; }}
div[data-testid="stMetricValue"] {{ font-size:1.7rem !important; }}
label p {{ font-size:13px !important; }}
input, textarea {{ font-size:14.5px !important; }}
[data-testid="stRadioOption"] p {{ font-size:14.5px !important; }}
.cs-n b {{ font-size:15.5px; }} .cs-n span {{ font-size:13px; }}
.cs-p {{ height:36px; }} .cs-v {{ font-size:18px; }} .cs-v span {{ font-size:13px; }}
.cs-l.total .cs-n b {{ font-size:17px; }} .cs-l.total .cs-v {{ font-size:30px; }}
.cs.etroit .cs-n b {{ font-size:13.5px; }} .cs.etroit .cs-v {{ font-size:15px; }}
.cs.etroit .cs-l.total .cs-v {{ font-size:20px; }}
</style>
"""

ROUGE_ACCENT = "#e5634b" if S["sombre"] else "#b8432a"
ADRESSES_ENIGME = [
    ("Vincennes · rue de Fontenay", "12 rue de Fontenay, 94300 Vincennes",
     (48.8479441, 2.4450573, "Vincennes", "94080")),
    ("Montreuil · Croix de Chavaux", "Place de la Croix de Chavaux, 93100 Montreuil",
     (48.8580, 2.4357, "Montreuil", "93048")),
]
BIEN_ENIGME = dict(surface=68, pieces=3, nb_dep=1)


def enigme():
    """Le même appartement placé à deux adresses, estimé par le modèle (en direct)."""
    modeles = charger_modeles()
    meta = lire_table("modeles_meta")
    com = lire_table("communes")
    if modeles is None or meta.empty or com.empty:
        return None
    meta = meta.set_index("type")
    com["code_commune"] = com["code_commune"].astype(str).str.zfill(5)
    com = com.set_index("code_commune")
    res = []
    for nom, adresse, defaut in ADRESSES_ENIGME:
        lat, lon, _, code = geocoder_ban(adresse) or defaut
        code = str(code).zfill(5)
        if code not in com.index:
            return None
        emp = variables_emplacement(lat, lon, float(com.loc[code, "p95_dist_station"]))
        v, _ = estimer("Appartement", BIEN_ENIGME["surface"], BIEN_ENIGME["pieces"],
                       BIEN_ENIGME["nb_dep"], np.nan, emp, modeles,
                       meta.loc["Appartement", "base_log_prix_m2"])
        res.append({"nom": nom, "prix": v["ABC"] * BIEN_ENIGME["surface"],
                    "metro": float(emp["dist_metro"].iloc[0]),
                    "vie": float(emp["niveau_vie"].iloc[0])})
    return res


def html_enigme(e):
    a, b = e
    cher, moins = (a, b) if a["prix"] >= b["prix"] else (b, a)
    proche = a if a["metro"] <= b["metro"] else b
    cartes = ""
    for x in e:
        m_col = f' style="color:{ROUGE_ACCENT}"' if x is proche else ""
        v_col = ' style="color:#1c9a63"' if x["vie"] == max(a["vie"], b["vie"]) else ""
        cartes += (f'<div class="en-c"><p class="en-v">{x["nom"]}</p>'
                   f'<p class="en-p">{milliers(round(x["prix"], -2))} €</p>'
                   f'<div class="en-r"><span>Métro le plus proche</span>'
                   f'<b{m_col}>{milliers(round(x["metro"], -1))} m</b></div>'
                   f'<div class="en-r"><span>Niveau de vie du quartier</span>'
                   f'<b{v_col}>{milliers(round(x["vie"], -2))} €</b></div></div>')
    surprise = ("Le métro est plus proche à " + proche["nom"].split(" ·")[0] + ", et pourtant "
                + cher["nom"].split(" ·")[0] + " vaut plus cher."
                if proche is moins else "")
    return (f'<div class="en">{cartes}</div><p class="en-q"><b>Même bien : '
            f'{BIEN_ENIGME["surface"]} m², {BIEN_ENIGME["pieces"]} pièces, une cave.</b> '
            f'{surprise} Écart : <b>{milliers(round(cher["prix"] - moins["prix"], -3))} €</b>. '
            f'Qu\'est-ce qui fait le prix ?</p>')


def html_blocs():
    blocs = [("A", "Le bien", "Surface, pièces, dépendances", "DVF 2025"),
             ("B", "La localisation", "Position, transports, équipements",
              "Île-de-France Mobilités · BPE"),
             ("C", "Le socio-économique", "Revenus, profil du quartier",
              "INSEE Filosofi, carreaux de 200 m")]
    return '<div class="bl">' + "".join(
        f'<div class="bl-c"><span class="vz-pastille" style="background:{COULEURS_BLOCS[k]}">'
        f'{k}</span><div><p class="bl-t">{t}</p><p class="bl-d">{d}</p>'
        f'<p class="bl-s">{s_}</p></div></div>' for k, t, d, s_ in blocs) + "</div>"


# Comparaison des trois algorithmes, en R² du prix au m² (la mesure de toute
# l'appli), validation croisée à 5 blocs, appartements, réglages actuels. Valeurs de
# repli ; pipeline/comparer_modeles.py les recalcule et les écrit dans dvf.db.
REPLI_ALGOS = {"Ridge": 0.817, "Random Forest": 0.883, "Gradient boosting": 0.886}


def comparaison_algos():
    t = lire_sql("SELECT modele, r2_prix_m2 FROM comparaison_modeles "
                 "WHERE type = 'Appartement'")
    d = dict(zip(t.modele, t.r2_prix_m2)) if not t.empty else {}
    return d if all(k in d for k in REPLI_ALGOS) else dict(REPLI_ALGOS)


def visuel_algorithmes():
    r2 = comparaison_algos()
    algos = [("Ridge", False), ("Random Forest", False), ("Gradient boosting", True)]
    tests = ["20 % de ventes jamais vues à l'entraînement",
             "Une vente par bien : pas de fuite entre entraînement et test",
             "Monotonie : une cave de plus ne fait jamais baisser le prix",
             "Décomposition en euros additive, vérifiée au centime"]
    return ('<div class="vz"><div class="vz-l" style="margin-bottom:6px">R² du prix au m² en '
            'validation croisée à 5 blocs (appartements) — gradient boosting retenu : aussi '
            'précis que la Random Forest, avec arrêt anticipé et contrainte de monotonie'
            '</div><div class="vz-ligne">'
            + "".join(f'<div class="vz-case{" on" if on else ""}" style="flex:1">'
                      f'<div class="vz-n">{virgule(r2[a], 3)}</div><div class="vz-l">{a}</div>'
                      f'</div>' for a, on in algos)
            + '</div><div style="display:grid;grid-template-columns:1fr 1fr;gap:4px 16px;'
              'margin-top:10px">'
            + "".join(f'<div class="vz-ok">{t}</div>' for t in tests) + "</div></div>")


def visuel_effets():
    eff = [("« À rénover »", "−7,5 %", ROUGE_ACCENT), ("Loué ou occupé", "−4,8 %", ROUGE_ACCENT),
           ("« Refait à neuf »", "+3,7 %", "#1c9a63"), ("Vue sur les toits", "+1,5 %", "#1c9a63")]
    return ('<div class="vz vz-ligne">' + "".join(
        f'<div class="vz-case" style="flex:1"><div class="vz-n" style="color:{c}">{v}</div>'
        f'<div class="vz-l">{t}</div></div>' for t, v, c in eff) + "</div>")


def visuel_juridique():
    lignes = [("DVF", "Réutilisation libre, sans réidentifier les personnes ni indexer par "
               "les moteurs de recherche (loi ESSOC)",
               "Analyses agrégées, application locale non indexée, aucune donnée nominative"),
              ("Annonces", "Droit du producteur de base de données (CPI L.341-1) et RGPD",
               "Usage académique ; contacts supprimés ; seuls des résultats agrégés sont "
               "publiés, sans annonce, photo ni adresse"),
              ("Modèle", "AI Act : la solvabilité d'une personne est « à haut risque » ; "
               "valoriser un bien ne l'est pas",
               "Usage limité à la valorisation, pas à une décision de crédit")]
    return ('<div class="vz"><table class="vz-t"><tr><th>Source</th><th>Règle</th>'
            '<th>Mesure prise</th></tr>' + "".join(
                f"<tr><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in lignes)
            + "</table></div>")


def visuel_bob():
    etapes = [("Toi", "décris ton bien en langage naturel"),
              ("Bob (Claude)", "pose les questions manquantes, remplit la fiche"),
              ("Outil d'estimation", "appelle le gradient boosting avec la fiche"),
              ("Réponse", "prix, fourchette, décomposition en euros")]
    cases = [f'<div class="vz-case"><div class="bl-t">{t}</div><div class="vz-l">{d}</div></div>'
             for t, d in etapes]
    return ('<div class="vz vz-flux">' + '<div class="vz-fl">→</div>'.join(cases) + "</div>"
            '<p class="vz-l" style="margin:8px 0 0">Le modèle de langage ne fixe jamais le prix : '
            'il dialogue et appelle l\'outil. Pas de lien d\'annonce ni de copier-coller de page.'
            '</p>')


def annexe_regles():
    regles = [("Ventes ordinaires", "Nature « Vente » ; hors VEFA (neuf), échanges, "
               "adjudications, expropriations, terrains à bâtir"),
              ("Un seul logement par vente", "Le prix DVF est celui de la vente entière ; "
               "hors ventes mixtes logement + local commercial"),
              ("Ligne du logement seule", "Caves et parkings (indistincts dans DVF) deviennent "
               "la variable nb_dependances"),
              ("Prix et surface valides", "Prix renseigné (jamais imputé) ; surface ≥ 9 m² ; "
               "pas de borne haute"),
              ("Coordonnées complétées", "Même rue, numéro le plus proche → centre de section "
               "cadastrale → suppression"),
              ("Prix cohérent avec le marché local", "z robuste du log prix/m², par commune × "
               "type (30 voisins sous 15 ventes) ; −3 / +4,5 ; plafond 40 000 €/m²"),
              ("Une vente par bien", "Parcelle + numéro de lot ; vente la plus récente, pour "
               "éviter la fuite entraînement / test")]
    with st.expander("Les sept règles en détail"):
        st.markdown('<table class="vz-t"><tr><th>Règle</th><th>Détail</th></tr>' + "".join(
            f"<tr><td>{i}. {a}</td><td>{b}</td></tr>" for i, (a, b) in enumerate(regles, 1))
            + "</table>", unsafe_allow_html=True)


def annexe_shapley():
    r = lire_sql("SELECT sous_ensemble, r2_prix_m2 FROM modeles_r2 WHERE type = 'Appartement'")
    r2 = dict(zip(r.sous_ensemble, r.r2_prix_m2))
    if len(r2) < 7:
        return
    noms = ["A", "B", "C", "AB", "AC", "BC", "ABC"]
    with st.expander("Le calcul de Shapley, pas à pas"):
        g, d = st.columns([1, 1.6])
        g.markdown('<table class="vz-t"><tr><th>Blocs</th><th>R² prix/m²</th></tr>' + "".join(
            f"<tr><td>{' + '.join(n)}</td><td>{virgule(r2[n], 3)}</td></tr>" for n in noms)
            + "</table>", unsafe_allow_html=True)
        v3 = lambda x: virgule(x, 3)      # à 2 décimales : « 0,87 − 0,87 = 0,01 »
        lignes = [("C en premier", v3(r2["C"]), "2 ordres sur 6", r2["C"], 2),
                  ("C après A", f"{v3(r2['AC'])} − {v3(r2['A'])}", "1 sur 6",
                   r2["AC"] - r2["A"], 1),
                  ("C après B", f"{v3(r2['BC'])} − {v3(r2['B'])}", "1 sur 6",
                   r2["BC"] - r2["B"], 1),
                  ("C après A et B", f"{v3(r2['ABC'])} − {v3(r2['AB'])}", "2 sur 6",
                   r2["ABC"] - r2["AB"], 2)]
        part = sum(v * w for *_, v, w in lignes) / 6
        d.markdown('<table class="vz-t"><tr><th>Position de C</th><th>Ce qu\'il ajoute</th>'
                   '<th>Poids</th></tr>' + "".join(
                       f"<tr><td>{a}</td><td>{b} = {virgule(v, 3)}</td><td>{c}</td></tr>"
                       for a, b, c, v, _ in lignes) + "</table>"
                   f'<p class="fr-txt">Part de C = moyenne pondérée = <b>{virgule(part, 3)}</b>. '
                   f'Même calcul pour B et A. Méthode de Lindeman-Merenda-Gold : la logique '
                   f'de Shapley appliquée à 3 blocs et au R².</p>', unsafe_allow_html=True)


def visuel_metier():
    lignes = [("Actif", "Produit de taux structuré", "Logement"),
              ("Prix", "Pas de prix coté : valorisation par modèle",
               "Peu de ventes comparables : valorisation par modèle"),
              ("Attribution", "Niveau, pente, courbure (ACP)",
               "Bien, localisation, socio-économique (Shapley)")]
    return ('<div class="me"><div class="h"></div><div class="h">Mon métier</div>'
            '<div class="h">Ce projet</div>' + "".join(
                f'<div class="k">{a}</div><div>{b}</div><div>{c}</div>' for a, b, c in lignes)
            + "</div>")


def activer_plein_ecran():
    """Boutons « plein écran » et liens « étape suivante » : un script installé une
    fois dans la page (les boutons sont du HTML, Streamlit n'y attache rien)."""
    with st.container(key="script_plein_ecran"):
        iframe_html(SCRIPT_PLEIN_ECRAN, 1)


SCRIPT_PLEIN_ECRAN = r"""<script>
(function () {
  let W, D;
  try { W = window.parent; D = W.document; D.body; } catch (e) { return; }
  // Les écouteurs sont posés une seule fois et appellent W.__peClic : une
  // nouvelle version du script remplace la fonction sans doubler les écouteurs.
  function code() {
    const D = document;
    const CARTE = '[class*="st-key-carte_"],[data-testid="stVerticalBlockBorderWrapper"]';
    const page = () => D.querySelector('[role="tabpanel"]:not([hidden])') ||
                       D.querySelector('.block-container');
    const scenes = () => !!D.querySelector('.st-key-nav_cachee');
    function cible(b) {
      if (b.dataset.cible === 'page') return null;      // design « Soutenance » : toute la page
      if (b.dataset.cible === 'onglet') return b.closest('[role="tabpanel"]') || page();
      return b.closest(CARTE) || b.closest('[role="tabpanel"]') || page();
    }
    function plein(c) {
      if (c) c.classList.add('fs-repli');
      const h = D.documentElement;
      if (h.requestFullscreen && !D.fullscreenElement) h.requestFullscreen().catch(() => {});
      window.__peChange();
    }
    function sortir() {
      D.querySelectorAll('.fs-repli').forEach(r => r.classList.remove('fs-repli'));
      const fin = D.fullscreenElement ? D.exitFullscreen().catch(() => {}) : Promise.resolve();
      window.__peChange();
      return fin;
    }
    // En plein écran, l'onglet affiché disparaît au changement d'onglet :
    // on sort, on change d'onglet, puis on remet le nouvel onglet en plein écran.
    function allerOnglet(n) {
      const onglets = D.querySelectorAll('[role="tab"]');
      if (n < 1 || n > onglets.length) return;
      const etaitPlein = !!(D.fullscreenElement || D.querySelector('.fs-repli'));
      sortir().then(function () {
        onglets[n - 1].click();
        const m = D.querySelector('[data-testid="stMain"]') || D.scrollingElement;
        if (m) m.scrollTo({ top: 0 });
        if (etaitPlein) setTimeout(function () { const p = page(); if (p) plein(p); }, 350);
      });
    }
    // ---- design « Soutenance » : le rail et le clavier cliquent sur des boutons
    // Streamlit invisibles (nav_prec, nav_suiv, nav_0 … nav_n)
    // chrono de la soutenance : démarre au premier changement de scène
    function horloge() {
      const el = D.getElementById('pe-chrono');
      if (!el) return;
      let t0 = 0;
      try { t0 = Number(sessionStorage.getItem('peT0')) || 0; } catch (e) {}
      const s = t0 ? Math.floor((Date.now() - t0) / 1000) : 0;
      el.textContent = Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0');
    }
    if (window.__peHorloge) clearInterval(window.__peHorloge);
    window.__peHorloge = setInterval(horloge, 1000);
    function allerScene(v) {
      const b = D.querySelector('.st-key-nav_' + v + ' button');
      if (!b) return;
      try { if (!sessionStorage.getItem('peT0')) sessionStorage.setItem('peT0', String(Date.now())); } catch (e) {}
      b.click();
      const m = D.querySelector('[data-testid="stMain"]') || D.scrollingElement;
      if (m) m.scrollTo({ top: 0 });
    }
    window.__peScene = function (sens) { allerScene(sens > 0 ? 'suiv' : 'prec'); };
    // Une carte animée affichée avance d'abord pas à pas (window.__pas dans son
    // cadre) ; quand elle est au bout, on change de scène.
    function pasInterne(sens) {
      for (const f of D.querySelectorAll('iframe')) {
        try {
          const w = f.contentWindow;
          if (w && typeof w.__pas === 'function' && f.offsetParent !== null && w.__pas(sens))
            return true;
        } catch (e) {}
      }
      return false;
    }
    window.__peClic = function (e) {
      if (e.target.closest('#pe-chrono')) {
        try { sessionStorage.removeItem('peT0'); } catch (err) {}
        horloge(); return;
      }
      const sc = e.target.closest('[data-scene]');
      if (sc) { e.preventDefault(); allerScene(sc.dataset.scene); return; }
      const v = e.target.closest('.va-onglet');
      if (v) {
        e.preventDefault();
        allerOnglet(Number(v.dataset.onglet));
        return;
      }
      const b = e.target.closest('.fs-btn');
      if (!b) return;
      e.preventDefault();
      if (D.fullscreenElement || D.querySelector('.fs-repli')) { sortir(); return; }
      plein(cible(b));
    };
    window.__peTouche = function (e) {
      const r = D.querySelector('.fs-repli');
      if (e.key === 'Escape' && r) r.classList.remove('fs-repli');
      const avant = e.key === 'ArrowRight' || e.key === 'PageDown';
      const arriere = e.key === 'ArrowLeft' || e.key === 'PageUp';
      if (!avant && !arriere) return;
      // jamais pendant une saisie, un réglage de curseur ou un choix dans une liste
      const a = D.activeElement;
      if (a && (a.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(a.tagName) ||
                a.getAttribute('role') === 'slider' || a.closest('[data-baseweb="select"]') ||
                a.closest('[data-testid="stSlider"]') || a.closest('[data-testid="stSelectbox"]')))
        return;
      if (scenes()) {
        e.preventDefault();
        if (!pasInterne(avant ? 1 : -1)) allerScene(avant ? 'suiv' : 'prec');
        return;
      }
      // onglets : ← → seulement en mode présentation
      if (!D.getElementById('mode-presentation') || e.key.indexOf('Arrow') !== 0) return;
      const onglets = [...D.querySelectorAll('[role="tab"]')];
      const i = onglets.findIndex(t => t.getAttribute('aria-selected') === 'true');
      e.preventDefault();
      allerOnglet(i + 1 + (avant ? 1 : -1));
    };
    window.__peChange = function () {
      // Échap quitte le plein écran du navigateur : on referme aussi la fenêtre
      if (!D.fullscreenElement && D.__pePlein) {
        D.querySelectorAll('.fs-repli').forEach(r => r.classList.remove('fs-repli'));
      }
      D.__pePlein = !!D.fullscreenElement;
      D.querySelectorAll('.fs-btn').forEach(function (b) {
        const dedans = b.dataset.cible === 'page' ? !!D.fullscreenElement : !!b.closest('.fs-repli');
        b.textContent = dedans ? '✕ Quitter le plein écran' :
          (b.dataset.cible === 'onglet' ? '⤢ Onglet en plein écran' : '⤢ Plein écran');
      });
    };
    // ---- chiffres clés : ils comptent de zéro à leur valeur quand ils apparaissent
    const CHIFFRES = '.rc-rc, .en-p, .big, .hero-n';
    const NOMBRE = /(\d(?:[   ]?\d)*(?:,\d+)?)/;
    function compter(el) {
      if (el.dataset.compte || el.children.length) return;
      el.dataset.compte = '1';
      const brut = el.textContent, bouts = brut.split(NOMBRE), nb = {};
      let utile = false;
      for (let i = 1; i < bouts.length; i += 2) {
        const t = bouts[i], sep = (t.match(/[   ]/) || [''])[0];
        const val = parseFloat(t.replace(/[   ]/g, '').replace(',', '.'));
        nb[i] = { val: val, dec: (t.split(',')[1] || '').length, sep: sep };
        if (val > 0) utile = true;
      }
      if (!utile) return;
      const ecrire = function (n, e) {
        const p = (n.val * e).toFixed(n.dec).split('.');
        if (n.sep) p[0] = p[0].replace(/\B(?=(\d{3})+(?!\d))/g, n.sep);
        return p[1] ? p[0] + ',' + p[1] : p[0];
      };
      const t0 = performance.now(), duree = 950;
      (function pas(t) {
        if (!el.isConnected) return;
        const u = Math.min(1, (t - t0) / duree), e = 1 - Math.pow(1 - u, 3);
        el.textContent = u >= 1 ? brut
          : bouts.map(function (b, i) { return i % 2 ? ecrire(nb[i], e) : b; }).join('');
        if (u < 1) requestAnimationFrame(pas);
      })(t0);
    }
    if (window.__peVue) window.__peVue.disconnect();
    if (window.__peGuet) window.__peGuet.disconnect();
    window.__peVue = new IntersectionObserver(function (es) {
      es.forEach(function (x) { if (x.isIntersecting) { compter(x.target); window.__peVue.unobserve(x.target); } });
    }, { threshold: 0.4 });
    let attente = null;
    function guetter() {
      D.querySelectorAll(CHIFFRES).forEach(function (el) {
        if (!el.dataset.vu) { el.dataset.vu = '1'; window.__peVue.observe(el); }
      });
    }
    window.__peGuet = new MutationObserver(function () {
      clearTimeout(attente); attente = setTimeout(guetter, 120);
    });
    window.__peGuet.observe(D.body, { childList: true, subtree: true });
    guetter();
    if (!window.__peEcoute) {
      window.__peEcoute = true;
      D.addEventListener('click', function (e) { window.__peClic(e); }, true);
      D.addEventListener('keydown', function (e) { window.__peTouche(e); });
      D.addEventListener('fullscreenchange', function () { window.__peChange(); });
    }
  }
  if (W.__peVersion === 9) return;
  W.__peVersion = 9;
  const s = D.createElement('script');
  s.textContent = '(' + code.toString() + ')();';
  D.head.appendChild(s);
})();
</script>"""


# ------------------------------------------------------------------ les 4 onglets
def intro_onglet(n, titre, texte, visuel=""):
    bouton = "" if MODE_SCENES else BOUTON_PLEIN_ECRAN_ONGLET
    titre = titre.replace("'", "’")
    st.markdown(f'<div class="io"><div style="flex:1;min-width:0"><p class="io-e">Étape {n} '
                f'sur {NB_ETAPES}</p><p class="io-t">{titre}</p><p class="io-d">{texte}</p>{visuel}</div>'
                f'{bouton}</div>', unsafe_allow_html=True)


def conclusion_onglet(n, texte, suivant=None):
    cible = 'data-scene="suiv"' if MODE_SCENES else f'data-onglet="{n + 1}"'
    lien = (f'<a class="va-onglet" href="#" {cible}>Étape {n + 1} · '
            f'{suivant} →</a>' if suivant else "")
    st.markdown(f'<div class="cc"><div><p class="cc-e">Ce qu\'on retient de l\'étape {n}'
                f'</p><p class="cc-t">{texte}</p></div>{lien}</div>',
                unsafe_allow_html=True)


# ------------------------------------------------- intros et conclusions des 4 étapes
def intro(n):
    if n == 1:
        e = enigme()
        nb = milliers(compter("transactions") or 119050)
        intro_onglet(1, "Deux appartements identiques, des prix différents" if e else
                     f"Ce que disent {nb} ventes réelles",
                     "Le même appartement placé à deux adresses voisines, estimé par le modèle :",
                     (html_enigme(e) if e else "")
                     + f'<p class="io-d" style="margin-top:14px">Pour répondre, trois blocs '
                       f'd\'information, chacun alimenté par une source, et {nb} ventes '
                       f'réelles DVF 2025 :</p>' + html_blocs())
    elif n == 2:
        intro_onglet(2, "Estimer un bien, et dire pourquoi",
                     "Une adresse et une surface : le même modèle donne un prix, une fourchette "
                     "mesurée sur des ventes réelles, et la part de chaque bloc en euros.")
    elif n == 3:
        intro_onglet(3, "Ce que DVF ne voit pas",
                     "DVF ignore l'étage, le DPE, l'état et la luminosité. Les annonces "
                     "immobilières de Paris les donnent : <b>le texte et les photos expliquent-ils une part "
                     "du prix que l'emplacement n'explique pas ?</b> Prix affichés, pas prix "
                     "de vente.",
                     '<p class="io-d" style="margin-top:14px"><b>Le cadre</b> dans lequel '
                     'ces données sont utilisées :</p>' + visuel_juridique())
        chiffres_annonces()
    else:
        intro_onglet(4, "Bob, l'assistant de pricing",
                     "Un agent conversationnel (API Claude) pose les questions, remplit la fiche "
                     "et appelle le modèle des annonces : il ne calcule aucun prix lui-même. "
                     "Environ 0,003 $ par estimation.", visuel_bob())


def conclusion(n):
    if n == 1:
        conclusion_onglet(1, "L'environnement explique l'essentiel du prix au m², le logement "
                          "peu. Mais DVF ignore l'étage, le DPE et l'état du bien : il reste "
                          f"<b>{pct(parts_marche()['N'])}</b> que ces données ne peuvent pas "
                          "expliquer.", "Estimer un bien")
    elif n == 2:
        conclusion_onglet(2, "Un prix, une fourchette tenue et une explication en euros. Mais à "
                          "même surface et même adresse, deux appartements peuvent différer de "
                          "20 % : étage, état, DPE. C'est ce que DVF ne voit pas.",
                          "Ce que DVF ne voit pas")
    elif n == 3:
        conclusion_onglet(3, "Le texte et les photos ajoutent peu en R² (0,595 → 0,621) : ils "
                          "recoupent surtout la localisation. Mais ils disent <b>pourquoi</b> un "
                          "bien vaut plus ou moins : à rénover −7,5 %, refait à neuf +3,7 %.",
                          "Et après ?" if EN_LIGNE else "Bob")


def chiffres_annonces():
    a = lire_annonces("SELECT COUNT(*) n, COUNT(DISTINCT arrondissement) arr FROM annonces")
    if a.empty:
        st.warning(MSG_ANNONCES_ABSENTES)
        return
    p = lire_annonces("SELECT COUNT(*) n FROM photos_fichiers WHERE statut = 'ok'")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Annonces retenues", milliers(int(a.n.iloc[0])))
    c2.metric("Photos analysées", milliers(int(p.n.iloc[0])) if not p.empty else "—")
    c3.metric("Arrondissements", int(a.arr.iloc[0]))
    c4.metric("Relevé", "octobre 2026")


# ------------------------------------------------------------------ les 4 onglets
def onglet_marche():
    if compter("transactions") == 0:
        st.warning(MSG_BASE_ABSENTE)
        return
    intro(1)
    section_carte_recit()
    section_moteur_gb()
    section_regression()
    section_parts()
    section_importance()
    section_clustering()
    conclusion(1)


def onglet_estimer():
    intro(2)
    section_pricer()
    section_epreuve()
    conclusion(2)


def onglet_annonces_recit():
    intro(3)
    section_collecte_annonces()
    section_decomposition_annonces()
    section_effets_annonces()
    section_modeles_annonces()
    if not EN_LIGNE:                 # une annonce réelle : texte et photos, en local
        section_explorer_annonce()
    section_bonnes_affaires()
    conclusion(3)


def onglet_bob():
    intro(4)
    onglet_assistant()
    fin_projet()


def onglet_suite_en_ligne():
    """Version en ligne de l'onglet 4 : Bob présenté (il tourne en local, avec une clé
    API), puis la conclusion du projet."""
    intro_onglet(4, "Bob, l'assistant de pricing, et après ?",
                 "Un agent conversationnel (API Claude) pose les questions, remplit la fiche "
                 "et appelle le modèle des annonces : il ne calcule aucun prix lui-même. "
                 "Environ 0,003 $ par estimation. En ligne, Bob est en pause (il demande une "
                 "clé API) mais le pricer de la fiche fonctionne.", visuel_bob())
    onglet_assistant()
    fin_projet()


def fin_projet(partie=None):
    """Conclusion du projet. partie 1 : enseignements et impacts ; partie 2 : limites,
    risques et suites ; None : les deux à la suite (affichage en onglets)."""
    parts = parts_marche()
    lecons = [
        ("L'environnement fait le prix au m², pas le logement",
         f"À surface donnée, localisation et socio-économique expliquent "
         f"<b>{pct(parts['B'] + parts['C'])}</b> de la dispersion du prix au m² ; le logement "
         f"lui-même, <b>{pct(parts['A'])}</b>."),
        ("Shapley est indispensable quand les informations se recoupent",
         "Ajoutés l'un après l'autre, localisation et socio-économique se volent le "
         "mérite ; Shapley moyenne sur tous les ordres et les partage à égalité."),
        ("Un R² se lit avec la dispersion du marché",
         "À Paris le R² baisse (<b>0,62</b> contre 0,89) alors que l'erreur baisse aussi "
         "(<b>0,144</b> contre 0,189) : il reste moins à expliquer.")
    ]
    impacts = [
        ("Banque", "Ciblage", "Surveiller tout le portefeuille de garanties et n'envoyer en "
         "réexpertise que les biens dont la valeur estimée décroche, comme le prévoit le CRR "
         "(art. 208-3) : l'outil surveille, l'expert valorise."),
        ("Acheteur", "244", "annonces sur 4 633 à plus de 20 % sous le prix attendu, avec "
         "les raisons connues de l'écart (travaux, logement occupé)."),
        ("Non-expert", "0,003 $", "par estimation avec Bob : un prix, une fourchette et sa "
         "décomposition en euros, en langage naturel."),
    ]
    risques = [
        ("Prendre l'estimation pour une expertise",
         "Fourchette toujours affichée ; outil de surveillance, pas d'expertise"),
        ("Lire Shapley comme une causalité",
         "Présenté comme un partage de variance entre blocs corrélés"),
        ("Annonces : prix affichés, Paris seul",
         "Environ 5 % au-dessus des prix de vente ; résultats présentés à part, sans "
         "extrapolation"),
        ("Ancrer les prix du marché",
         "Un outil diffusé peut influencer les prix : fourchette et décomposition "
         "toujours affichées"),
    ]
    if partie in (None, 1):
        with carte("fin_1"):
            bandeau_recit(
                "Conclusion", "Ce qu'on retient du projet",
                "<b>La question :</b> dans quelle mesure les caractéristiques d'un logement, "
                "sa localisation et son environnement socio-économique expliquent-ils son prix ?",
                pct(parts["B"] + parts["C"]),
                "des écarts de prix au m² s'expliquent par l'environnement. Le reste du projet "
                "dit comment le mesurer honnêtement, et ce qu'on peut en faire.")
            st.markdown('<p class="grp">Trois enseignements</p><div class="gb-liste">' + "".join(
                f'<div class="gb-e"><div class="gb-n">{i}</div><div><p class="gb-t">{t}</p>'
                f'<p class="gb-d">{d}</p></div></div>' for i, (t, d) in enumerate(lecons, 1))
                + "</div>", unsafe_allow_html=True)
            st.markdown('<p class="grp" style="margin-top:18px">Impacts</p>'
                        '<div class="pj-grille" style="grid-template-columns:repeat(3,1fr)">'
                        + "".join(f'<div class="pj-et"><p class="pj-u">{t}</p>'
                                  f'<p class="rc-rc" style="margin:2px 0 4px !important">{c}</p>'
                                  f'<p class="pj-ud">{d}</p></div>' for t, c, d in impacts)
                        + "</div>", unsafe_allow_html=True)
    if partie in (None, 2):
        with carte("fin_2"):
            if partie == 2:
                st.markdown('<div class="tt"><div style="flex:1"><p class="rc-e">Et après ?</p>'
                            '<p class="rc-t">Limites, risques et suites</p></div></div>',
                            unsafe_allow_html=True)
            st.markdown('<p class="grp">Risques et traitements</p><table class="vz-t">'
                        '<tr><th>Risque</th><th>Traitement</th></tr>' + "".join(
                            f"<tr><td style='white-space:normal'>{a}</td><td>{b}</td></tr>"
                            for a, b in risques) + "</table>", unsafe_allow_html=True)
            g, d = st.columns(2, gap="medium")
            g.markdown(
                '<p class="grp" style="margin-top:20px">Limites des données</p><ul class="pj-li">'
                '<li><b>DVF</b> ne connaît ni l\'étage, ni le DPE, ni l\'état du logement ; '
                'caves et parkings y sont confondus.</li>'
                '<li><b>Environ ±20 %</b> restent irréductibles avec DVF seul : huit ventes sur '
                'dix entre −20 % et +24 % du prix estimé.</li>'
                '<li><b>Une seule année</b> (2025) : pas d\'effet du temps ni des taux.</li>'
                '</ul>', unsafe_allow_html=True)
            d.markdown(
                '<p class="grp" style="margin-top:20px">Pour aller plus loin</p><ul class="pj-li">'
                '<li><b>Le marché locatif</b> : mêmes blocs, loyer au m², rendement locatif '
                'par quartier.</li>'
                '<li><b>Le coût des travaux</b> : estimer l\'état à partir des photos et en '
                'déduire une décote chiffrée.</li>'
                '<li><b>D\'autres informations</b> : orientation, vis-à-vis, nuisances '
                'sonores, copropriété.</li>'
                '<li><b>Plusieurs années</b> DVF (2021-2025) pour suivre les prix et '
                'remettre le modèle à jour.</li></ul>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 10. DESIGN « SOUTENANCE » — une scène à la fois, comme un diaporama vivant
# ---------------------------------------------------------------------------
# Les mêmes fenêtres que les onglets, mais affichées une par une : un rail en haut
# (4 étapes, un trait par scène), les flèches ← → du clavier, et seule la scène
# affichée est calculée (changement de scène quasi immédiat).
def scene_ouverture():
    n_brut = lire_sql("SELECT MAX(lignes) n FROM entonnoir")
    n_brut = int(n_brut.n.iloc[0]) if len(n_brut) and pd.notna(n_brut.n.iloc[0]) else 448405
    n_tx = compter("transactions") or 119050
    a = lire_annonces("SELECT COUNT(*) n FROM annonces")
    n_ann = int(a.n.iloc[0]) if len(a) else 4633
    p = lire_annonces("SELECT COUNT(*) n FROM photos_fichiers WHERE statut = 'ok'")
    n_ph = int(p.n.iloc[0]) if len(p) else 40608
    chiffres = [(milliers(n_brut), "lignes brutes DVF 2025"),
                (milliers(n_tx), "ventes retenues en Île-de-France"),
                (milliers(n_ann), "annonces parisiennes"),
                (milliers(n_ph), "photos analysées")]
    plan = [(1, "Le marché", "Nettoyer DVF, modéliser, et répondre à la question."),
            (2, "Estimer un bien", "Un prix, une fourchette mesurée, une explication en euros."),
            (3, "Ce que DVF ne voit pas", "Texte et photos des annonces, réseau de neurones."),
            (4, "Bob · et après ?", "Un assistant conversationnel, puis les enseignements.")]
    premiere = {c: next(j for j, sc in enumerate(SCENES) if sc[0] == c) for c, _, _ in plan}
    st.markdown(
        '<div class="hero"><p class="hero-e">Executive Certificate IA-03 · CentraleSupélec</p>'
        '<p class="hero-t">L’anatomie du prix immobilier</p>'
        '<p class="hero-q">Dans quelle mesure <b>les caractéristiques d\'un logement</b>, '
        '<b>sa localisation</b> et <b>son environnement socio-économique</b> expliquent-ils '
        'son prix ?</p><p class="hero-a">Adrien Gandrillon</p>'
        '<div class="hero-ch">' + "".join(
            f'<div><p class="hero-n">{v}</p><p class="hero-l">{l}</p></div>'
            for v, l in chiffres) + '</div><div class="hero-pl">' + "".join(
            f'<a class="hero-c" data-scene="{premiere[c]}"><span>Étape {c}</span><b>{t}</b>'
            f'<i>{d}</i></a>' for c, t, d in plan) + "</div></div>", unsafe_allow_html=True)


def _s(*fonctions):
    """Une scène faite de plusieurs morceaux affichés à la suite."""
    def scene():
        for f in fonctions:
            f()
    return scene


# (étape, repère, titre court, fonction)
SCENES = [
    (0, "", "Ouverture", scene_ouverture),
    (1, "1", "L'énigme", lambda: intro(1)),
    (1, "1.1", "Nettoyer, puis observer", section_carte_recit),
    (1, "1.2", "Modéliser", section_moteur_gb),
    (1, "1.3", "Vérifier", section_regression),
    (1, "1.4", "Répondre à la question", section_parts),
    (1, "1.5", "Détailler", section_importance),
    (1, "1.6", "Segmenter", _s(section_clustering, lambda: conclusion(1))),
    (2, "2.1", "Estimer", section_pricer),
    (2, "2.2", "Situer", section_situer),
    (2, "2.3", "Mettre à l'épreuve", _s(section_epreuve, lambda: conclusion(2))),
    (3, "3", "Les annonces", lambda: intro(3)),
    (3, "3.1", "Collecter", section_collecte_annonces),
    (3, "3.2", "Mesurer", section_decomposition_annonces),
    (3, "3.3", "Expliquer", section_effets_annonces),
    (3, "3.4", "Comparer", section_modeles_annonces),
    (3, "3.5", "Explorer", section_explorer_annonce),
    (3, "3.6", "Détecter", _s(section_bonnes_affaires, lambda: conclusion(3))),
    (4, "4.1", "Bob", _s(lambda: intro(4), onglet_assistant)),
    (4, "4.2", "Enseignements", lambda: fin_projet(1)),
    (4, "4.3", "Limites et suites", lambda: fin_projet(2)),
]
NOMS_ETAPES = {1: "Le marché", 2: "Estimer un bien", 3: "Ce que DVF ne voit pas",
               4: "Bob · et après ?"}
BOUTON_PLEIN_ECRAN_PAGE = ('<button class="fs-btn" type="button" data-cible="page" '
                           'aria-label="Plein écran">⤢ Plein écran</button>')


def nom_scene(j):
    _, repere, titre, _ = SCENES[j]
    return f"{repere} · {titre}" if repere else titre


def rail_html(i):
    """Rail de navigation : les 4 étapes, un trait par scène, la scène en cours."""
    groupes = ""
    for c, nom in NOMS_ETAPES.items():
        js = [j for j, sc in enumerate(SCENES) if sc[0] == c]
        traits = "".join(
            f'<a class="rl-p{" on" if j == i else (" vu" if j < i else "")}" '
            f'data-scene="{j}" title="{nom_scene(j)}"></a>' for j in js)
        groupes += (f'<div class="rl-c{" on" if c == SCENES[i][0] else ""}">'
                    f'<a class="rl-n" data-scene="{js[0]}">{c} · {nom}</a>'
                    f'<div class="rl-pts">{traits}</div></div>')
    return (f'<div class="rl"><a class="rl-m" data-scene="0" title="Ouverture">L’anatomie '
            f'du prix immobilier</a><div class="rl-g">{groupes}</div><div class="rl-d">'
            f'<span class="rl-k" title="{nom_scene(i)}"><b>{i + 1}</b> / {len(SCENES)}</span>'
            f'<span class="rl-h" id="pe-chrono" title="Temps écoulé · clic pour remettre à '
            f'zéro">0:00</span>'
            f'<a class="rl-b" data-scene="prec" title="Scène précédente (←)">←</a>'
            f'<a class="rl-b" data-scene="suiv" title="Scène suivante (→)">→</a>'
            f'{BOUTON_PLEIN_ECRAN_PAGE}</div></div>')


def _aller_scene(j):
    st.session_state["scene"] = max(0, min(len(SCENES) - 1, int(j)))


def page_scenes():
    s = st.session_state
    i = max(0, min(len(SCENES) - 1, int(s.get("scene", 0))))
    s["scene"] = i
    with st.container(key="rail"):
        st.markdown(rail_html(i), unsafe_allow_html=True)
    # Boutons invisibles : le rail (HTML) et les flèches du clavier cliquent dessus,
    # c'est le seul moyen pour du HTML de changer l'état de Streamlit.
    with st.container(key="nav_cachee"):
        st.button("prec", key="nav_prec", on_click=_aller_scene, args=(i - 1,))
        st.button("suiv", key="nav_suiv", on_click=_aller_scene, args=(i + 1,))
        for j in range(len(SCENES)):
            st.button(str(j), key=f"nav_{j}", on_click=_aller_scene, args=(j,))
    with st.container(key=f"scene_{i}"):
        SCENES[i][3]()
    # navigation visible en bas (fonctionne même si le script du rail est bloqué)
    a, _, b = st.columns([1.2, 1.6, 1.2])
    if i > 0:
        a.button(f"←  {nom_scene(i - 1)}", key="bas_prec", on_click=_aller_scene,
                 args=(i - 1,), width="stretch")
    if i < len(SCENES) - 1:
        b.button(f"{nom_scene(i + 1)}  →", key="bas_suiv", on_click=_aller_scene,
                 args=(i + 1,), width="stretch")
    # choix du design : en pied de page, hors du champ pendant la soutenance
    with st.container(key="pied"):
        g, d = st.columns([1.6, 1], vertical_alignment="center")
        g.markdown('<p class="pied-t">← → ou la télécommande pour avancer (la carte et ses '
                   'étapes comprises) · clic sur le rail pour sauter à une scène · le '
                   'chrono démarre au premier changement de scène, clic pour le remettre '
                   'à zéro</p>', unsafe_allow_html=True)
        with d:
            selecteur_style()


# ---------------------------------------------------------------------------
# Téléphone : les grilles à plusieurs colonnes passent en une colonne, les boutons
# plein écran et le mode présentation (inutiles au doigt) disparaissent.
CSS_MOBILE = """<style>
@media (max-width: 700px) {
  .rc, .cc, .en, .bl, .vz-flux, .pj-grille,
  [class*="st-key-carte_"] [style*="grid-template-columns"] {
    grid-template-columns: 1fr !important; }
  .rc { gap: 12px !important; padding: 12px !important; }
  .io { flex-direction: column; padding: 14px !important; }
  .io-t { font-size: 19px !important; }
  .fs-btn, .st-key-mode_presentation { display: none !important; }
  .vz-ligne > * { flex: 1 1 100% !important; min-width: 0 !important; }
  .qp { margin-bottom: 8px; }
  .ep, .vz-t { display: block; overflow-x: auto; }
  .ep { font-size: 11.5px !important; }
  .ep td, .ep th { padding: 6px 4px !important; }
  .ep td:nth-child(2), .ep th:nth-child(2) { display: none; }
  .ep td:nth-child(3), .ep td:nth-child(4) { white-space: nowrap; }
  [role="tablist"] { max-width: 100% !important; }
  [data-testid="stTab"] p { font-size: 13px !important; }
  .block-container, [data-testid="stMainBlockContainer"] {
    padding-left: 12px !important; padding-right: 12px !important; }
}
/* écran tactile : la petite carte du bien devient une image, la page défile dessus */
@media (pointer: coarse) {
  [data-testid="stDeckGlJsonChart"] { pointer-events: none; }
}
</style>"""


st.set_page_config(page_title="L'anatomie du prix immobilier — IDF", layout="wide",
                   initial_sidebar_state="collapsed")
with st.container(key="styles"):
    st.markdown(CSS + CSS_RECIT + CSS_VISUELS + CSS_SCENES + CSS_MOBILE + CSS_ALERTES,
                unsafe_allow_html=True)
if MODE_SCENES:
    activer_plein_ecran()
    page_scenes()
else:
    entete()
    question_projet()
    activer_plein_ecran()
    if EN_LIGNE:
        (o_marche, o_pricing, o_annonces, o_suite) = st.tabs(
            ["1 · Le marché · DVF", "2 · Estimer un bien · DVF",
             "3 · Ce que DVF ne voit pas · annonces", "4 · Bob · et après ?"])
        with o_marche:
            onglet_marche()
        with o_pricing:
            onglet_estimer()
        with o_annonces:
            onglet_annonces_recit()
        with o_suite:
            onglet_suite_en_ligne()
    else:
        (o_marche, o_pricing, o_annonces, o_bob) = st.tabs(
            ["1 · Le marché · DVF", "2 · Estimer un bien · DVF",
             "3 · Ce que DVF ne voit pas · annonces", "4 · Bob · et après ?"])
        with o_marche:
            onglet_marche()
        with o_pricing:
            onglet_estimer()
        with o_annonces:
            onglet_annonces_recit()
        with o_bob:
            onglet_bob()
css_hauteurs_mobile()
