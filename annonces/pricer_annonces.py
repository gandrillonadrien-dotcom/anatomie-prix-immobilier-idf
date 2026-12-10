"""
pricer_annonces.py — Estimer le prix d'un appartement parisien à partir d'une fiche.

Module PARTAGÉ entre l'entraînement (sauver_pricer_annonces.py) et l'application
(onglet « Assistant de pricing ») : une fiche saisie dans l'app est transformée
exactement comme les annonces d'entraînement. Les transformations reprennent
celles de entrainer_annonces.py (variables_tabulaires) ; sauver_pricer_annonces.py
vérifie à chaque lancement que les deux donnent le même résultat.

Fiche : dictionnaire de valeurs brutes. Toute valeur absente (None) est
remplacée par celle de l'appartement de référence de l'arrondissement : une
information inconnue ne pousse le prix ni vers le haut ni vers le bas.

Décomposition : le prix estimé est comparé à celui de l'appartement de
référence, de même surface, dans le même arrondissement. L'écart est réparti
entre 6 groupes d'informations par la méthode de Shapley (moyenne sur tous les
ordres d'ajout, comme le camembert de l'onglet pricing) : les contributions
s'additionnent exactement, en euros.
"""

import itertools
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "pipeline"))
from variables import blocs, preparer      # noqa: E402

FICHIER_PRICER = RACINE / "data" / "annonces" / "pricer_annonces.joblib"
if not FICHIER_PRICER.exists():         # version en ligne : le modèle seul, sans les annonces
    FICHIER_PRICER = RACINE / "data" / "pricer_annonces.joblib"
DPE_ORDRE = {c: i for i, c in enumerate("ABCDEFG", start=1)}
DIM_ACP = 64
MOTS_MIN_DESCRIPTION = 8       # en dessous, la description n'est pas utilisée

NOMS_A = ["log_surf", "nb_pieces", "nb_chambres"]
NOMS_AP = ["etage", "dernier_etage", "ascenseur", "etage_sans_ascenseur", "cave",
           "balcon", "terrasse", "jardin", "parking", "gardien", "calme",
           "log_surface_exterieure", "dpe", "dpe_non_communique"]
NOMS_B = blocs("Appartement")["B"]
NOMS_C = blocs("Appartement")["C"]
NOMS_D = [f"texte_{i}" for i in range(DIM_ACP)]
COLONNES = {"sans_texte": NOMS_A + NOMS_AP + NOMS_B + NOMS_C,
            "avec_texte": NOMS_A + NOMS_AP + NOMS_B + NOMS_C + NOMS_D}

# Champs bruts de la fiche (ce que l'utilisateur ou l'assistant renseigne)
CHAMPS_BIEN = ["surface", "nb_pieces", "nb_chambres", "etage", "dernier_etage",
               "ascenseur", "cave", "balcon", "terrasse", "jardin", "parking",
               "gardien", "calme", "surface_exterieure", "dpe"]

# Groupes de la décomposition (variables du modèle)
GROUPES = {
    "Agencement (pièces, chambres)": ["nb_pieces", "nb_chambres"],
    "Étage et ascenseur": ["etage", "dernier_etage", "ascenseur",
                           "etage_sans_ascenseur"],
    "Extérieurs et annexes": ["cave", "balcon", "terrasse", "jardin", "parking",
                              "gardien", "calme", "log_surface_exterieure"],
    "DPE": ["dpe", "dpe_non_communique"],
    "Emplacement précis (adresse)": NOMS_B + NOMS_C,
    "Description": NOMS_D,
}


# ------------------------------------------------------------ transformations
def variables_bien(a):
    """Blocs A et A' à partir des colonnes brutes (mêmes formules que
    entrainer_annonces.variables_tabulaires)."""
    ext = a.surface_balcon + a.surface_terrasse + a.surface_jardin
    return pd.DataFrame({
        "log_surf": np.log(a.surface.astype(float)),
        "nb_pieces": a.nb_pieces.astype(float),
        "nb_chambres": a.nb_chambres.astype(float),
        "etage": a.etage.astype(float),
        "dernier_etage": a.dernier_etage.astype(float),
        "ascenseur": a.ascenseur.astype(float),
        "etage_sans_ascenseur": (a.etage * (1 - a.ascenseur)).astype(float),
        "cave": a.cave.astype(float), "balcon": a.balcon.astype(float),
        "terrasse": a.terrasse.astype(float), "jardin": a.jardin.astype(float),
        "parking": a.parking.astype(float), "gardien": a.gardien.astype(float),
        "calme": a.calme.astype(float),
        "log_surface_exterieure": np.log1p(ext.astype(float)),
        "dpe": a.dpe.map(DPE_ORDRE).fillna(4).astype(float),
        "dpe_non_communique": (a.dpe == "non communiqué").astype(float),
    }, index=a.index)


def variables_emplacement(a):
    """Blocs B et C : exactement les transformations de DVF (variables.py)."""
    dvf = a.assign(surface_reelle_bati=a.surface, nombre_pieces_principales=a.nb_pieces,
                   nb_dependances=a.cave + a.parking)
    X = preparer(dvf, "Appartement")
    return X[NOMS_B + NOMS_C]


def tableau(a):
    """Annonces (colonnes brutes, enrichies) -> variables A, A', B, C nommées."""
    return pd.concat([variables_bien(a), variables_emplacement(a)], axis=1)


# ------------------------------------------------------------ texte
def nombre_mots(texte):
    return len((texte or "").split())


def preparer_description(texte):
    """Mêmes masquages que vecteurs_texte.py (montants) avant CamemBERT."""
    sys.path.insert(0, str(RACINE / "annonces"))
    from vecteurs_texte import masquer_montants   # même fonction qu'à l'entraînement
    return re.sub(r"\s+", " ", masquer_montants(texte or "")).strip()


# ------------------------------------------------------------ estimation
def _bruts(fiche, ref):
    """Fiche complétée par l'appartement de référence pour les champs inconnus."""
    b = {}
    for c in CHAMPS_BIEN:
        v = fiche.get(c)
        b[c] = ref[c] if v is None else v
    return b


def _ligne_brute(b, emplacement):
    d = {"surface": float(b["surface"]), "nb_pieces": b["nb_pieces"],
         "nb_chambres": b["nb_chambres"], "etage": b["etage"],
         "dernier_etage": int(bool(b["dernier_etage"])),
         "ascenseur": int(bool(b["ascenseur"])), "cave": int(bool(b["cave"])),
         "balcon": int(bool(b["balcon"])), "terrasse": int(bool(b["terrasse"])),
         "jardin": int(bool(b["jardin"])), "parking": int(bool(b["parking"])),
         "gardien": int(bool(b["gardien"])), "calme": int(bool(b["calme"])),
         "surface_balcon": float(b["surface_exterieure"] or 0),
         "surface_terrasse": 0.0, "surface_jardin": 0.0, "dpe": b["dpe"]}
    return pd.DataFrame([d])


def references_pieces(pricer, surface):
    """Pièces et chambres les plus courantes à cette surface (annonces de Paris)."""
    s = pricer["surfaces"]
    for marge in (0.10, 0.20, 0.35, 0.6):
        m = (s["surface"] >= surface * (1 - marge)) & (s["surface"] <= surface * (1 + marge))
        if m.sum() >= 30:
            break
    return (int(np.median(s["nb_pieces"][m])) if m.any() else 2,
            int(np.median(s["nb_chambres"][m])) if m.any() else 1)


def shapley(valeurs, groupes):
    """valeurs[frozenset(groupes)] -> contribution de chaque groupe (additive)."""
    n = len(groupes)
    out = {}
    for g in groupes:
        autres = [x for x in groupes if x != g]
        tot = 0.0
        for k in range(n):
            poids = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
            for S in itertools.combinations(autres, k):
                S = frozenset(S)
                tot += poids * (valeurs[S | {g}] - valeurs[S])
        out[g] = tot
    return out


def estimer(pricer, fiche, arrondissement, emplacement=None, vecteur_texte=None):
    """Estimation complète d'une fiche.

    pricer         : dictionnaire chargé depuis pricer_annonces.joblib
    fiche          : champs bruts (CHAMPS_BIEN), None = inconnu ; surface obligatoire
    arrondissement : 1 à 20
    emplacement    : DataFrame d'une ligne (variables de localisation brutes, comme
                     annonces_enrichies) pour une adresse précise, sinon None
    vecteur_texte  : vecteur CamemBERT (768, normé) de la description, sinon None
    """
    arr = int(arrondissement)
    ref = dict(pricer["references"][arr]["bruts"])
    surface = float(fiche["surface"])
    ref["surface"] = surface
    ref["nb_pieces"], ref["nb_chambres"] = references_pieces(pricer, surface)

    cle = "avec_texte" if vecteur_texte is not None else "sans_texte"
    modele = pricer["modeles"][cle]
    cols = COLONNES[cle]

    # ligne du bien et ligne de référence, dans l'espace des variables du modèle
    x_ref = variables_bien(_ligne_brute(ref, None)).iloc[0].to_dict()
    x_bien = variables_bien(_ligne_brute(_bruts(fiche, ref), None)).iloc[0].to_dict()
    x_ref.update(pricer["references"][arr]["emplacement"])
    if emplacement is not None:
        e = emplacement.assign(surface=surface, nb_pieces=1, cave=0, parking=0)
        x_bien.update(variables_emplacement(e).iloc[0].to_dict())
    else:
        x_bien.update(pricer["references"][arr]["emplacement"])
    if cle == "avec_texte":
        d_ref = pricer["references"][arr]["texte"]
        d_bien = pricer["acp"].transform(np.asarray(vecteur_texte, float)[None, :])[0]
        x_ref.update(dict(zip(NOMS_D, d_ref)))
        x_bien.update(dict(zip(NOMS_D, d_bien)))

    groupes = [g for g, v in GROUPES.items()
               if (g != "Description" or cle == "avec_texte")
               and (g != "Emplacement précis (adresse)" or emplacement is not None)]
    sous = [frozenset(S) for k in range(len(groupes) + 1)
            for S in itertools.combinations(groupes, k)]
    lignes = []
    for S in sous:
        x = dict(x_ref)
        for g in S:
            for c in GROUPES[g]:
                x[c] = x_bien[c]
        lignes.append(x)
    X = pd.DataFrame(lignes)[cols]
    prix = np.exp(modele.predict(X)) * surface
    valeurs = dict(zip(sous, prix))
    contrib = shapley(valeurs, groupes) if groupes else {}

    total = float(valeurs[frozenset(groupes)])
    q = pricer["fourchettes"][cle]
    return {
        "prix": total, "prix_m2": total / surface,
        "prix_reference": float(valeurs[frozenset()]),
        "reference": {"surface": surface, "nb_pieces": ref["nb_pieces"],
                      "nb_chambres": ref["nb_chambres"], "etage": ref["etage"],
                      "ascenseur": ref["ascenseur"], "dpe": ref["dpe"]},
        "contributions": contrib,
        "fourchette_50": (total * np.exp(q["p25"]), total * np.exp(q["p75"])),
        "fourchette_80": (total * np.exp(q["p10"]), total * np.exp(q["p90"])),
        "modele": cle, "r2_prix_m2": pricer["r2"][cle],
        "mediane_arr_m2": pricer["references"][arr]["mediane_prix_m2"],
        "nb_annonces_arr": pricer["references"][arr]["nb_annonces"],
        "champs_completes": [c for c in CHAMPS_BIEN if fiche.get(c) is None],
    }
