"""
variables.py — Préparation des variables du modèle et décomposition par blocs.

Module PARTAGÉ entre l'entraînement (entrainer.py) et l'application (app.py).
Un bien estimé dans l'app doit être préparé exactement comme les ventes
d'entraînement : toute divergence entre les deux fausserait silencieusement
les estimations. D'où un seul endroit pour ce code.

Contenu :
  - filtrer()        : les ventes utilisables pour un type de bien
  - preparer()       : transformations (log, seuils) -> matrice du modèle
  - blocs()          : répartition des variables en blocs A / B / C
  - colonnes()       : variables d'un sous-ensemble de blocs ("AB", "ABC"...)
  - shapley_blocs()  : contribution de chaque bloc, moyennée sur les 6 ordres
"""

from itertools import permutations

import numpy as np
import pandas as pd

CATEGORIES_BPE = ["commerce_alim", "ecole_primaire", "college", "lycee",
                  "culture", "sante_etab", "grande_surface", "sup"]

DISTANCE_MIN = 20          # mètres : en dessous, le log n'a plus de sens
TYPES = ("Appartement", "Maison")
SOUS_ENSEMBLES = ("A", "B", "C", "AB", "AC", "BC", "ABC")
LIBELLES_BLOCS = {"A": "Physique", "B": "Localisation", "C": "Socio-économique"}

_DISTANCES = (["dist_metro", "dist_rer", "dist_train", "dist_bus"]
              + [f"dist_{k}" for k in CATEGORIES_BPE])
_COMPTAGES = (["nb_arrets_bus_500m", "nb_lignes_800m", "nb_lignes_2000m",
               "prox_rel_station"]
              + [f"nb_{k}_1000m" for k in CATEGORIES_BPE])
_SOCIO = ["niveau_vie", "tx_pauvrete", "tx_proprio", "tx_maison", "tx_log_soc",
          "tx_bati_av45", "tx_bati_ap90", "surf_moy_logement", "tx_enfants",
          "tx_65_plus"]


LIBELLES_VARIABLES = {
    "log_surf": "Surface", "nombre_pieces_principales": "Nombre de pièces",
    "nb_dependances": "Dépendances", "log_terr": "Surface du terrain",
    "l_dist_metro": "Distance au métro", "l_dist_rer": "Distance au RER",
    "l_dist_train": "Distance au train", "l_dist_bus": "Distance au bus",
    "nb_arrets_bus_500m": "Arrêts de bus à 500 m",
    "nb_lignes_800m": "Lignes ferrées à 800 m",
    "nb_lignes_2000m": "Lignes ferrées à 2 km",
    "prox_rel_station": "Proximité relative à une gare",
    "l_dist_commerce_alim": "Distance aux commerces",
    "l_dist_ecole_primaire": "Distance à une école",
    "l_dist_college": "Distance à un collège", "l_dist_lycee": "Distance à un lycée",
    "l_dist_culture": "Distance à un équipement culturel",
    "l_dist_sante_etab": "Distance à un établissement de santé",
    "l_dist_grande_surface": "Distance à une grande surface",
    "l_dist_sup": "Distance à l'enseignement supérieur",
    "nb_commerce_alim_1000m": "Commerces à 1 km",
    "nb_ecole_primaire_1000m": "Écoles à 1 km",
    "nb_college_1000m": "Collèges à 1 km", "nb_lycee_1000m": "Lycées à 1 km",
    "nb_culture_1000m": "Équipements culturels à 1 km",
    "nb_sante_etab_1000m": "Santé à 1 km",
    "nb_grande_surface_1000m": "Grandes surfaces à 1 km",
    "nb_sup_1000m": "Enseignement supérieur à 1 km",
    "niveau_vie": "Niveau de vie du carreau", "tx_pauvrete": "Taux de pauvreté",
    "tx_proprio": "Part de propriétaires", "tx_maison": "Part de maisons",
    "tx_log_soc": "Part de logements sociaux",
    "tx_bati_av45": "Bâti d'avant 1945", "tx_bati_ap90": "Bâti d'après 1990",
    "surf_moy_logement": "Surface moyenne des logements",
    "tx_enfants": "Part d'enfants", "tx_65_plus": "Part de 65 ans et plus",
    "log_dens": "Densité d'habitants",
}


def filtrer(df, type_bien):
    """Ventes utilisables pour l'entraînement d'un type de bien.

    Maisons : terrain renseigné et non nul (89 % d'entre elles) — le terrain
    est une variable du bloc physique des maisons.
    """
    d = df[(df.type_local == type_bien) & df.niveau_vie.notna()]
    if type_bien == "Maison":
        d = d[d.surface_terrain.notna() & (d.surface_terrain > 0)]
    return d.reset_index(drop=True)


def preparer(df, type_bien):
    """Variables brutes (mètres, comptages, ratios) -> variables du modèle."""
    X = pd.DataFrame(index=df.index)
    X["log_surf"] = np.log(df["surface_reelle_bati"].astype(float))
    X["nombre_pieces_principales"] = df["nombre_pieces_principales"].astype(float)
    X["nb_dependances"] = df["nb_dependances"].astype(float)
    if type_bien == "Maison":
        X["log_terr"] = np.log(df["surface_terrain"].astype(float).clip(lower=1))
    for c in _DISTANCES:
        X["l_" + c] = np.log(df[c].astype(float).clip(lower=DISTANCE_MIN))
    for c in _COMPTAGES + _SOCIO:
        X[c] = df[c].astype(float)
    X["log_dens"] = np.log1p(df["densite_hab"].astype(float))
    return X


def blocs(type_bien):
    """Répartition des variables du modèle en trois blocs."""
    A = ["log_surf", "nombre_pieces_principales", "nb_dependances"]
    if type_bien == "Maison":
        A = A + ["log_terr"]
    B = ["l_" + c for c in _DISTANCES] + _COMPTAGES
    C = _SOCIO + ["log_dens"]
    return {"A": A, "B": B, "C": C}


def colonnes(sous_ensemble, type_bien):
    """Variables d'un sous-ensemble de blocs, dans un ordre fixe."""
    b = blocs(type_bien)
    return [c for bloc in "ABC" if bloc in sous_ensemble for c in b[bloc]]


def shapley_blocs(valeurs):
    """Contribution de chaque bloc, moyennée sur les 6 ordres d'ajout.

    `valeurs` associe à chaque sous-ensemble ("", "A", "AB", ..., "ABC") une
    grandeur : un R² (parts du camembert) ou une prédiction en €/m² (cascade
    du prix d'un bien). Les contributions s'additionnent exactement :
    somme = valeurs["ABC"] - valeurs[""].
    """
    cle = lambda s: "".join(sorted(s))
    contrib = {b: 0.0 for b in "ABC"}
    ordres = list(permutations("ABC"))
    for ordre in ordres:
        deja = ""
        for b in ordre:
            contrib[b] += (valeurs[cle(deja + b)] - valeurs[cle(deja)]) / len(ordres)
            deja += b
    return contrib
