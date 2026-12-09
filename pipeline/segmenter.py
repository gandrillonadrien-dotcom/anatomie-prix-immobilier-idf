"""
segmenter.py — Segmentation K-means des communes en types de territoire.

Le K-means ne voit AUCUN prix : il regroupe les communes selon leurs seules
caractéristiques (revenus, desserte, densité, forme du bâti). Les prix ne sont
regardés qu'après coup. Question posée : des territoires qui se ressemblent
ont-ils des prix qui se ressemblent ? Validation indépendante du modèle
supervisé, par une méthode non supervisée.

Écrit :
  table segments_communes   code_commune -> segment
  table segments            profil de chaque segment (médianes, prix après coup)
  table segments_meta       k, silhouette, part des écarts de prix expliquée

Usage (après enrichir.py) :
    python pipeline/segmenter.py
"""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

RACINE = Path(__file__).resolve().parents[1]
BASE_SQLITE = RACINE / "data" / "dvf.db"

K = 6                     # saut de la part des prix expliquée entre 5 et 6
VENTES_MIN = 20           # en dessous, la médiane d'une commune est trop bruitée
GRAINE = 0


def profils_communes(t):
    """Une ligne par commune : médianes de ses ventes."""
    g = t.groupby("code_commune")
    c = pd.DataFrame({
        "nom_commune": g.nom_commune.first(),
        "code_departement": g.code_departement.first(),
        "nb_ventes": g.size(),
        "niveau_vie": g.niveau_vie.median(),
        "dist_metro": g.dist_metro.median(),
        "dist_train": g.dist_train.median(),
        "lignes_800m": g.nb_lignes_800m.mean(),
        "densite_hab": g.densite_hab.median(),
        "tx_maison": g.tx_maison.median(),
        "tx_log_soc": g.tx_log_soc.median(),
        "tx_bati_av45": g.tx_bati_av45.median(),
        "prix_median_m2": g.prix_m2.median(),      # NON utilisé par le K-means
    })
    return c[c.nb_ventes >= VENTES_MIN].dropna()


def variables_kmeans(c):
    """Variables de segmentation, centrées-réduites (aucune ne domine par son échelle)."""
    X = pd.DataFrame({
        "niveau_vie": c.niveau_vie,
        "log_dist_metro": np.log(c.dist_metro.clip(lower=50)),
        "log_dist_train": np.log(c.dist_train.clip(lower=50)),
        "lignes_800m": c.lignes_800m,
        "log_densite": np.log1p(c.densite_hab),
        "tx_maison": c.tx_maison,
        "tx_log_soc": c.tx_log_soc,
        "tx_bati_av45": c.tx_bati_av45,
    })
    return StandardScaler().fit_transform(X)


def nommer(profil):
    """Nom de chaque groupe d'après son PROFIL, jamais d'après son numéro.

    Les numéros du K-means sont arbitraires et peuvent changer d'une machine à
    l'autre ; les noms doivent suivre les caractéristiques.
    """
    reste = list(profil.index)
    noms = {}

    def prendre(critere, plus_grand, nom):
        choix = (profil.loc[reste, critere].idxmax() if plus_grand
                 else profil.loc[reste, critere].idxmin())
        noms[choix] = nom
        reste.remove(choix)

    prendre("lignes_800m", True, "Paris central")
    prendre("tx_log_soc", True, "Quartiers populaires denses")
    prendre("niveau_vie", True, "Proche banlieue aisée")
    prendre("tx_maison", False, "Villes moyennes de grande couronne")
    prendre("dist_train", False, "Pavillonnaire desservi par le Transilien")
    for g in reste:
        noms[g] = "Pavillonnaire de grande couronne"
    return noms


ORDRE = ["Paris central", "Proche banlieue aisée", "Quartiers populaires denses",
         "Villes moyennes de grande couronne",
         "Pavillonnaire desservi par le Transilien",
         "Pavillonnaire de grande couronne"]


def segmenter(base=BASE_SQLITE):
    with sqlite3.connect(base) as conn:
        t = pd.read_sql("SELECT * FROM transactions_enrichies", conn)
    c = profils_communes(t)
    Z = variables_kmeans(c)
    km = KMeans(K, n_init=20, random_state=GRAINE).fit(Z)
    c["groupe"] = km.labels_

    profil = c.groupby("groupe").agg(
        nb_communes=("nb_ventes", "size"), nb_ventes=("nb_ventes", "sum"),
        niveau_vie=("niveau_vie", "median"), dist_metro=("dist_metro", "median"),
        dist_train=("dist_train", "median"), lignes_800m=("lignes_800m", "median"),
        densite_hab=("densite_hab", "median"), tx_maison=("tx_maison", "median"),
        tx_log_soc=("tx_log_soc", "median"), tx_bati_av45=("tx_bati_av45", "median"),
        prix_median_m2=("prix_median_m2", "median"),
        prix_p25=("prix_median_m2", lambda s: s.quantile(0.25)),
        prix_p75=("prix_median_m2", lambda s: s.quantile(0.75)))
    noms = nommer(profil)
    profil["segment_nom"] = profil.index.map(noms)
    profil["segment"] = profil.segment_nom.map(ORDRE.index)
    c["segment"] = c.groupe.map(profil.segment)
    c["segment_nom"] = c.groupe.map(profil.segment_nom)

    # Test : quelle part des écarts de prix entre communes le type explique-t-il ?
    lp = np.log(c.prix_median_m2.values)
    moy = pd.Series(lp).groupby(c.segment.values).transform("mean").values
    r2_prix = 1 - ((lp - moy) ** 2).sum() / ((lp - lp.mean()) ** 2).sum()
    silhouette = silhouette_score(Z, km.labels_)

    with sqlite3.connect(base) as conn:
        c.reset_index()[["code_commune", "segment", "segment_nom"]].to_sql(
            "segments_communes", conn, if_exists="replace", index=False)
        profil.drop(columns=[]).reset_index(drop=True).sort_values("segment").to_sql(
            "segments", conn, if_exists="replace", index=False)
        pd.DataFrame([{"k": K, "nb_communes": len(c), "ventes_min": VENTES_MIN,
                       "silhouette": float(silhouette),
                       "r2_prix_explique": float(r2_prix)}]).to_sql(
            "segments_meta", conn, if_exists="replace", index=False)

    print(f"{len(c)} communes (>= {VENTES_MIN} ventes), k = {K}, "
          f"silhouette {silhouette:.3f}")
    print(f"Part des écarts de prix entre communes expliquée par le type "
          f"(sans avoir vu les prix) : {r2_prix:.1%}\n")
    p = profil.sort_values("segment")
    for r in p.itertuples():
        print(f"  {r.segment_nom:<42} {r.nb_communes:>4} communes   "
              f"niveau de vie {r.niveau_vie:>7,.0f} €   prix {r.prix_median_m2:>7,.0f} €/m²")


if __name__ == "__main__":
    segmenter()
