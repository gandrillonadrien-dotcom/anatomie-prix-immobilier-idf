"""
comparer_modeles.py — Compare trois algorithmes sur les mêmes données.

Régression linéaire (Ridge), Random Forest et gradient boosting, tous avec les
trois blocs de variables (A + B + C), en validation croisée à 5 blocs. Sert à
justifier le choix du gradient boosting dans la fenêtre 1.2 de l'application.

Mesure : le R² du prix au m² (la mesure commune à toute l'application). Le R² du
prix total, surface incluse, est gardé pour mémoire.

Le gradient boosting est celui de entrainer.py (mêmes paramètres, mêmes
contraintes de monotonie). La Random Forest garde les réglages de la phase 3
(100 arbres, un tiers des variables à chaque coupure, 5 ventes par feuille).

Écrit la table comparaison_modeles de data/dvf.db. Sans cette table,
l'application affiche les valeurs de repli inscrites dans app_v3.py
(REPLI_ALGOS), calculées par ce script.

Usage (après charger_dvf.py et enrichir.py, appli fermée, 3 à 5 minutes) :
    python pipeline/comparer_modeles.py
"""

import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from variables import TYPES, colonnes, filtrer, preparer          # noqa: E402
from entrainer import BASE_SQLITE, GRAINE, _nouveau_modele       # noqa: E402

NB_BLOCS = 5


def modeles(cols):
    return {
        "Ridge": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                               Ridge(alpha=1.0)),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_features=0.33, min_samples_leaf=5, n_jobs=-1,
            random_state=GRAINE),
        "Gradient boosting": _nouveau_modele(cols),
    }


def main():
    with sqlite3.connect(BASE_SQLITE) as con:
        t = pd.read_sql("SELECT * FROM transactions_enrichies", con)
    decoupe = KFold(NB_BLOCS, shuffle=True, random_state=GRAINE)
    lignes = []
    for type_bien in TYPES:
        d = filtrer(t, type_bien)
        cols = colonnes("ABC", type_bien)
        X = preparer(d, type_bien)[cols]
        y_m2 = np.log(d["prix_m2"].values)
        log_surf = np.log(d["surface_reelle_bati"].values)
        print(f"\n{type_bien} — {len(d):,} ventes, {len(cols)} variables".replace(",", " "))
        for nom, modele in modeles(cols).items():
            t0 = time.time()
            p = cross_val_predict(modele, X, y_m2, cv=decoupe)
            ligne = {"type": type_bien, "modele": nom,
                     "r2_prix_m2": float(r2_score(y_m2, p)),
                     "r2_prix": float(r2_score(y_m2 + log_surf, p + log_surf)),
                     "secondes": round(time.time() - t0, 1), "nb_ventes": len(d),
                     "nb_blocs": NB_BLOCS, "date": datetime.now().isoformat(timespec="seconds")}
            lignes.append(ligne)
            print(f"  {nom:18s} R² prix/m² {ligne['r2_prix_m2']:.3f}   "
                  f"R² prix total {ligne['r2_prix']:.3f}   {ligne['secondes']:.0f} s")
    with sqlite3.connect(BASE_SQLITE) as con:
        pd.DataFrame(lignes).to_sql("comparaison_modeles", con, if_exists="replace",
                                    index=False)
    print("\nTable comparaison_modeles écrite dans", BASE_SQLITE)


if __name__ == "__main__":
    main()
