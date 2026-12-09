"""
entrainer.py — Entraîne et sauvegarde les modèles de prix.

Pour chaque type de bien, 7 modèles de gradient boosting, un par
sous-ensemble de blocs (A, B, C, AB, AC, BC, ABC). Le modèle ABC donne
l'estimation ; les 7 ensemble permettent de décomposer le prix d'un bien en
contributions de blocs indépendantes de l'ordre.

Cible : log du prix au m². Le prix = prix au m² estimé x surface
(légèrement plus précis que de modéliser le prix total, cf. journal).

Écrit :
  data/modeles/<type>_<blocs>.joblib   les modèles
  table modeles_r2    R² de chaque sous-ensemble, sur le prix et le prix au m²
  table parts_blocs   parts du camembert (décomposition indépendante de l'ordre)
  table modeles_meta  référence, fourchette d'erreur, version de scikit-learn

Les modèles sauvegardés dépendent de la version de scikit-learn : après une
mise à jour de la bibliothèque, relancer ce script.

Usage (après charger_dvf.py et enrichir.py) :
    python pipeline/entrainer.py
    python pipeline/entrainer.py --predictions-seules
        réécrit seulement la table predictions_test avec les modèles déjà
        sauvegardés (même découpage, même échantillon) : ~1 min
"""

import argparse
import json
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from variables import (TYPES, SOUS_ENSEMBLES, LIBELLES_BLOCS, LIBELLES_VARIABLES,  # noqa: E402
                       blocs, filtrer, preparer, colonnes, shapley_blocs)

# --------------------------------------------------------------------------
# PARAMÈTRES
# --------------------------------------------------------------------------

RACINE = Path(__file__).resolve().parents[1]
BASE_SQLITE = RACINE / "data" / "dvf.db"
DOSSIER_MODELES = RACINE / "data" / "modeles"

PART_TEST = 0.2            # ventes tenues à l'écart pour mesurer les R²
N_ECHANTILLON = 2000       # prédictions de test conservées pour l'app
GRAINE = 0

# Configuration réglée en phase 3 (+0,5 point de R², confirmé sur 5 blocs)
PARAMETRES = dict(learning_rate=0.03, max_leaf_nodes=127, min_samples_leaf=20,
                  l2_regularization=1.0, max_iter=2000, early_stopping=True,
                  validation_fraction=0.1, n_iter_no_change=30,
                  random_state=GRAINE)


# Contraintes de monotonie : une dépendance ou un terrain plus grand ne peuvent
# pas faire baisser le prix. Sans elles, le modèle reproduisait le bruit des
# données (appartement moins cher avec 2 dépendances qu'avec 1). R² inchangé.
CONTRAINTES_MONOTONIE = {"nb_dependances": 1, "log_terr": 1}


def _nouveau_modele(cols):
    contraintes = {c: v for c, v in CONTRAINTES_MONOTONIE.items() if c in cols}
    return HistGradientBoostingRegressor(monotonic_cst=contraintes or None,
                                         **PARAMETRES)


# --------------------------------------------------------------------------
# ENTRAÎNEMENT
# --------------------------------------------------------------------------

def _decoupage(t, type_bien):
    """Données, cibles, découpage et échantillon de test : identiques partout."""
    d = filtrer(t, type_bien)
    X = preparer(d, type_bien)
    y_m2 = np.log(d["prix_m2"].values)
    log_surf = X["log_surf"].values
    i_tr, i_te = train_test_split(np.arange(len(d)), test_size=PART_TEST,
                                  random_state=GRAINE)
    ech = np.random.default_rng(GRAINE).choice(
        len(i_te), size=min(N_ECHANTILLON, len(i_te)), replace=False)
    return d, X, y_m2, log_surf, i_tr, i_te, ech


def _lignes_predictions(type_bien, s, p_m2, y_m2, log_surf, i_te, ech, d=None):
    """Nuages « observé / prédit » : prix au m² ET surface, pour pouvoir
    afficher le prix au m² (axe principal de l'app) ou le prix total.
    Avec d : commune, surface et pièces de la vente, pour montrer dans l'app
    quelques ventes réelles jamais vues par le modèle."""
    lignes = []
    for j in ech:
        ligne = {"type": type_bien, "sous_ensemble": s,
                 "log_prix_m2_obs": float(y_m2[i_te][j]),
                 "log_prix_m2_pred": float(p_m2[j]),
                 "log_surf": float(log_surf[i_te][j]),
                 "log_prix_obs": float(y_m2[i_te][j] + log_surf[i_te][j]),
                 "log_prix_pred": float(p_m2[j] + log_surf[i_te][j])}
        if d is not None:
            v = d.iloc[i_te[j]]
            ligne.update(nom_commune=str(v.get("nom_commune", "")),
                         surface=float(v["surface_reelle_bati"]),
                         nb_pieces=int(v["nombre_pieces_principales"]))
        lignes.append(ligne)
    return lignes


def entrainer_type(t, type_bien):
    """Entraîne les 7 modèles d'un type de bien et mesure leurs R²."""
    d, X, y_m2, log_surf, i_tr, i_te, ech = _decoupage(t, type_bien)
    y_prix = y_m2 + log_surf                       # = log(valeur foncière)
    print(f"\n{type_bien} : {len(d):,} ventes "
          f"({len(i_tr):,} entraînement, {len(i_te):,} test)")

    r2 = []
    iterations_abc = None
    predictions = []
    for s in SOUS_ENSEMBLES:
        t0 = time.time()
        cols = colonnes(s, type_bien)
        m = _nouveau_modele(cols).fit(X.iloc[i_tr][cols], y_m2[i_tr])
        p_m2 = m.predict(X.iloc[i_te][cols])

        # R² sur le prix total. Si le bloc physique est présent, le modèle
        # connaît la surface : prix = prix au m² x surface. Sinon, il ne la
        # connaît pas — il faut un modèle entraîné directement sur le prix.
        if "A" in s:
            r2_prix = r2_score(y_prix[i_te], p_m2 + log_surf[i_te])
        else:
            m_prix = _nouveau_modele(cols).fit(X.iloc[i_tr][cols], y_prix[i_tr])
            r2_prix = r2_score(y_prix[i_te], m_prix.predict(X.iloc[i_te][cols]))

        joblib.dump({"modele": m, "colonnes": cols, "type": type_bien,
                     "sous_ensemble": s, "sklearn": sklearn.__version__},
                    DOSSIER_MODELES / f"{type_bien.lower()}_{s}.joblib",
                    compress=3)
        r2.append({"type": type_bien, "sous_ensemble": s,
                   "r2_prix": float(r2_prix),
                   "r2_prix_m2": float(r2_score(y_m2[i_te], p_m2)),
                   "iterations": int(m.n_iter_)})
        print(f"  {s:<4} R² prix {r2_prix:.4f} | R² prix/m² "
              f"{r2[-1]['r2_prix_m2']:.4f} | {m.n_iter_} itérations | "
              f"{time.time() - t0:.0f} s")
        if s in ("A", "AB", "ABC"):          # la chaîne emboîtée A -> A+B -> A+B+C
            predictions += _lignes_predictions(type_bien, s, p_m2, y_m2, log_surf,
                                               i_te, ech, d)
        if s == "ABC":
            residus = y_prix[i_te] - (p_m2 + log_surf[i_te])
            iterations_abc = int(m.n_iter_)
            modele_abc = m

    # Parts du camembert : décomposition du R² indépendante de l'ordre
    parts = []
    for echelle, colonne in [("prix", "r2_prix"), ("prix_m2", "r2_prix_m2")]:
        v = {"": 0.0}
        v.update({r["sous_ensemble"]: r[colonne] for r in r2})
        contrib = shapley_blocs(v)
        for bloc, valeur in contrib.items():
            parts.append({"type": type_bien, "echelle": echelle, "bloc": bloc,
                          "libelle": LIBELLES_BLOCS[bloc], "part": float(valeur)})
        parts.append({"type": type_bien, "echelle": echelle, "bloc": "N",
                      "libelle": "Non expliqué", "part": float(1 - v["ABC"])})

    # Importance par permutation : ce dont le modèle DÉPEND une fois entraîné.
    # À ne pas confondre avec les parts du camembert, qui mesurent l'information
    # disponible (bloc retiré puis modèle réentraîné). La permutation fabrique
    # des biens impossibles (adresse parisienne, revenus de grande couronne),
    # ce qui gonfle les pertes : le classement À L'INTÉRIEUR d'un bloc est
    # fiable, les valeurs absolues ne le sont pas.
    print("  importance par permutation…")
    cols_abc = colonnes("ABC", type_bien)
    perm = permutation_importance(modele_abc, X.iloc[i_te][cols_abc], y_m2[i_te],
                                  scoring="r2", n_repeats=5, random_state=GRAINE)
    bloc_de = {c: b for b, liste in blocs(type_bien).items() for c in liste}
    importance = [{"type": type_bien, "bloc": bloc_de[c],
                   "libelle_bloc": LIBELLES_BLOCS[bloc_de[c]],
                   "variable": c, "libelle": LIBELLES_VARIABLES.get(c, c),
                   "perte_r2": float(v)}
                  for c, v in zip(cols_abc, perm.importances_mean)]

    meta = {"type": type_bien,
            "base_log_prix_m2": float(y_m2[i_tr].mean()),
            "n_entrainement": int(len(i_tr)), "n_test": int(len(i_te)),
            # fourchette : 80 % des ventes de test ont un écart dans cet intervalle
            "residu_p10": float(np.quantile(residus, 0.10)),
            "residu_p90": float(np.quantile(residus, 0.90)),
            # fourchette affichée : une vente sur deux tombe dans cet intervalle
            "residu_p25": float(np.quantile(residus, 0.25)),
            "residu_p75": float(np.quantile(residus, 0.75)),
            "rmse_log": float(np.sqrt(np.mean(residus ** 2))),
            "iterations_abc": iterations_abc,
            "sklearn": sklearn.__version__,
            "date": datetime.now().isoformat(timespec="seconds"),
            "parametres": json.dumps({k: v for k, v in PARAMETRES.items()})}
    return r2, parts, meta, importance, predictions


def entrainer(base=BASE_SQLITE):
    DOSSIER_MODELES.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(base) as conn:
        t = pd.read_sql("SELECT * FROM transactions_enrichies", conn)
    print(f"Transactions enrichies lues : {len(t):,} "
          f"(scikit-learn {sklearn.__version__})")

    tous_r2, toutes_parts, metas, importances, predictions = [], [], [], [], []
    for type_bien in TYPES:
        r2, parts, meta, importance, preds = entrainer_type(t, type_bien)
        tous_r2 += r2; toutes_parts += parts; metas.append(meta)
        importances += importance; predictions += preds

    with sqlite3.connect(base) as conn:
        pd.DataFrame(tous_r2).to_sql("modeles_r2", conn, if_exists="replace", index=False)
        pd.DataFrame(toutes_parts).to_sql("parts_blocs", conn, if_exists="replace", index=False)
        pd.DataFrame(metas).to_sql("modeles_meta", conn, if_exists="replace", index=False)
        pd.DataFrame(importances).to_sql("importance_variables", conn,
                                         if_exists="replace", index=False)
        pd.DataFrame(predictions).to_sql("predictions_test", conn,
                                         if_exists="replace", index=False)

    print("\nParts de la variance du prix expliquées (camembert) :")
    p = pd.DataFrame(toutes_parts)
    p = p[p.echelle == "prix"].pivot(index="libelle", columns="type", values="part")
    print((p * 100).round(1).to_string())
    print(f"\nÉcrit : {len(tous_r2)} modèles dans {DOSSIER_MODELES}, "
          f"tables modeles_r2, parts_blocs, modeles_meta")


def predictions_seules(base=BASE_SQLITE):
    """Réécrit predictions_test avec les modèles sauvegardés, sans réentraîner."""
    with sqlite3.connect(base) as conn:
        t = pd.read_sql("SELECT * FROM transactions_enrichies", conn)
    predictions = []
    for type_bien in TYPES:
        d, X, y_m2, log_surf, i_tr, i_te, ech = _decoupage(t, type_bien)
        for s in ("A", "AB", "ABC"):
            f = DOSSIER_MODELES / f"{type_bien.lower()}_{s}.joblib"
            m = joblib.load(f)
            p_m2 = m["modele"].predict(X.iloc[i_te][m["colonnes"]])
            print(f"  {type_bien:<11} {s:<4} R² prix/m² "
                  f"{r2_score(y_m2[i_te], p_m2):.4f}")
            predictions += _lignes_predictions(type_bien, s, p_m2, y_m2, log_surf,
                                               i_te, ech, d)
    with sqlite3.connect(base) as conn:
        pd.DataFrame(predictions).to_sql("predictions_test", conn,
                                         if_exists="replace", index=False)
    print(f"predictions_test réécrite : {len(predictions)} lignes")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions-seules", action="store_true",
                    help="réécrit predictions_test sans réentraîner")
    if ap.parse_args().predictions_seules:
        predictions_seules()
    else:
        entrainer()
