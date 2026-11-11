"""
Crée dvf.db (SQLite) : les tables aux bons schémas + un jeu de démonstration
cohérent avec la maquette validée. Au fil du projet, ton pipeline remplacera
le contenu de chaque table par les vraies données (voir LISEZMOI).

Lancement :  python init_db.py
"""
import sqlite3
import numpy as np
import pandas as pd

DB = "dvf.db"
RNG = np.random.default_rng(42)
con = sqlite3.connect(DB)

# --- sources : état des bases (pastilles vertes de l'en-tête) --------------
pd.DataFrame({
    "source": ["DVF", "BPE", "IDFM", "Filosofi"],
    "descriptif": ["3,7 M lignes", "412 K équipements",
                   "12,4 K arrêts", "1 287 communes"],
    "statut": ["demo", "demo", "demo", "demo"],   # demo -> reel quand branché
}).to_sql("sources", con, if_exists="replace", index=False)

# --- entonnoir : rempli par le pipeline Phase 1 ----------------------------
pd.DataFrame({
    "etape": ["DVF brut France", "Île-de-France", "Ventes logements",
              "Après déduplication", "Échantillon final"],
    "nb_lignes": [3_700_000, 620_000, 410_000, 385_000, 356_000],
}).to_sql("entonnoir", con, if_exists="replace", index=False)

# --- transactions : ventes dédupliquées (démo synthétique) -----------------
n = 4000
communes = ["Paris 11e", "Vincennes", "Versailles", "Montreuil",
            "Créteil", "Évry-Courcouronnes", "Meaux"]
coefs = dict(zip(communes, [1.75, 1.35, 1.28, 1.05, 0.82, 0.55, 0.58]))
revenus = dict(zip(communes, [32000, 34500, 36200, 25800, 23100, 20400, 21900]))
com = RNG.choice(communes, n)
surface = np.clip(RNG.normal(60, 25, n), 15, 200).round(0)
pieces = np.clip((surface / 22 + RNG.normal(0, 0.6, n)).round(0), 1, 8)
maison = (RNG.random(n) < 0.25).astype(int)
parking = (RNG.random(n) < 0.35).astype(int)
cave = (RNG.random(n) < 0.45).astype(int)
dist_tr = np.clip(RNG.gamma(2, 250, n), 50, 2500).round(0)
coef = np.array([coefs[c] for c in com])
rev = np.array([revenus[c] for c in com])
logp = (8.72 + 0.95 * np.log(surface) + 0.03 * pieces - 0.08 * maison
        + 0.02 * parking + 0.01 * cave + np.log(coef)
        - 0.00012 * np.clip(dist_tr - 300, 0, None)
        + 0.25 * np.log(rev / 26500) + RNG.normal(0, 0.22, n))
pd.DataFrame({
    "id_mutation": [f"2025-{i:06d}" for i in range(n)],
    "commune": com,
    "type_local": np.where(maison == 1, "Maison", "Appartement"),
    "surface_reelle_bati": surface,
    "nombre_pieces_principales": pieces,
    "parking": parking, "cave": cave,
    "dist_transport_m": dist_tr,
    "revenu_median_commune": rev,
    "valeur_fonciere": np.exp(logp).round(-3),
}).to_sql("transactions", con, if_exists="replace", index=False)

# --- communes : agrégats + cluster (K-means réel en Phase 4) ---------------
tx = pd.read_sql("SELECT * FROM transactions", con)
agg = (tx.assign(ppm=tx.valeur_fonciere / tx.surface_reelle_bati)
       .groupby("commune")
       .agg(revenu_median=("revenu_median_commune", "first"),
            prix_median_m2=("ppm", "median"),
            nb_ventes=("id_mutation", "count")).reset_index())
ordre = agg.sort_values("prix_median_m2", ascending=False)["commune"].tolist()
cl_map = {ordre[0]: 0, ordre[1]: 1, ordre[2]: 1, ordre[3]: 2,
          ordre[4]: 2, ordre[5]: 3, ordre[6]: 3}
agg["cluster"] = agg["commune"].map(cl_map)
agg["lat"] = agg["commune"].map({
    "Paris 11e": 48.859, "Vincennes": 48.8475, "Versailles": 48.8049,
    "Montreuil": 48.8638, "Créteil": 48.7900,
    "Évry-Courcouronnes": 48.6296, "Meaux": 48.9603})
agg["lon"] = agg["commune"].map({
    "Paris 11e": 2.379, "Vincennes": 2.4386, "Versailles": 2.1204,
    "Montreuil": 2.4485, "Créteil": 2.4550,
    "Évry-Courcouronnes": 2.4290, "Meaux": 2.8880})
agg.to_sql("communes", con, if_exists="replace", index=False)

# --- poi : équipements géolocalisés (BPE + IDFM) ---------------------------
# Démo : POI RÉELS autour de Vincennes + commerces synthétiques dans 500 m.
reels = [
    ("BPE", "ecole", "École élém. Est-Libération", 48.8503917, 2.4453895),
    ("BPE", "ecole", "École Roland Vernaudon", 48.8468773, 2.4337799),
    ("BPE", "ecole", "École du Sud", 48.8465189, 2.4316579),
    ("IDFM", "station", "M1 Château de Vincennes", 48.8444064, 2.4399912),
    ("IDFM", "station", "RER A Vincennes", 48.8473577, 2.4333603),
    ("BPE", "espace_vert", "Bois de Vincennes", 48.8280, 2.4340),
]
ref_lat, ref_lon = 48.8479441, 2.4450573   # 12 rue de Fontenay (démo)
commerces = [("BPE", "commerce", f"Commerce {i+1}",
              ref_lat + RNG.normal(0, 0.0025),
              ref_lon + RNG.normal(0, 0.0035)) for i in range(30)]
pd.DataFrame(reels + commerces,
             columns=["source", "categorie", "nom", "lat", "lon"]
             ).to_sql("poi", con, if_exists="replace", index=False)

con.commit(); con.close()
print(f"{DB} créé : {n} transactions, {len(agg)} communes, "
      f"{len(reels) + len(commerces)} POI, 4 sources, 5 étapes d'entonnoir.")
