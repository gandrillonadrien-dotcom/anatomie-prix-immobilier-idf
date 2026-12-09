"""
enrichir.py — Enrichissement géographique des transactions DVF.

Lit la table `transactions` produite par charger_dvf.py, charge les quatre
sources externes, les stocke dans dvf.db, et écrit `transactions_enrichies`.

  Source            Fichier attendu                     Bloc
  IDFM gares        emplacement-des-gares-idf.csv       B
  IDFM arrêts       arrets.csv                          B
  BPE équipements   bpe_idf.csv                         B
  Filosofi 200 m    filosofi_idf.csv                    C

Principe : le pipeline stocke des variables BRUTES (distances en mètres,
comptages, ratios). Les transformations (log, paliers, séparation Paris /
hors Paris) relèvent de la modélisation, pour pouvoir les retester sans
relancer l'enrichissement.

Usage (depuis n'importe quel dossier) :
    python pipeline/enrichir.py
"""

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from sklearn.neighbors import BallTree

# --------------------------------------------------------------------------
# PARAMÈTRES
# --------------------------------------------------------------------------

RACINE = Path(__file__).resolve().parents[1]
DOSSIER_SOURCES = RACINE / "data" / "sources"
BASE_SQLITE = RACINE / "data" / "dvf.db"

RAYON_TERRE = 6_371_000.0                  # mètres
BORNES_LAT = (48.0, 49.5)                  # même fenêtre que charger_dvf.py
BORNES_LON = (1.3, 3.7)

RAYONS_LIGNES = (800, 2000)                # accessibilité piétonne / centralité
RAYON_BUS = 500
RAYON_EQUIPEMENTS = 1000
EFFECTIF_MIN_COMMUNE = 15                  # sinon repli KNN pour le P95
K_VOISINS = 30
DISTANCE_MAX_CARREAU = 400                 # repli Filosofi, en mètres

QUALITES_GEOLOC_BPE = ("11", "12")

# Catégories BPE retenues : équipements courants ET rares, pour tester la rareté
CATEGORIES_BPE = {
    "commerce_alim":  ["Commerces alimentaires"],
    "ecole_primaire": ["Enseignement du premier degré"],
    "college":        ["Enseignement du second degré - premier cycle"],
    "lycee":          ["Enseignement du second degré - second cycle"],
    "culture":        ["Equipements culturels et socioculturels"],
    "sante_etab":     ["Etablissements et services de santé"],
    "grande_surface": ["Grandes surfaces"],
    "sup":            ["Enseignement supérieur universitaire",
                       "Enseignement supérieur non-universitaire"],
}

MODES_FERRES = {"metro": "METRO", "rer": "RER", "train": "TRAIN",
                "tram": "TRAMWAY"}


# --------------------------------------------------------------------------
# OUTILS
# --------------------------------------------------------------------------

def _dans_perimetre(lat, lon):
    return lat.between(*BORNES_LAT) & lon.between(*BORNES_LON)


def _arbre(points):
    """BallTree haversine sur un DataFrame à colonnes lat / lon (degrés)."""
    return BallTree(np.radians(points[["lat", "lon"]].values), metric="haversine")


def _coords(df):
    return np.radians(df[["latitude", "longitude"]].values)


def distance_plus_proche(arbre, df):
    """Distance en mètres au point le plus proche."""
    d, _ = arbre.query(_coords(df), k=1)
    return (d[:, 0] * RAYON_TERRE).round(0)


def compter_dans_rayon(arbre, df, rayon_m):
    """Nombre de points dans un rayon (count_only : léger en mémoire)."""
    return arbre.query_radius(_coords(df), r=rayon_m / RAYON_TERRE,
                              count_only=True)


def _separer_geopoint(serie):
    """'48.85, 2.35' -> deux colonnes numériques."""
    p = serie.astype(str).str.split(",", expand=True)
    return pd.to_numeric(p[0], errors="coerce"), pd.to_numeric(p[1], errors="coerce")


# --------------------------------------------------------------------------
# CHARGEMENT DES SOURCES — une fonction par source
# --------------------------------------------------------------------------

def charger_gares(dossier):
    """Réseau ferré lourd, un objet par (station, ligne).

    Version « par ligne » indispensable : une station desservie par plusieurs
    lignes apparaît plusieurs fois, ce qui permet de compter les lignes.
    Groupement sur id_ref_ZdA (nom_ZdA contient des homonymes).
    """
    g = pd.read_csv(Path(dossier) / "emplacement-des-gares-idf.csv",
                    sep=";", encoding="utf-8-sig")
    g["lat"], g["lon"] = _separer_geopoint(g["Geo Point"])
    g["mode"] = g["mode"].replace({"TRAM": "TRAMWAY"})   # deux libellés pour un mode
    g = g[_dans_perimetre(g.lat, g.lon)]
    return g[["id_ref_ZdA", "nom_ZdA", "res_com", "mode", "lat", "lon"]]


def charger_arrets(dossier):
    """Référentiel complet des arrêts ; seuls les arrêts de bus sont utilisés."""
    a = pd.read_csv(Path(dossier) / "arrets.csv", sep=";",
                    encoding="utf-8-sig", low_memory=False)
    a["lat"], a["lon"] = _separer_geopoint(a["ArRGeopoint"])
    a = a[_dans_perimetre(a.lat, a.lon)]
    return a[["ArRId", "ArRName", "ArRType", "ArRTown", "lat", "lon"]]


def charger_equipements(dossier):
    """BPE filtrée IDF. Seuls les équipements à géolocalisation fiable."""
    b = pd.read_csv(Path(dossier) / "bpe_idf.csv", sep=";", dtype=str,
                    low_memory=False)
    b["lat"] = pd.to_numeric(b["Latitude"], errors="coerce")
    b["lon"] = pd.to_numeric(b["Longitude"], errors="coerce")
    b = b[b["Qualité géoloc"].isin(QUALITES_GEOLOC_BPE)]
    b = b.dropna(subset=["lat", "lon"])
    b = b[_dans_perimetre(b.lat, b.lon)]
    b = b.rename(columns={"Sous-domaine": "sous_domaine",
                          "Type d'équipement": "type_equipement",
                          "Code département et commune": "code_commune"})
    return b[["code_commune", "sous_domaine", "type_equipement", "lat", "lon"]]


def charger_carreaux(dossier):
    """Filosofi 2021, carreaux de 200 m. Position extraite de l'identifiant."""
    f = pd.read_csv(Path(dossier) / "filosofi_idf.csv", dtype={"lcog_geo": str})
    f["N"] = f.idcar_200m.str.extract(r"N(\d+)")[0].astype(int)
    f["E"] = f.idcar_200m.str.extract(r"E(\d+)")[0].astype(int)
    return f


# --------------------------------------------------------------------------
# CONSTRUCTION DES VARIABLES — une fonction par source
# --------------------------------------------------------------------------

def variables_reseau_ferre(t, gares):
    """Bloc B — transport lourd.

    - distance à la station physique la plus proche (tous modes)
    - distance par mode : la valeur diffère (hors Paris : métro -3,6 %,
      train -3,3 %, RER -2,4 % pour une distance doublée)
    - nombre de LIGNES distinctes dans 800 m (accessibilité) et 2 km
      (centralité dans le réseau)
    """
    stations = gares.drop_duplicates("id_ref_ZdA")
    t["dist_station"] = distance_plus_proche(_arbre(stations), t)

    for nom, mode in MODES_FERRES.items():
        sous = gares[gares["mode"] == mode].drop_duplicates("id_ref_ZdA")
        t[f"dist_{nom}"] = distance_plus_proche(_arbre(sous), t)

    arbre = _arbre(gares)
    lignes = gares.res_com.values
    for rayon in RAYONS_LIGNES:
        idx = arbre.query_radius(_coords(t), r=rayon / RAYON_TERRE)
        t[f"nb_lignes_{rayon}m"] = [len(set(lignes[i])) for i in idx]
    return t


def variables_proximite_relative(t):
    """Bloc B — proximité à la station, relative au marché local.

    1 = sur la station, 0 = au P95 communal des distances. « 400 m est banal
    à Paris, remarquable en Seine-et-Marne. » Complète la distance absolue
    (gain -7,2 % de RMSE combinées). P95 plutôt que max : une maison isolée
    ne doit pas fixer l'échelle de toute la commune.
    """
    g = t.groupby("code_commune").dist_station
    p95 = g.transform(lambda s: s.quantile(0.95))
    effectif = g.transform("size")

    petits = effectif < EFFECTIF_MIN_COMMUNE
    if petits.any():
        arbre = BallTree(_coords(t), metric="haversine")
        _, idx = arbre.query(_coords(t[petits]), k=min(K_VOISINS, len(t)))
        p95.loc[petits] = np.quantile(t.dist_station.values[idx], 0.95, axis=1)

    t["p95_station_ref"] = p95          # conservé : l'app en a besoin pour une adresse nouvelle
    t["prox_rel_station"] = (1 - t.dist_station / p95.replace(0, np.nan)).clip(0, 1)
    return t


def variables_bus(t, arrets):
    """Bloc B — bus.

    La distance ne discrimine pas (médiane 117 m, tout le monde en a un).
    La densité, oui — mais comme indicateur d'urbanité, pas de desserte.
    """
    bus = arrets[arrets.ArRType == "bus"]
    arbre = _arbre(bus)
    t["dist_bus"] = distance_plus_proche(arbre, t)
    t[f"nb_arrets_bus_{RAYON_BUS}m"] = compter_dans_rayon(arbre, t, RAYON_BUS)
    return t


def variables_equipements(t, equipements):
    """Bloc B — équipements.

    Le signal suit la rareté : les commerces alimentaires n'apportent rien,
    les lycées dix fois plus que les écoles. Pris ensemble : -7,7 % de RMSE.
    Coefficients individuels NON interprétables (voir journal).
    """
    for nom, sous_domaines in CATEGORIES_BPE.items():
        sous = equipements[equipements.sous_domaine.isin(sous_domaines)]
        if sous.empty:
            continue
        arbre = _arbre(sous)
        t[f"dist_{nom}"] = distance_plus_proche(arbre, t)
        t[f"nb_{nom}_{RAYON_EQUIPEMENTS}m"] = compter_dans_rayon(
            arbre, t, RAYON_EQUIPEMENTS)
    return t


def variables_socio_economiques(t, carreaux):
    """Bloc C — Filosofi.

    Rattachement par calcul : on projette le bien en EPSG:3035 et on arrondit
    à 200 m, ce qui donne directement le coin de son carreau. Pas de jointure
    géométrique. Repli sur le carreau le plus proche (moins de 400 m) pour les
    biens tombant dans un carreau non habité.
    """
    proj = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    x, y = proj.transform(t.longitude.values, t.latitude.values)
    t["_E"] = (np.floor(x / 200) * 200).astype(int)
    t["_N"] = (np.floor(y / 200) * 200).astype(int)

    cle = carreaux.set_index(["N", "E"])
    t = t.join(cle, on=["_N", "_E"], how="left")
    t["carreau_niveau"] = np.where(t.ind.notna(), "exact", None)

    # repli : carreau habité le plus proche
    manquants = t.ind.isna()
    if manquants.any():
        centres = np.column_stack([carreaux.E + 100, carreaux.N + 100])
        arbre = BallTree(centres)
        pts = np.column_stack([x[manquants.values] , y[manquants.values]])
        d, idx = arbre.query(pts, k=1)
        proche = d[:, 0] <= DISTANCE_MAX_CARREAU
        cols = [c for c in carreaux.columns if c not in ("N", "E")]
        lignes = t.index[manquants][proche]
        t.loc[lignes, cols] = carreaux.iloc[idx[proche, 0]][cols].values
        t.loc[lignes, "carreau_niveau"] = "voisin"

    # les colonnes brutes sont des effectifs : on construit des ratios
    men = t.men.clip(lower=0.1)
    ind = t.ind.clip(lower=1)
    t["niveau_vie"] = t.ind_snv / ind
    t["tx_pauvrete"] = t.men_pauv / men
    t["tx_proprio"] = t.men_prop / men
    t["tx_maison"] = t.men_mais / men
    t["tx_log_soc"] = t.log_soc / men
    t["tx_bati_av45"] = t.log_av45 / men
    t["tx_bati_ap90"] = t.log_ap90 / men
    t["surf_moy_logement"] = t.men_surf / men
    t["tx_enfants"] = (t.ind_0_3 + t.ind_6_10) / ind
    t["tx_65_plus"] = (t.ind_65_79 + t.ind_80p) / ind
    t["densite_hab"] = t.ind
    t["carreau_impute"] = t.i_est_200

    ratios = ["tx_pauvrete", "tx_proprio", "tx_maison", "tx_log_soc",
              "tx_bati_av45", "tx_bati_ap90", "tx_enfants", "tx_65_plus"]
    t[ratios] = t[ratios].clip(0, 1)
    return t.drop(columns=["_E", "_N"])


def construire_communes(t):
    """Table de synthèse par commune, lue par l'application.

    Clé : code_commune sur 5 caractères (jamais le nom — trois homonymes entre
    départements en IDF). Le niveau de vie est la médiane, sur les ventes de
    la commune, du niveau de vie de leur carreau Filosofi.
    """
    t = t.assign(code_commune=t.code_commune.astype(str).str.zfill(5))
    g = t.groupby("code_commune")
    com = pd.DataFrame({
        "nom_commune": g.nom_commune.first(),
        "code_departement": g.code_departement.first(),
        "nb_ventes": g.size(),
        "prix_median_m2": g.prix_m2.median(),
        "revenu_median": g.niveau_vie.median(),
        "p95_dist_station": g.p95_station_ref.median(),
        "lat": g.latitude.mean(),
        "lon": g.longitude.mean(),
    })
    for type_bien, suffixe in [("Appartement", "appart"), ("Maison", "maison")]:
        sous = t[t.type_local == type_bien].groupby("code_commune")
        com[f"nb_ventes_{suffixe}"] = sous.size()
        com[f"prix_median_m2_{suffixe}"] = sous.prix_m2.median()
    com[["nb_ventes_appart", "nb_ventes_maison"]] = (
        com[["nb_ventes_appart", "nb_ventes_maison"]].fillna(0).astype(int))
    return com.reset_index()


# --------------------------------------------------------------------------
# ÉCRITURE
# --------------------------------------------------------------------------

COLONNES_BRUTES_FILOSOFI = [
    "idcar_200m", "lcog_geo", "i_est_200", "ind", "men", "men_pauv", "men_prop",
    "men_mais", "men_coll", "men_surf", "ind_snv", "log_soc", "log_av45",
    "log_ap90", "ind_0_3", "ind_6_10", "ind_25_39", "ind_65_79", "ind_80p"]


def ecrire(base, t, sources, communes):
    with sqlite3.connect(base) as conn:
        for nom, df in sources.items():
            df.to_sql(f"src_{nom}", conn, if_exists="replace", index=False)
        communes.to_sql("communes", conn, if_exists="replace", index=False)
        sortie = t.drop(columns=[c for c in COLONNES_BRUTES_FILOSOFI
                                 if c in t.columns and c != "idcar_200m"])
        sortie.to_sql("transactions_enrichies", conn, if_exists="replace",
                      index=False)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_enr_commune "
                     "ON transactions_enrichies(code_commune)")
    return sortie


# --------------------------------------------------------------------------
# ORCHESTRATION
# --------------------------------------------------------------------------

def enrichir(dossier=DOSSIER_SOURCES, base=BASE_SQLITE):
    with sqlite3.connect(base) as conn:
        t = pd.read_sql("SELECT * FROM transactions", conn)
    print(f"Transactions lues : {len(t):,}")

    print("Chargement des sources :")
    sources = {
        "gares": charger_gares(dossier),
        "arrets": charger_arrets(dossier),
        "equipements": charger_equipements(dossier),
        "carreaux": charger_carreaux(dossier),
    }
    for nom, df in sources.items():
        print(f"  {nom:<12} {len(df):>8,}")

    etapes = [
        ("Réseau ferré", lambda t: variables_reseau_ferre(t, sources["gares"])),
        ("Proximité relative", variables_proximite_relative),
        ("Bus", lambda t: variables_bus(t, sources["arrets"])),
        ("Équipements", lambda t: variables_equipements(t, sources["equipements"])),
        ("Socio-économique", lambda t: variables_socio_economiques(t, sources["carreaux"])),
    ]
    for libelle, fonction in etapes:
        t = fonction(t)
        print(f"  ✓ {libelle}")

    communes = construire_communes(t)
    print("  ✓ Synthèse par commune")
    sortie = ecrire(base, t, sources, communes)

    print(f"\nÉcrit dans {base} :")
    print(f"  transactions_enrichies : {len(sortie):,} lignes x {len(sortie.columns)} colonnes")
    print(f"  communes : {len(communes):,}")
    print(f"  tables sources : {', '.join('src_' + n for n in sources)}")
    print(f"  rattachement Filosofi : "
          f"{sortie.carreau_niveau.value_counts(dropna=False).to_dict()}")
    return sortie


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Enrichissement géographique DVF")
    p.add_argument("--sources", default=str(DOSSIER_SOURCES))
    p.add_argument("--base", default=str(BASE_SQLITE))
    a = p.parse_args()
    enrichir(Path(a.sources), Path(a.base))
