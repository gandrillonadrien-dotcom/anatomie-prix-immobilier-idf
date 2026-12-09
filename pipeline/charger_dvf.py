"""
charger_dvf.py — Pipeline de chargement et nettoyage des données DVF.

Lit les fichiers bruts (.csv ou .csv.gz), applique les règles de nettoyage
validées, et écrit les tables `transactions` et `entonnoir` dans dvf.db.

Chaque règle est isolée dans une fonction nommée : pour modifier une règle,
il suffit de modifier sa fonction. Les fichiers bruts ne sont jamais modifiés.

Usage (depuis n'importe quel dossier) :
    python pipeline/charger_dvf.py
    python pipeline/charger_dvf.py --annee 2024 --departements 75 92 93
"""

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

# --------------------------------------------------------------------------
# PARAMÈTRES — modifier ici pour changer de périmètre
# --------------------------------------------------------------------------

ANNEE = 2025
DEPARTEMENTS = ["75", "77", "78", "91", "92", "93", "94", "95"]

# Chemins ancrés sur la racine du projet : le script fonctionne quel que soit
# le dossier depuis lequel on le lance.
RACINE = Path(__file__).resolve().parents[1]
DOSSIER_BRUT = RACINE / "data" / "brut"
BASE_SQLITE = RACINE / "data" / "dvf.db"

# Tables supprimées à chaque rechargement :
#   - héritées de la démo init_db.py (sources, poi)
#   - dérivées de transactions, reconstruites par enrichir.py — les garder
#     après un rechargement les rendrait désynchronisées
TABLES_A_PURGER = ["sources", "poi", "communes", "transactions_enrichies",
                   "modeles_r2", "parts_blocs", "modeles_meta",
                   "importance_variables", "predictions_test",
                   "segments", "segments_communes",
                   "segments_meta"]

SURFACE_MIN = 9          # m², minimum légal de décence
SEUIL_Z_BAS = -3.0       # queue basse : strict (décote = hors marché)
SEUIL_Z_HAUT = 4.5       # queue haute : permissif (le luxe existe)
PLAFOND_PRIX_M2 = 40_000  # garde-fou absolu, sommet observé du marché IDF
EFFECTIF_MIN_COMMUNE = 15  # en dessous, repli KNN
K_VOISINS = 30           # nombre de voisins pour le repli KNN

# Bornes géographiques du périmètre — toute coordonnée hors de cette fenêtre est
# traitée comme manquante et reconstituée. Élargir si on change de région.
BORNES_LAT = (48.0, 49.5)
BORNES_LON = (1.3, 3.7)

TYPES_LOGEMENT = ["Maison", "Appartement"]
TYPE_DEPENDANCE = "Dépendance"
TYPE_COMMERCIAL = "Local industriel. commercial ou assimilé"


# --------------------------------------------------------------------------
# ENTONNOIR — journal des volumes à chaque étape
# --------------------------------------------------------------------------

class Entonnoir:
    """Enregistre le nombre de lignes après chaque étape, pour traçabilité."""

    def __init__(self):
        self.etapes = []
        self.lignes = []        # numéros des lignes brutes encore présentes

    def enregistrer(self, libelle, df):
        self.etapes.append({"ordre": len(self.etapes) + 1,
                            "etape": libelle,
                            "lignes": len(df)})
        self.lignes.append(set(df["_ligne"]) if "_ligne" in df else None)
        return df

    def points(self, brut, final):
        """Chaque ligne brute géolocalisée et l'étape où elle sort de l'entonnoir.

        etape_sortie = ordre de la première étape où la ligne n'est plus là
        (2 = ventes ordinaires … 8 = une vente par bien), 9 = ligne gardée.
        Coordonnées : celles de la base finale pour les lignes gardées
        (éventuellement reconstituées), celles du fichier brut sinon.
        """
        sortie = np.full(len(brut), len(self.etapes) + 1, dtype=np.int8)
        for k in range(len(self.etapes) - 1, 0, -1):
            if self.lignes[k] is None or self.lignes[k - 1] is None:
                continue
            perdues = np.fromiter(self.lignes[k - 1] - self.lignes[k], dtype=np.int64)
            sortie[perdues] = k + 1
        p = pd.DataFrame({"latitude": brut.latitude.values,
                          "longitude": brut.longitude.values,
                          "etape_sortie": sortie})
        f = final.set_index("_ligne")[["latitude", "longitude"]]
        p.loc[f.index, ["latitude", "longitude"]] = f.values
        ok = (p.latitude.between(*BORNES_LAT) & p.longitude.between(*BORNES_LON))
        return p[ok].astype({"latitude": "float32", "longitude": "float32"})

    def to_frame(self):
        e = pd.DataFrame(self.etapes)
        if len(e):
            e["pct_initial"] = (e.lignes / e.lignes.iloc[0] * 100).round(2)
        return e

    def afficher(self):
        e = self.to_frame()
        print("\n" + "=" * 62)
        print("ENTONNOIR")
        print("=" * 62)
        for _, r in e.iterrows():
            print(f"  {r.etape:<38} {r.lignes:>9,} {r.pct_initial:>6.1f}%")


# --------------------------------------------------------------------------
# LECTURE
# --------------------------------------------------------------------------

def lire_fichiers_bruts(dossier, annee, departements):
    """Lit les fichiers DVF bruts. Accepte .csv et .csv.gz, sans les modifier."""
    parts = []
    for dep in departements:
        chemin = None
        for motif in [f"dvf_{annee}_{dep}.csv.gz", f"dvf_{annee}_{dep}.csv",
                      f"{dep}.csv.gz", f"{dep}.csv"]:
            candidat = Path(dossier) / motif
            if candidat.exists():
                chemin = candidat
                break
        if chemin is None:
            raise FileNotFoundError(
                f"Aucun fichier trouvé pour le département {dep} dans {dossier}")
        x = pd.read_csv(chemin, low_memory=False)
        x["dep"] = dep
        parts.append(x)
        print(f"  {dep} : {len(x):>7,} lignes  ({chemin.name})")
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------
# RÈGLES DE NETTOYAGE — une fonction par règle
# --------------------------------------------------------------------------

def filtrer_ventes(df):
    """Ne garde que les ventes ordinaires.

    Exclut les VEFA (neuf, logique de prix différente : jusqu'à +46 % vs
    l'ancien en grande couronne), ainsi que les échanges, adjudications,
    expropriations et ventes de terrain à bâtir (pas de prix de marché libre).
    """
    return df[df.nature_mutation == "Vente"].copy()


def _categoriser_lignes(df):
    """Étiquette chaque ligne : logement, dépendance, commercial ou terrain."""
    correspondance = {t: "LOG" for t in TYPES_LOGEMENT}
    correspondance[TYPE_DEPENDANCE] = "DEP"
    correspondance[TYPE_COMMERCIAL] = "COM"
    return df.type_local.map(correspondance).fillna("TER")


def garder_mutations_mono_logement(df):
    """Ne garde que les mutations portant sur exactement un logement.

    Une ligne DVF est un local dans une vente, pas une vente. `valeur_fonciere`
    est le prix TOTAL recopié sur chaque ligne de la mutation. Le prix n'est
    donc attribuable à un logement que si la mutation en contient un seul.
    Exclut aussi les mutations mixtes logement + local commercial.
    """
    df = df.copy()
    df["_cat"] = _categoriser_lignes(df)
    compte = df.pivot_table(index="id_mutation", columns="_cat",
                            aggfunc="size", fill_value=0)
    for c in ["LOG", "DEP", "COM", "TER"]:
        if c not in compte:
            compte[c] = 0
    retenues = compte[(compte.LOG == 1) & (compte.COM == 0)].index
    return df[df.id_mutation.isin(retenues)].copy()


def extraire_ligne_logement(df):
    """Réduit chaque mutation à sa seule ligne de logement.

    Les dépendances sont comptées dans `nb_dependances` plutôt que supprimées :
    à Paris leur effet sur le prix/m² est nul (cave sans valeur), en grande
    couronne il est positif (parking utile). L'arbitrage revient au modèle,
    à localisation contrôlée.
    """
    df = df.copy()
    df["_cat"] = _categoriser_lignes(df)
    nb_dep = (df[df._cat == "DEP"].groupby("id_mutation").size()
              .rename("nb_dependances"))
    logements = df[df._cat == "LOG"].copy()
    logements = logements.merge(nb_dep, on="id_mutation", how="left")
    logements["nb_dependances"] = logements.nb_dependances.fillna(0).astype(int)
    return logements.drop(columns=["_cat"])


def filtrer_prix_et_surface(df):
    """Supprime les lignes sans prix ou sans surface exploitable.

    Le prix est la cible : il ne peut pas être imputé. La surface minimale de
    9 m² correspond au minimum légal de décence. Pas de borne haute : les
    grandes surfaces sont majoritairement légitimes (hôtels particuliers), les
    aberrations se détectent sur le prix/m², pas sur la surface.
    """
    return df[df.valeur_fonciere.notna()
              & df.surface_reelle_bati.ge(SURFACE_MIN)].copy()


def completer_coordonnees(df, source):
    """Reconstitue les coordonnées manquantes ou aberrantes, sans appel réseau.

    Deux cas traités :
      - coordonnées absentes
      - coordonnées présentes mais hors du périmètre plausible (19 cas observés
        en 2025 : Malakoff et Châtenay-Malabry projetées à 78° de latitude,
        Issy-les-Moulineaux à 83,5°, Vaucresson à 40,9°). Erreur de projection
        dans le fichier source, groupée par commune — pas du bruit aléatoire.

    Cascade :
      1. même rue  -> coordonnées de la vente au numéro le plus proche (~0 m)
      2. même section cadastrale (id_parcelle[:10]) -> centroïde (~94 m)
      3. sinon -> suppression

    Le centroïde de rue a été écarté (erreur médiane 31 m contre 0 m pour le
    numéro le plus proche) et l'interpolation aussi : seules 37 % des lignes
    ont un numéro encadrant de part et d'autre, et 44 % des rues ne sont pas
    rectilignes.
    """
    df = df.copy()

    def hors_perimetre(d):
        return ~(d.latitude.between(*BORNES_LAT) & d.longitude.between(*BORNES_LON))

    # les coordonnées aberrantes sont traitées comme manquantes
    df.loc[hors_perimetre(df), ["latitude", "longitude"]] = np.nan
    df["coord_niveau"] = np.where(df.latitude.notna(), "exact", None)
    manquants = df.latitude.isna()
    if not manquants.any():
        return df

    src = source[source.latitude.notna()].copy()
    src = src[~hors_perimetre(src)]

    # Niveau 1 : même rue, numéro le plus proche
    src["_rue"] = (src.code_commune.astype(str) + "|"
                   + src.adresse_code_voie.astype(str))
    df["_rue"] = (df.code_commune.astype(str) + "|"
                  + df.adresse_code_voie.astype(str))
    src_rue = src.dropna(subset=["adresse_numero"])
    par_rue = {r: g[["adresse_numero", "latitude", "longitude"]].values
               for r, g in src_rue.groupby("_rue")}

    for idx in df.index[manquants]:
        rue = df.at[idx, "_rue"]
        num = df.at[idx, "adresse_numero"]
        if rue in par_rue and pd.notna(num):
            donneurs = par_rue[rue]
            j = np.argmin(np.abs(donneurs[:, 0] - num))
            df.at[idx, "latitude"] = donneurs[j, 1]
            df.at[idx, "longitude"] = donneurs[j, 2]
            df.at[idx, "coord_niveau"] = "rue"

    # Niveau 2 : même section cadastrale
    manquants = df.latitude.isna()
    if manquants.any():
        src["_section"] = src.id_parcelle.str[:10]
        par_section = src.groupby("_section")[["latitude", "longitude"]].median()
        sections = df.loc[manquants, "id_parcelle"].str[:10]
        trouvees = sections.map(par_section.latitude)
        df.loc[manquants & trouvees.notna().reindex(df.index, fill_value=False),
               "coord_niveau"] = "section"
        df.loc[manquants, "latitude"] = sections.map(par_section.latitude)
        df.loc[manquants, "longitude"] = sections.map(par_section.longitude)

    # Niveau 3 : suppression
    df = df[df.latitude.notna() & df.longitude.notna()]
    return df.drop(columns=["_rue"])


def imputer_nombre_pieces(df):
    """Impute le nombre de pièces quand il vaut 0 (saisie incomplète).

    Ces biens ont des prix/m² normaux : ce sont des logements valides mal
    saisis. La table de correspondance surface -> pièces est calibrée sur les
    données elles-mêmes, séparément pour les maisons et les appartements
    (un 3 pièces fait 63 m² en appartement, 66 en maison).
    """
    df = df.copy()
    a_imputer = df.nombre_pieces_principales.fillna(0) == 0
    if not a_imputer.any():
        return df

    valides = df[~a_imputer & df.nombre_pieces_principales.between(1, 8)]
    for type_bien in TYPES_LOGEMENT:
        ref = (valides[valides.type_local == type_bien]
               .groupby("nombre_pieces_principales").surface_reelle_bati.median())
        if ref.empty:
            continue
        cible = a_imputer & (df.type_local == type_bien)
        if not cible.any():
            continue
        surfaces = df.loc[cible, "surface_reelle_bati"].values
        # on attribue le nombre de pièces dont la surface médiane est la plus proche
        ecarts = np.abs(surfaces[:, None] - ref.values[None, :])
        df.loc[cible, "nombre_pieces_principales"] = ref.index[np.argmin(ecarts, axis=1)]
    return df


def _reference_locale(df, colonne):
    """Calcule médiane et MAD locales du log du prix/m².

    Référence par défaut : commune x type de bien. Si l'effectif est
    insuffisant, repli sur les K plus proches voisins géographiques du même
    type (la MAD calculée sur 1-3 ventes ne vaut que 17 % de sa vraie valeur).
    """
    def mad(s):
        return np.median(np.abs(s - s.median())) * 1.4826

    # NB : groupement sur code_commune et NON nom_commune — trois noms sont des
    # homonymes entre départements (Blandy 77/91, Marolles-en-Brie 77/94,
    # Mondreville 77/78) et mélangeraient deux marchés distincts.
    groupes = df.groupby(["code_commune", "type_local"])[colonne]
    effectif = groupes.transform("size")
    mediane = groupes.transform("median")
    dispersion = groupes.transform(mad)

    petits = effectif < EFFECTIF_MIN_COMMUNE
    for type_bien in df.type_local.unique():
        cible = petits & (df.type_local == type_bien)
        if not cible.any():
            continue
        vivier = df[df.type_local == type_bien]
        if len(vivier) < K_VOISINS:
            continue
        arbre = BallTree(np.radians(vivier[["latitude", "longitude"]].values),
                         metric="haversine")
        _, idx = arbre.query(
            np.radians(df.loc[cible, ["latitude", "longitude"]].values),
            k=min(K_VOISINS, len(vivier)))
        valeurs = vivier[colonne].values[idx]
        med_knn = np.median(valeurs, axis=1)
        mad_knn = np.median(np.abs(valeurs - med_knn[:, None]), axis=1) * 1.4826
        mediane.loc[cible] = med_knn
        dispersion.loc[cible] = mad_knn

    return mediane, dispersion


def detecter_anomalies_prix(df):
    """Supprime les biens dont le prix/m² s'écarte trop du marché LOCAL.

    Un seuil absolu ne convient pas : il coupe des maisons rurales réelles en
    Seine-et-Marne et des prix symboliques à Paris pour le même taux apparent.
    Le score est calculé sur le LOG du prix/m² (les prix sont multiplicatifs :
    en brut, un bien à 0,01 €/m² ne donne que z = -2,99 contre -37 en log) et
    avec la MAD plutôt que l'écart-type, qui se laisse gonfler par l'anomalie
    elle-même (effet de masquage).

    Le seuil est ASYMÉTRIQUE car les deux queues n'ont pas la même nature :
      - en bas, une forte décote est presque toujours hors marché (nue-propriété,
        vente entre proches, erreur) -> seuil strict à -3
      - en haut, un prix élevé peut être du vrai luxe -> seuil permissif à +4.5,
        complété par un plafond absolu qui attrape les cas que la référence
        locale ne détecte pas (MAD large sur les petits marchés de maisons).
    """
    df = df.copy()
    df["prix_m2"] = df.valeur_fonciere / df.surface_reelle_bati
    df = df[df.prix_m2 > 0]
    df["_log_prix_m2"] = np.log(df.prix_m2)

    mediane, dispersion = _reference_locale(df, "_log_prix_m2")
    df["z_prix"] = (df._log_prix_m2 - mediane) / dispersion.replace(0, np.nan)

    trop_bas = df.z_prix < SEUIL_Z_BAS
    trop_haut = (df.z_prix > SEUIL_Z_HAUT) | (df.prix_m2 > PLAFOND_PRIX_M2)
    return df[~(trop_bas.fillna(False) | trop_haut)].drop(columns=["_log_prix_m2"])


def dedupliquer_biens(df):
    """Ne garde qu'une vente par bien : la plus récente.

    Un même bien vendu deux fois dans l'année viole l'hypothèse d'indépendance
    des observations et peut fuiter entre entraînement et test.
    Clé de bien : parcelle + lot de copropriété. `id_parcelle` seul ne suffit
    pas (un immeuble est une parcelle : jusqu'à 83 appartements observés).
    """
    df = df.copy()
    df["date_mutation"] = pd.to_datetime(df.date_mutation)
    df["cle_bien"] = np.where(
        df.lot1_numero.notna(),
        df.id_parcelle.astype(str) + "|L" + df.lot1_numero.astype(str),
        df.id_parcelle.astype(str) + "|M")
    return (df.sort_values("date_mutation")
              .drop_duplicates("cle_bien", keep="last"))


# --------------------------------------------------------------------------
# ÉCRITURE
# --------------------------------------------------------------------------

COLONNES_SORTIE = [
    "id_mutation", "date_mutation", "valeur_fonciere", "prix_m2", "z_prix",
    "type_local", "surface_reelle_bati", "nombre_pieces_principales",
    "surface_terrain", "nature_culture", "nb_dependances", "lot1_surface_carrez",
    "adresse_numero", "adresse_nom_voie", "code_postal",
    "code_commune", "nom_commune", "code_departement",
    "id_parcelle", "cle_bien", "latitude", "longitude", "coord_niveau",
]


def ecrire_base(df, entonnoir, chemin_base):
    """Recrée les tables `transactions` et `entonnoir` au bon schéma."""
    sortie = df.reindex(columns=COLONNES_SORTIE).copy()
    sortie["date_mutation"] = sortie.date_mutation.dt.strftime("%Y-%m-%d")

    Path(chemin_base).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(chemin_base) as conn:
        for table in TABLES_A_PURGER:
            conn.execute(f"DROP TABLE IF EXISTS {table}")
        sortie.to_sql("transactions", conn, if_exists="replace", index=False)
        entonnoir.to_frame().to_sql("entonnoir", conn, if_exists="replace",
                                    index=False)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_commune "
                     "ON transactions(code_commune)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_type "
                     "ON transactions(type_local)")
    return sortie


# --------------------------------------------------------------------------
# ORCHESTRATION
# --------------------------------------------------------------------------

def ecrire_points(points, chemin_base):
    """Table `entonnoir_points` : la carte animée de l'entonnoir (onglet 1)."""
    with sqlite3.connect(chemin_base) as conn:
        points.to_sql("entonnoir_points", conn, if_exists="replace", index=False)


def charger(annee=ANNEE, departements=None, dossier=DOSSIER_BRUT,
            base=BASE_SQLITE, points_seuls=False):
    departements = departements or DEPARTEMENTS
    entonnoir = Entonnoir()

    print(f"Lecture des fichiers bruts ({annee}) :")
    brut = lire_fichiers_bruts(dossier, annee, departements)
    brut["_ligne"] = np.arange(len(brut))       # suivi de chaque ligne brute
    entonnoir.enregistrer("Lignes brutes", brut)

    df = entonnoir.enregistrer("Ventes ordinaires (hors VEFA)",
                               filtrer_ventes(brut))
    df = entonnoir.enregistrer("Mutations à un seul logement",
                               garder_mutations_mono_logement(df))
    df = entonnoir.enregistrer("Ligne du logement seule",
                               extraire_ligne_logement(df))
    df = entonnoir.enregistrer("Prix et surface valides",
                               filtrer_prix_et_surface(df))
    df = entonnoir.enregistrer("Coordonnées complétées",
                               completer_coordonnees(df, brut))
    df = imputer_nombre_pieces(df)
    df = entonnoir.enregistrer("Prix cohérent avec le marché local",
                               detecter_anomalies_prix(df))
    df = entonnoir.enregistrer("Une vente par bien",
                               dedupliquer_biens(df))

    entonnoir.afficher()
    points = entonnoir.points(brut, df)
    if points_seuls:
        # Ne touche ni à `transactions` ni aux tables calculées ensuite
        ecrire_points(points, base)
        print(f"\nÉcrit dans {base} : entonnoir_points ({len(points):,} lignes "
              f"géolocalisées sur {len(brut):,})")
        return df
    sortie = ecrire_base(df, entonnoir, base)
    ecrire_points(points, base)

    print(f"\nÉcrit dans {base} : {len(sortie):,} transactions")
    print("  -> lancer ensuite : enrichir.py, entrainer.py, segmenter.py")
    print(f"  communes : {sortie.nom_commune.nunique():,}")
    print(f"  prix/m² médian : {sortie.prix_m2.median():,.0f} €")
    print(f"  coordonnées reconstituées : "
          f"{(sortie.coord_niveau != 'exact').sum():,}")
    return sortie


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Chargement et nettoyage DVF")
    p.add_argument("--annee", type=int, default=ANNEE)
    p.add_argument("--departements", nargs="+", default=DEPARTEMENTS)
    p.add_argument("--dossier", default=str(DOSSIER_BRUT))
    p.add_argument("--base", default=str(BASE_SQLITE))
    p.add_argument("--points-seuls", action="store_true",
                   help="refait l'entonnoir et n'écrit que la table entonnoir_points "
                        "(carte animée), sans toucher aux transactions")
    args = p.parse_args()
    charger(args.annee, args.departements, Path(args.dossier), Path(args.base),
            args.points_seuls)
