# L'anatomie du prix immobilier · Île-de-France

> Dans quelle mesure **les caractéristiques d'un logement**, **sa localisation** et **son environnement socio-économique** expliquent-ils son prix ?

Projet capstone de l'Executive Certificate IA-03 (CentraleSupélec), par Adrien Gandrillon. La présentation se fait directement dans l'application, sans diapositives.

**Démo en ligne : [anatomie-prix-idf.streamlit.app](https://anatomie-prix-idf.streamlit.app/)** (ordinateur ou téléphone)

## Ce que fait l'application

| Étape | Contenu |
|---|---|
| **1 · Le marché** | 448 405 lignes DVF 2025 nettoyées en 119 050 ventes (carte animée de l'entonnoir), gradient boosting, R² sur ventes jamais vues, partage de Shapley entre trois blocs, importance des variables, typologie des territoires (k-means) |
| **2 · Estimer un bien** | Une adresse et une surface : un prix, une fourchette mesurée sur des ventes réelles et la décomposition en euros par bloc ; le modèle à l'épreuve sur de vraies ventes |
| **3 · Ce que DVF ne voit pas** | 4 633 annonces immobilières de Paris : ce que le texte (CamemBERT) et les photos (ResNet-50, CLIP) ajoutent au prix, l'effet d'une trentaine d'informations lisibles (« à rénover », vue, étage…), gradient boosting contre réseau de neurones, détecteur de bonnes affaires |
| **4 · Bob · et après ?** | L'assistant conversationnel de pricing (API Claude), enseignements, limites et suites |

## Le résultat en une phrase

À surface donnée, la **localisation et le socio-économique expliquent environ 82 %** de la dispersion du prix au m² en Île-de-France ; le logement lui-même, environ 7 %.

## Méthode

- **Trois blocs de variables** : A le bien (DVF), B la localisation (gares et arrêts Île-de-France Mobilités, équipements BPE de l'INSEE), C le socio-économique (INSEE Filosofi, carreaux de 200 m).
- **Gradient boosting** (`HistGradientBoostingRegressor`), un modèle par sous-ensemble de blocs et par type de bien, cible : log du prix au m².
- **Valeurs de Shapley par blocs** : la part de R² de chaque bloc, moyennée sur tous les ordres d'ajout.
- **Distances** par `BallTree` (haversine), **valeurs aberrantes** par z-score robuste (MAD).

## Version en ligne et version locale

La version en ligne montre toute l'analyse. Pour les annonces, elle ne contient que des résultats agrégés (`data/resultats_annonces.db`) : aucune URL, aucun texte ni photo d'annonce, aucune position ; identifiants renumérotés, prix arrondis. L'explorateur d'annonces et la conversation avec l'assistant **Bob** (qui demande une clé API) tournent dans la version locale ; en ligne, l'onglet 4 garde le pricer des annonces (la fiche du bien).

## Toujours disponible

Streamlit Community Cloud met en veille une appli sans visite depuis 12 h. Le workflow `.github/workflows/reveil.yml` l'ouvre toutes les 6 h dans un vrai navigateur (Playwright) : elle ne s'endort jamais. À régler une fois : variable de dépôt `APP_URL` (Settings > Secrets and variables > Actions > Variables).

L'application s'adapte au téléphone : les fenêtres passent sur une colonne.

## Lancer en local

```bash
pip install -r requirements.txt
streamlit run app_v3.py
```

La base DVF est fournie compressée (`data/dvf.db.gz`) et se décompresse au premier lancement. Elle est allégée : uniquement les tables lues par l'application, sans adresse ni identifiant de parcelle. Pour la reconstruire depuis les sources : `pipeline/telecharger_dvf.py`, `charger_dvf.py`, `enrichir.py`, `entrainer.py`, `segmenter.py`, `comparer_modeles.py`.

## Sources des données

- **DVF** (Demandes de valeurs foncières), DGFiP, via data.gouv.fr. Licence Ouverte 2.0.
- **INSEE** : Filosofi (carroyage 200 m) et Base permanente des équipements. Licence Ouverte 2.0.
- **Île-de-France Mobilités** : gares et arrêts. Licence ODbL / Licence Ouverte selon le jeu.
- **IGN** : contours des départements et communes ; géocodage par la Géoplateforme.

Les données DVF ne doivent pas servir à réidentifier des personnes : l'application ne montre que des ventes agrégées ou anonymisées (commune, surface, prix).

## Limites

DVF ne connaît ni l'étage, ni le DPE, ni l'état du logement ; environ ±20 % d'écart restent irréductibles avec DVF seul. Une seule année (2025). L'estimation est un outil de surveillance, pas une expertise.
