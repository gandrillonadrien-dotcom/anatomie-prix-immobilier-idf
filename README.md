# L'anatomie du prix immobilier — Île-de-France

Capstone du certificat IA-03, CentraleSupélec.

**Question de recherche** : dans quelle mesure les caractéristiques physiques
d'un logement, sa localisation et son environnement socio-économique
expliquent-ils son prix ?

Méthode : trois blocs de variables — A (le bien), B (la localisation), C (le
socio-économique) — et un gradient boosting pour chacune des 7 combinaisons de
blocs. La contribution d'un bloc est sa part de Shapley du R² du prix au m² : la
moyenne de ce qu'il ajoute sur tous les ordres d'ajout, donc indépendante de
l'ordre.

L'application est `app_v3.py` (Streamlit). Le dossier `data\` n'est pas dans
ce dépôt : voir « Données » plus bas.

## Organisation

```
Application\
├── app_v3.py               l'application Streamlit (design « Soutenance »)
├── Launch.bat              lance l'app (double-clic)
├── init_db.py              ANCIEN : base de démonstration, n'est plus utilisé
├── requirements.txt        les bibliothèques nécessaires
├── README.md
├── static\                 carte animée (page + deck.gl), widget Shapley, polices
├── .streamlit\
│   └── config.toml         thème de l'app
├── pipeline\               partie DVF
│   ├── telecharger_dvf.py  télécharge DVF depuis data.gouv.fr
│   ├── charger_dvf.py      nettoie DVF          -> transactions, entonnoir, entonnoir_points
│   ├── enrichir.py         ajoute les sources   -> transactions_enrichies, communes
│   ├── variables.py        préparation des variables (partagé avec l'app)
│   ├── entrainer.py        entraîne les modèles -> data\modeles\, R², parts, importance
│   ├── comparer_modeles.py Ridge / Random Forest / gradient boosting, R² du prix au m²
│   └── segmenter.py        K-means des communes -> types de territoire
├── annonces\               partie annonces SeLoger (extension réseaux de neurones)
│   ├── charger_annonces.py  nettoie les annonces -> data\annonces\annonces.db
│   ├── localiser_annonces.py position de chaque annonce (GPS > rue > quartier)
│   ├── enrichir_annonces.py  blocs B et C, mêmes fonctions que DVF
│   ├── vecteurs_texte.py     bloc D : description -> vecteur (CamemBERT)
│   ├── telecharger_photos.py photos réduites -> C:\data\photos_annonces (hors Drive)
│   ├── vecteurs_photos.py    bloc E : photos -> vecteur (ResNet-50)
│   ├── entrainer_annonces.py gradient boosting vs réseau de neurones, Shapley 6 blocs
│   ├── caracteristiques_texte.py   informations nommées du texte (état, vendu loué...)
│   ├── caracteristiques_photos.py  luminosité et contenu des photos (CLIP)
│   ├── expliquer_ecarts.py   écart au prix attendu expliqué par ces informations (%)
│   ├── pricer_annonces.py    estimation d'une fiche + décomposition (partagé avec l'app)
│   ├── photos_bien.py        photos déposées dans Bob -> CLIP -> ajustement (partagé avec l'app)
│   └── sauver_pricer_annonces.py  modèles finaux du pricer -> data\annonces\pricer_annonces.joblib
├── data\                   NON INCLUS dans le dépôt (voir « Données »)
│   ├── brut\
│   │   ├── dvf_2025_*.csv              les 8 fichiers DVF utilisés
│   │   ├── Fichiers compressés 2025\  les mêmes, compressés (.csv.gz)
│   │   └── Other years\               DVF 2021-2024 (non utilisés)
│   ├── sources\            gares, arrêts, BPE, Filosofi
│   ├── modeles\            les 14 modèles de gradient boosting (~50 Mo)
│   ├── dvf.db              la base DVF, entièrement reproductible
│   └── annonces\
│       ├── brut\           exports de la collecte (Batch 1.csv ... Batch 5.csv)
│       ├── modeles\        modèles de la partie annonces
│       ├── vecteurs_texte.npz / vecteurs_photos.npz   vecteurs CamemBERT et ResNet-50
│       ├── pricer_annonces.joblib   pricer de l'onglet Assistant (2 modèles + ACP)
│       └── annonces.db     base des annonces, SÉPARÉE de dvf.db
└── docs\
    └── DECISIONS_DVF.md    le journal de toutes les décisions
```

Les photos des annonces ne sont PAS stockées dans ce dossier (Google Drive) :
48 000 images satureraient la synchronisation. Elles iront dans un dossier
local hors Drive ; seules leurs représentations numériques iront en base.

## Sources

| Source | Fichier dans `data\sources\` | Rôle |
|---|---|---|
| DVF 2025 (Etalab) | `data\brut\dvf_2025_*.csv` | les ventes |
| IDFM — gares par ligne | `emplacement-des-gares-idf.csv` | bloc B |
| IDFM — référentiel des arrêts | `arrets.csv` | bloc B |
| BPE (INSEE), filtrée IDF | `bpe_idf.csv` | bloc B |
| Filosofi 2021, carreaux 200 m, filtrée IDF | `filosofi_idf.csv` | bloc C |

## Données

Le dossier `data\` n'est pas versionné (`.gitignore`) :

- **DVF** : `pipeline\telecharger_dvf.py` retélécharge les fichiers depuis
  data.gouv.fr ; la base `dvf.db` et les modèles se reconstruisent ensuite avec
  les scripts de « Reconstruire la base ».
- **Sources d'enrichissement** (IDFM, BPE, Filosofi) : données publiques, à
  télécharger chez leurs producteurs et à placer dans `data\sources\` sous les
  noms du tableau ci-dessus.
- **Annonces SeLoger** : collecte académique, non redistribuée. Sans ces
  fichiers, la partie annonces (onglet 3 et pricer de Bob) ne se reconstruit pas.

## Installer l'environnement (une fois par machine)

L'environnement vit **hors de Google Drive**, un par machine :

```
uv venv C:\envs\dvf
uv pip install -r requirements.txt --python C:\envs\dvf\Scripts\python.exe
```

## Reconstruire la base

Les scripts fonctionnent depuis n'importe quel dossier :

```
C:\envs\dvf\Scripts\python.exe pipeline\charger_dvf.py
C:\envs\dvf\Scripts\python.exe pipeline\enrichir.py
C:\envs\dvf\Scripts\python.exe pipeline\entrainer.py
C:\envs\dvf\Scripts\python.exe pipeline\segmenter.py
C:\envs\dvf\Scripts\python.exe pipeline\comparer_modeles.py
```

`comparer_modeles.py` (3 à 5 minutes) est facultatif : il recalcule la
comparaison des trois algorithmes affichée en 1.2. Sans lui, `app_v3.py` affiche
les valeurs calculées lors de la revue (0,817 / 0,883 / 0,886).

Après une mise à jour de l'app seulement (modèles inchangés), les ventes de
test (nuage de l'onglet Analyse, « Le modèle à l'épreuve » de l'onglet Pricing)
se recalculent sans réentraîner, en 1 min environ :

```
C:\envs\dvf\Scripts\python.exe pipeline\entrainer.py --predictions-seules
```

Partie annonces (indépendante : on peut la relancer sans toucher à DVF) :

```
C:\envs\dvf\Scripts\python.exe annonces\charger_annonces.py
C:\envs\dvf\Scripts\python.exe annonces\localiser_annonces.py
C:\envs\dvf\Scripts\python.exe annonces\enrichir_annonces.py
C:\envs\dvf\Scripts\python.exe annonces\vecteurs_texte.py
C:\envs\dvf\Scripts\python.exe annonces\telecharger_photos.py
C:\envs\dvf\Scripts\python.exe annonces\vecteurs_photos.py
C:\envs\dvf\Scripts\python.exe annonces\entrainer_annonces.py
C:\envs\dvf\Scripts\python.exe annonces\caracteristiques_texte.py
C:\envs\dvf\Scripts\python.exe annonces\caracteristiques_photos.py
C:\envs\dvf\Scripts\python.exe annonces\expliquer_ecarts.py
C:\envs\dvf\Scripts\python.exe annonces\sauver_pricer_annonces.py
```

`sauver_pricer_annonces.py` (environ 30 s) entraîne les modèles finaux du
pricer de l'onglet « Assistant de pricing » : sans description (A + A' + B + C)
et avec description (+ D, CamemBERT). Les fourchettes et R² affichés viennent de
la validation croisée de `entrainer_annonces.py`, pas des modèles finaux.

## Déroulé de la présentation (app_v3.py)

La soutenance se fait dans l'app, sans diapositives. Le design « Soutenance »
(par défaut ; « Soutenance clair » pour un vidéoprojecteur peu lumineux) affiche
**une scène à la fois** :

- **← →** (ou **Page précédente / Page suivante**, les touches d'une télécommande
  de présentation) passent d'une scène à l'autre. Sur la carte, elles avancent
  d'abord étape par étape, puis passent à la scène suivante.
- Le **rail** en haut montre les 4 étapes et un trait par scène : clic sur un
  trait pour sauter à une scène, clic sur le titre pour revenir à l'ouverture.
- Le **chrono** démarre au premier changement de scène (clic pour le remettre à
  zéro). « Plein écran » : tout l'écran, Échap pour sortir.
- Le choix du design est en pied de page. « Sombre » et « Clair » gardent les
  quatre onglets à faire défiler, avec l'interrupteur « Présentation ».

Les 20 scènes :

0. Ouverture.
1. **Le marché · DVF** : l'énigme (Vincennes / Montreuil), 1.1 la carte (les 7
   règles de nettoyage, puis le relief des prix), 1.2 modéliser, 1.3 vérifier,
   1.4 répondre à la question (le piège de l'ordre et Shapley), 1.5 détailler,
   1.6 segmenter.
2. **Estimer un bien · DVF** : 2.1 estimer (prix, fourchette, d'où vient le
   prix), 2.2 mettre à l'épreuve.
3. **Ce que DVF ne voit pas · annonces** : le cadre, 3.1 collecter, 3.2 mesurer,
   3.3 expliquer, 3.4 comparer, 3.5 explorer, 3.6 détecter.
4. **Bob · et après ?** : 4.1 démo en direct, 4.2 enseignements, 4.3 limites et
   suites.

Les textes des bandeaux sont dans `RECIT`, la liste des scènes dans `SCENES`
(app_v3.py).

**Carte du récit** (fenêtre 1.1, `static\carte_recit.html`) : chaque point est une
ligne brute DVF ; à chaque règle, les lignes écartées passent en rouge puis
disparaissent ; à la fin, les ventes retenues se dressent en colonnes (prix
médian au m² par carré de 2 km). Elle fonctionne sans Internet (deck.gl et
polices embarqués, pas de fond de carte). Elle lit la table `entonnoir_points`,
créée par `charger_dvf.py`. Pour la créer sans toucher au reste de la base (appli
fermée, 1 min environ) :

    C:\envs\dvf\Scripts\python.exe pipeline\charger_dvf.py --points-seuls

**Explorateur d'annonces** (3.5) : les photos viennent des copies locales
(`C:\data\photos_annonces`) quand elles existent sur la machine, sinon des liens
SeLoger (Internet nécessaire, et les liens finissent par expirer).

Avant d'entrer dans la salle : faire une estimation avec Bob, avec une
description et une photo, pour charger CamemBERT et CLIP (environ 10 s chacun
la première fois). Internet ne sert plus qu'au géocodage d'une adresse saisie, au
fond de la petite carte de la fenêtre 2.1 et à Bob.

## Bob, l'assistant de pricing (onglet 4)

Un agent conversationnel (Claude, par l'API) pose les questions une par une,
remplit la fiche par un outil et commente le résultat. Il ne calcule aucun
prix : c'est toujours le gradient boosting qui estime. La fiche reste
modifiable à la main et fonctionne sans clé API.

Clé API : à créer sur la Console Anthropic (facturation à l'usage, séparée de
l'abonnement Claude). La mettre HORS de Google Drive, dans
`C:\Users\<toi>\.streamlit\secrets.toml` :

```
ANTHROPIC_API_KEY = "sk-ant-..."
ANTHROPIC_MODEL = "claude-haiku-5-5"     # facultatif ; claude-sonnet-5-5 pour la démo
```

Photos (facultatif) : déposées dans la fiche, elles passent par la même chaîne
que les photos d'annonces (CLIP, mêmes descriptions, même agrégation, mêmes
moyennes) et ajoutent une ligne « Photos (CLIP) » à la décomposition, avec les
effets significatifs mesurés par `expliquer_ecarts.py` (« rénové » +2,1 % par
écart-type, vue sur les toits +1,5 %…). Il faut que
`C:\data\photos_annonces\caracteristiques_par_photo.parquet` existe (créé par
`caracteristiques_photos.py`) ; sinon l'option est
masquée.

Coût indicatif avec Haiku : environ 0,003 $ par estimation complète. L'app
affiche les jetons et le coût de la session sous la discussion.

`localiser_annonces.py` a besoin d'Internet (géocodage IGN des rues citées dans
les descriptions). Les réponses sont gardées en cache : une relance ne refait
que les requêtes manquantes.

Attendu : 9 538 lignes collectées -> 4 633 annonces retenues, 44 colonnes,
environ 50 000 liens de photos.
 Les noms et téléphones des vendeurs sont
supprimés dès la lecture et ne sont jamais écrits en base.

Attendu : 119 050 transactions, 64 colonnes après enrichissement, 1 229
communes, puis 14 modèles (R² du prix au m² d'environ 0,89 pour les
appartements et 0,72 pour les maisons ; 0,92 et 0,79 sur le prix total, surface
incluse). `charger_dvf.py` purge les tables dérivées : il faut
toujours relancer les trois scripts suivants derrière.

**Les modèles dépendent de la version de scikit-learn** : après une mise à jour
de la bibliothèque, relancer `entrainer.py`. L'app le signale si les versions
diffèrent.

## Lancer l'application

Depuis le dossier `Application` (dans l'invite de commandes : `cd /d` pour
changer de lecteur) :

```
C:\envs\dvf\Scripts\python.exe -m streamlit run app_v3.py
```

`Launch.bat` (double-clic) fait la même chose depuis le dossier du projet.

Après avoir reconstruit la base pendant que l'app est ouverte, vider le cache :
touche **C** dans l'app, puis **R**.

## Règles pratiques

- Fermer l'app et tout outil de consultation de la base avant de relancer un
  script (`database is locked` sinon).
- Fermer l'app sur une machine avant de l'ouvrir sur l'autre (synchronisation
  Drive).
- Toujours identifier une commune par `code_commune`, jamais par son nom :
  trois homonymes existent entre départements franciliens.

## État d'avancement

| Phase | État |
|---|---|
| 0 — Cadrage | terminée |
| 1 — Pipeline DVF | terminée |
| 2 — Enrichissement géographique | terminée |
| 3 — Modélisation (régression linéaire, Random Forest, gradient boosting) | terminée |
| 4 — Explicabilité et K-means | terminée |
| 5 — Restitution | application prête, soutenance à venir |

Mesure commune à toute l'application : le **R² du prix au m²** (le prix total
n'ajoute que l'effet mécanique de la surface). Les estimations d'un bien
restent en euros.

Résultat principal (parts de Shapley du R² du prix au m², indépendantes de
l'ordre d'ajout des blocs) : pour les appartements, physique 7 %, localisation
41 %, socio-économique 41 %, non expliqué 11 % ; pour les maisons, 10 %, 33 %,
29 %, 28 %. À surface donnée, c'est l'environnement qui fait le prix au m² ;
localisation et socio-économique se recouvrent largement.
