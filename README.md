# 🍅 FruitInsight — Détection de maturité et de pourriture des fruits

[![tests](https://github.com/safa-nabti/fruit-ripeness-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/safa-nabti/fruit-ripeness-detection/actions/workflows/tests.yml)

**FruitInsight** is a desktop application (PyQt5 + OpenCV) that estimates the ripeness of tomatoes,
oranges and mangoes and detects rotten areas from a single photo, using classical computer vision only
(HSV/RGB colour analysis, GrabCut segmentation, Laplacian texture analysis; no machine learning).
A dedicated segmentation path (centre prior + texture + GrabCut) isolates green fruit among green leaves.
On the 9 labelled sample images it reaches 6/7 on ripeness and 9/9 on rot (95% CI 49–97% and 70–100%;
a small development set, so results are optimistic). Includes 60 pytest tests, a reproducible evaluation
script and GitHub Actions CI. Started as a Master 1 STIC coursework project (Université 8 Mai 1945, Guelma).

Application de bureau (PyQt5 + OpenCV) qui analyse l'image d'un fruit pour estimer
son **stade de maturité** et détecter les **zones de pourriture**, à partir de
l'analyse de couleur (HSV/RGB) des pixels du fruit. Les **histogrammes** de ces pixels sont calculés et
affichés pour l'analyse ; la décision de maturité s'appuie sur leurs **moyennes** (voir « Rôle des histogrammes »).

> Projet universitaire — Master 1 STIC, Université 8 Mai 1945 – Guelma
> (module : analyse et manipulation d'histogrammes).

## Aperçu

### Mode « Maturité »

![Tomate en cours de maturation](docs/maturite_tomate.png)

*Tomate en cours de maturation : histogrammes RGB, teinte (Hue) et saturation/valeur calculés sur le fruit
isolé, puis verdict « En maturation ».*

![Orange moisie en mode Maturité](docs/maturite_orange.png)

*Orange moisie : le mode « Maturité » ne mesure que la couleur et la classe « Mûre ». Pour repérer les
moisissures, utiliser le mode « Pourriture ».*

![Mangue tachée en mode Maturité](docs/maturite_mangue.png)

*Mangue très mûre et tachée : classée « Mûre » (même remarque : les taches relèvent du mode « Pourriture »).*

### Mode « Pourriture »

![Tomate saine](docs/pourriture_tomate.png)

*Tomate sans défaut : aucune zone détectée, verdict « Sain ».*

![Orange moisie](docs/pourriture_orange.png)

*Orange moisie : les zones détectées (masque en haut à droite, contours en rouge en bas à gauche) suivent
les moisissures. Verdict « Fortement atteint ».*

![Mangue abîmée](docs/pourriture_mangue.png)

*Mangue avec une large tache brune : zones détectées et verdict « Fortement atteint ».*

## Fonctionnalités

- Fruits pris en charge : **tomate, orange, mangue**
- Deux modes d'analyse :
  - **Maturité** : Immature (verte) / En maturation / Mûre
  - **Pourriture** : pourcentage de surface atteinte et verdict (sain / fortement atteint)
- Segmentation automatique du fruit (suppression du fond et des feuilles), y compris pour un fruit vert dans le feuillage
- Visualisation : histogrammes RGB, Teinte (Hue), Saturation / Valeur, masque et contours de pourriture

## Installation

Python 3.9 ou plus récent.

```bash
git clone https://github.com/safa-nabti/fruit-ripeness-detection.git
cd fruit-ripeness-detection

python -m venv venv
# Windows : venv\Scripts\activate
# Linux / macOS : source venv/bin/activate

pip install -r requirements.txt
```

> Activez bien l'environnement virtuel **avant** `pip install` (le terminal doit afficher `(venv)`),
> sinon les paquets sont installés en dehors du projet.

## Utilisation

```bash
python main.py
```

1. Choisir le **fruit** et le **mode d'analyse**.
2. Cliquer sur **Charger l'image** (des exemples sont dans `samples/`).
3. Cliquer sur **Lancer l'analyse**.

## Structure du projet

```
├── main.py              # point d'entrée (lance l'interface)
├── ui.py                # interface PyQt5 + graphiques matplotlib
├── processing.py        # traitement d'image (segmentation, maturité, pourriture), sans dépendance à l'interface
├── tests/               # tests automatiques (pytest)
├── evaluation/          # mesure de précision : labels.csv (étiquettes manuelles) + evaluate.py
├── samples/             # 9 images d'exemple (aussi utilisées pour l'évaluation)
├── docs/                # captures d'écran
├── .github/workflows/   # intégration continue (GitHub Actions) : lance les tests à chaque push
├── requirements.txt     # dépendances de l'application
├── requirements-dev.txt # + pytest
└── LICENSE
```

## Méthode (résumé)

1. **Segmentation** (`segment` / `remove_background`), trois étapes selon la photo :
   1. **Germe de couleur + GrabCut** (cas général : fruit mûr ou fond uni). Un germe est détecté par la couleur
      (HSV) : le plus grand blob *compact* de couleur chaude (fruit mûr ou en maturation), sinon de couleur verte.
      Les feuilles étant vertes et de forme irrégulière, ce filtre (taille + solidité) les écarte.
      **GrabCut** affine ensuite ce germe pour épouser le contour réel du fruit.
   2. **A priori central + texture + GrabCut** (fruit vert dans le feuillage). Fruit et feuilles ont presque la
      même couleur, donc la couleur seule ne suffit pas. Deux indices sont ajoutés :
      - la **texture** : le fruit est lisse, la feuille est parcourue de nervures. L'écart-type local de la
        luminosité est donné à GrabCut comme troisième canal (avec les canaux a et b de l'espace Lab) ;
      - un **a priori central** : on suppose que le fruit occupe le centre de la photo. GrabCut est lancé
        2 fois (deux tailles de zone centrale) et seuls les pixels retenus par les deux essais sont gardés.

      Le masque est ensuite nettoyé par une ouverture morphologique proportionnelle au rayon du fruit
      (un fruit est épais et arrondi ; tiges et lambeaux de feuilles sont fins et disparaissent).
   3. **Segmentation HSV simple** en dernier recours.
2. **Maturité** (`detect_maturity`) : moyennes H, S, V et R, G, B sur les pixels du
   fruit uniquement, puis règles de décision propres à chaque fruit.
3. **Pourriture** (`detect_rot`) : zones à faible saturation et faible luminosité,
   combinées à une détection de texture par filtre **Laplacien**, restreintes à l'intérieur du fruit
   (bordure exclue). Le fruit est jugé « fortement atteint » au-delà de **2 %** de surface détectée.

### Rôle des histogrammes

- Pour chaque fruit, les histogrammes des canaux **R, G, B**, de la **teinte (H)**, de la **saturation (S)**
  et de la **valeur (V)** sont calculés **uniquement sur les pixels du fruit** (masque de segmentation, voir
  `ui.py`) puis affichés : ils servent à **observer et expliquer** le résultat (par exemple, une teinte
  concentrée autour de 10-20 indique un fruit orange).
- La **décision de maturité** n'utilise pas la forme complète de l'histogramme : elle applique des règles à seuils
  sur la **moyenne** de chaque canal (H, S, V, R, G, B) calculée sur les pixels du fruit, c'est-à-dire le premier
  moment de l'histogramme.
- **Alternatives testées** : remplacer la moyenne par la **médiane** de l'histogramme (histogramme cumulé) ou par
  son **pic** (mode). Résultat : pas d'amélioration. Sur les 9 images de `samples/`, la maturité tombe de 6/7 à
  5/7 (la tomate `tomato_turning_01.jpg`, correctement classée avec la moyenne, devient « mûre »), et sur un
  contrôle plus large de 23 images (non fourni dans le dépôt) le total est le même (15/18) mais les erreurs ne sont pas
  les mêmes. La moyenne a donc été conservée.
- **Limite** : la teinte est une grandeur *circulaire* (le rouge se situe de part et d'autre de 0 et 180) ; la
  moyenne arithmétique de H ne tient pas compte de ce repliement. La règle de la tomate n'utilise donc que R et G,
  mais les règles de l'orange et de la mangue utilisent H.
- La **pourriture** se détecte pixel par pixel (faible saturation, faible luminosité, texture du filtre Laplacien) ;
  l'histogramme de saturation affiché en mode « Pourriture » est un indicateur visuel, pas un critère de décision.

## Évaluation de la précision

La précision est mesurée sur les **9 images de `samples/`**, étiquetées manuellement d'après leur aspect visuel
(`evaluation/labels.csv`). La mesure est reproductible sans interface graphique :

```bash
python evaluation/evaluate.py             # méthode actuelle
python evaluation/evaluate.py --baseline  # ancienne segmentation HSV seule, pour comparer
```

| Tâche | Segmentation HSV seule (première version) | Méthode actuelle |
|---|---|---|
| Maturité (7 images étiquetées) | 2 / 7 (29 %) | **6 / 7 (86 %)**, intervalle de confiance à 95 % : 49-97 % |
| Pourriture (9 images) | 9 / 9 (100 %) | **9 / 9 (100 %)**, intervalle de confiance à 95 % : 70-100 % |

Détail par image (méthode actuelle ; « Masque » = part de l'image retenue comme fruit) :

| Image | Fruit | Masque | Segmentation | Maturité (réel → prédit) | Pourriture (réel → prédit) |
|---|---|---|---|---|---|
| `mango_rotten_01.jpg` | mangue | 43 % | germe + GrabCut | — | abîmé → abîmé (10 %) ✅ |
| `mango_yellow_01.jpg` | mangue | 33 % | germe + GrabCut | mûre → mûre ✅ | sain → sain (0 %) ✅ |
| `orange_ripe_01.jpg` | orange | 18 % | germe + GrabCut | mûre → mûre ✅ | sain → sain (0 %) ✅ |
| `orange_ripe_02.jpg` | orange | 58 % | germe + GrabCut | mûre → mûre ✅ | sain → sain (0 %) ✅ |
| `orange_rotten_01.jpg` | orange | 40 % | germe + GrabCut | — | abîmé → abîmé (4 %) ✅ |
| `tomato_green_01.jpg` | tomate | 14 % | a priori central + texture | immature → immature ✅ | sain → sain (0 %) ✅ |
| `tomato_ripe_01.jpg` | tomate | 67 % | germe + GrabCut | mûre → mûre ✅ | sain → sain (0 %) ✅ |
| `tomato_turning_01.jpg` | tomate | 10 % | germe + GrabCut | en maturation → en maturation ✅ | sain → sain (0 %) ✅ |
| `tomato_turning_02.jpg` | tomate | 3 % | germe + GrabCut | en maturation → mûre ❌ | sain → sain (0 %) ✅ |

**Comment lire ces chiffres (honnêtement) :**

- **9 images seulement** : les intervalles de confiance sont très larges (49-97 % pour la maturité).
  Ces chiffres montrent que la méthode fonctionne et que la segmentation améliorée aide beaucoup pour la
  maturité ; ils ne permettent pas d'annoncer une précision générale.
- Il n'y a **pas de jeu de test séparé** : l'algorithme a été développé en regardant ces images, les
  résultats sont donc **optimistes** par rapport à des photos jamais vues.
- Les fruits abîmés (`*_rotten_*`) ne sont pas évalués en maturité (pas d'étiquette).
- La pourriture est évaluée sur 2 fruits abîmés et 7 sains : l'absence de fausse alerte sur les 7 fruits sains
  est un bon signe, mais l'échantillon de fruits abîmés est très petit.
- Seule erreur de maturité : `tomato_turning_02.jpg`, une petite tomate jaune-orangée qui n'occupe que 3 % de l'image.
- **Pour une mesure fiable**, ajoutez vos propres photos dans `samples/` et une ligne par image dans
  `evaluation/labels.csv`, puis relancez `evaluate.py` : l'intervalle de confiance se resserre avec le nombre d'images.

## Tests

Les tests automatiques (`tests/`) s'exécutent sans interface graphique :

- segmentation sur des images synthétiques (fruit sur fond blanc, fruit parmi des feuilles, fruit vert dans un
  feuillage texturé, fruit décentré, image sans fruit, petite image, résultat reproductible) et sur les photos de `samples/` ;
- règles de décision de maturité (tomate, orange, mangue) ;
- seuil et sévérité de la pourriture (limites 1,9 % / 2 %), taches dans le fruit et hors du fruit ;
- validité des étiquettes d'évaluation, et **garde-fou** : la précision mesurée sur `samples/` ne doit pas s'effondrer ;
- cas d'erreur (masque vide, type de fruit inconnu).

```bash
pip install -r requirements-dev.txt
pytest
```

Les tests tournent aussi automatiquement sur GitHub Actions (Python 3.10 et 3.12) à chaque `push` et `pull request`.

## Limites connues

- Méthode basée sur des **seuils de couleur fixés manuellement** (pas d'apprentissage automatique).
- **Fruit vert dans le feuillage** : la séparation est bien meilleure qu'avec la couleur seule, mais reste
  **approximative**. Le masque peut inclure un fragment de tige ou de feuille, ou laisser de côté une partie du fruit.
  Cette étape suppose que le fruit est **près du centre** de la photo ; un fruit en bord de cadre peut être mal
  isolé. Une séparation fiable vert sur vert demanderait un modèle d'apprentissage entraîné.
- Le mode « Maturité » ne tient pas compte de la pourriture (une orange moisie peut être classée « mûre »).
- La texture de la peau de certains fruits (ex. orange) peut provoquer de faux positifs en mode « Pourriture ».
- Très sensible à l'**éclairage**. Un seul fruit principal par image.
- Sur un fruit vert dans le feuillage, la segmentation prend quelques secondes (l'interface affiche un curseur d'attente).

## Pistes d'amélioration

- Séparer fruit et feuilles vert sur vert avec un modèle d'apprentissage (réseau de segmentation)
- Constituer un jeu d'images annoté plus large, avec un jeu de test séparé, pour mesurer la précision
- Combiner maturité et pourriture dans un seul verdict
- Ajouter des tests de l'interface graphique

## Crédits des images

Les images de `samples/` sont fournies à titre d'exemple pour la démonstration du projet.

## Auteures

Nabti Safa · Yacoub Bouchra · Latrech Mariem

## Licence

[MIT](LICENSE)
