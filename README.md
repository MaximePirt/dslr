# dslr — Data Science × Logistic Regression

Sujet proposé par l'association 42AI. Découvrez la Data Science à travers ce projet dans la reconstitution du Choixpeau Magique de Poudlard ! Attention, ceci n'est pas un sujet sur les appareils photos.

Le but : à partir des notes des élèves de Poudlard dans différentes matières, prédire leur maison (Gryffindor, Hufflepuff, Ravenclaw, Slytherin) grâce à une **régression logistique multiclasse** codée à la main (sans `scikit-learn` pour l'entraînement ni la prédiction).

## Sommaire

- [Structure du projet](#structure-du-projet)
- [Installation](#installation)
- [1. Analyse des données — `describe`](#1-analyse-des-données--describe)
- [2. Visualisation des données](#2-visualisation-des-données)
- [3. Régression logistique](#3-régression-logistique)
- [Sources](#sources)

## Structure du projet

```
dslr/
├── data_analyzis/          # describe.py : statistiques descriptives
├── data_visualization/     # histogram.py, scatter_plot.py, pair_plot.py
├── logistic_regression/    # logreg_train.py, logreg_predict.py, evaluate_logreg.py
├── logistic_regression_v2/ # version alternative de l'entraînement / prédiction
├── datasets/               # dataset_train.csv, dataset_test.csv (non versionnés)
├── requirements.txt
└── requirements-dev.txt
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Les jeux de données (`dataset_train.csv`, `dataset_test.csv`) doivent être placés dans `datasets/`.

## 1. Analyse des données — `describe`

Réimplémentation de `pandas.DataFrame.describe()` sans fonctions statistiques toutes faites. Pour chaque colonne numérique : `Count`, `Mean`, `Std`, `Min`, `25%`, `50%`, `75%`, `Max`, ainsi que la variance (`Var`) et l'écart interquartile (`IQR`) en bonus.

```bash
python3 data_analyzis/describe.py datasets/dataset_train.csv
```

## 2. Visualisation des données

Les scripts se lancent depuis le dossier `data_visualization/`.

| Script | Question à laquelle il répond |
|---|---|
| `histogram.py` | Quel cours a une répartition des notes homogène entre les quatre maisons ? |
| `scatter_plot.py` | Quelles sont les deux features les plus similaires ? (corrélation de Pearson maximale) |
| `pair_plot.py` | Quelles features garder pour la régression logistique ? (matrice de nuages de points) |

```bash
cd data_visualization
python3 histogram.py ../datasets/dataset_train.csv
python3 scatter_plot.py
python3 pair_plot.py
```

## 3. Régression logistique

### Principe

- **One-vs-Rest** : un classifieur binaire est entraîné par maison (« cette maison » contre « toutes les autres »). À la prédiction, la maison retenue est celle dont le classifieur renvoie la probabilité la plus élevée.
- **Prétraitement** : les valeurs manquantes sont remplacées par la moyenne de la feature, puis les données sont standardisées (`(x - moyenne) / écart-type`). Moyennes et écarts-types sont sauvegardés avec les poids pour appliquer exactement la même transformation à la prédiction.
- **Fonction d'hypothèse** : sigmoïde `h(x) = 1 / (1 + e^(-θᵀx))`.
- **Coût** : log-loss (entropie croisée binaire), minimisé par descente de gradient.

Features utilisées : `Astronomy`, `Herbology`, `Divination`, `Muggle Studies`, `Ancient Runes`, `History of Magic`, `Transfiguration`, `Potions`, `Charms`, `Flying`.

### Entraînement

```bash
cd logistic_regression
python3 logreg_train.py ../datasets/dataset_train.csv [-al batch|mini-batch|sgd] [-v]
```

| Option | Effet |
|---|---|
| `-al`, `--algorithm` | Algorithme de descente de gradient (défaut : `batch`) |
| `-v`, `--validate` | Entraîne sur 80 % des données, affiche la précision sur les 20 % restants, ne sauvegarde rien |

Algorithmes disponibles (bonus) :

| Algorithme | Taille de batch | Learning rate |
|---|---|---|
| `batch` | dataset entier | 0.3 |
| `mini-batch` | 32 | 0.1 |
| `sgd` (stochastique) | 1 | 0.01 |

#### Comprendre les trois algorithmes

Les trois variantes font la même chose : calculer le gradient du coût, puis déplacer `θ` d'un pas `learning_rate` dans la direction opposée. Elles diffèrent par **le nombre d'élèves utilisés pour calculer chaque gradient**, donc par le nombre de mises à jour de `θ` par epoch (un passage complet sur le dataset). À chaque epoch, les données sont mélangées, puis découpées en batchs. L'entraînement s'arrête quand le coût varie de moins de `1e-5` entre deux epochs.

- **Batch gradient descent** : le gradient est calculé sur **tout le dataset**, donc une seule mise à jour par epoch. C'est le gradient « exact ». La descente est régulière et le coût diminue à chaque pas. On peut donc se permettre un grand learning rate (0.3).
- **Stochastic gradient descent (SGD)** : le gradient est calculé sur **un seul élève**, donc `m` mises à jour par epoch. Chaque pas est une estimation très bruitée du vrai gradient : la trajectoire zigzague. Il faut un petit learning rate (0.01) pour ne pas diverger.
- **Mini-batch gradient descent** : le compromis. Le gradient est calculé sur **32 élèves**, donc environ `m / 32` mises à jour par epoch. Le bruit est réduit par la moyenne sur le batch tout en gardant des mises à jour fréquentes (learning rate 0.1).

| | Points forts | Points faibles |
|---|---|---|
| **Batch** | Convergence stable et prévisible ; gradient exact ; vectorisation NumPy optimale ; résultat reproductible | Une seule mise à jour par epoch, donc lent sur un gros dataset ; tout le dataset doit tenir en mémoire ; peut rester coincé dans un minimum local ou un plateau (sans conséquence ici : le coût de la régression logistique est convexe) |
| **SGD** | Mises à jour très fréquentes, donc progrès rapide au début ; mémoire minimale ; adapté aux données qui arrivent en flux (apprentissage en ligne) ; le bruit peut aider à sortir d'un minimum local | Convergence bruitée : le coût oscille autour du minimum sans s'y poser ; sensible au learning rate ; une boucle Python par élève, donc lent en pratique ; le critère d'arrêt sur la variation du coût est moins fiable |
| **Mini-batch** | Bon équilibre entre stabilité et vitesse ; profite de la vectorisation ; standard de fait en deep learning (adapté aux GPU) | Un hyperparamètre de plus (taille du batch) ; reste un peu bruité ; réglage du learning rate à ajuster en fonction de la taille du batch |

**En pratique sur ce projet** : le dataset est petit (1600 élèves, 10 features), donc le batch suffit largement et donne le résultat le plus stable. SGD et mini-batch deviennent intéressants quand le dataset est trop gros pour qu'un passage complet soit rapide, ou ne tient plus en mémoire.

Les paramètres entraînés (poids par maison + moyennes + écarts-types) sont écrits dans `models/trained_params.csv`.

### Prédiction

```bash
python3 logreg_predict.py ../datasets/dataset_test.csv models/trained_params.csv
```

Génère `models/houses.csv` au format attendu :

```
Index,Hogwarts House
0,Gryffindor
1,Hufflepuff
...
```

### Évaluation

Compare un fichier de prédictions à un fichier de vérité terrain (même format) et affiche la précision. Le sujet exige au moins **98 %**.

```bash
python3 evaluate_logreg.py models/houses.csv <truth.csv>
```

## Sources

- [Multiclass classification — Wikipedia](https://en.wikipedia.org/wiki/Multiclass_classification) : stratégies One-vs-Rest et One-vs-One
- [Régression logistique multinomiale — IBM SPSS Statistics](https://www.ibm.com/docs/fr/spss-statistics/30.0.0?topic=regression-multinomial-logistic)
- [Vidéo YouTube](https://www.youtube.com/watch?v=pOsqQ0MAHrY)

- [Logistic regression 5.1: Multiclass - One-vs-rest classification](https://youtu.be/EYXSve6T5BU?si=FD5i8u2zS9t5MvyO)

- [06 7 Logistic Regression Multi Class Classification One Vs All](https://youtu.be/UzpyXRjnBNo?si=DoreCkK_9uK1AJxJ)

- [Régression logistique (multiple) : principes, exemples, interprétation](https://youtu.be/MOKI9LL11C8?si=o5A4k9Id8Zbj2ecH)

- [Régression logistique : les bases | Réseaux de neurones 9](https://youtu.be/pOsqQ0MAHrY?si=oOCFXGWyza-wJjQz)