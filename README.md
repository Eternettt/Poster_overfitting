# Surapprentissage (overfitting) : expérience en Python

Script réalisé pour un poster universitaire : *« Quand l'IA apprend par cœur »*
(Licence 1 Maths-Info, Université d'Évry - Paris-Saclay, 2026-2027).

Il illustre le surapprentissage avec un exemple simple : on ajuste des
polynômes de degré 1 à 9 sur 10 points bruités, puis on compare l'erreur sur
les données d'entraînement et sur de nouvelles données de test.

## Ce que fait le script

1. Génère 10 points d'entraînement autour de la courbe `y = sin(2πx)`, avec du
   bruit aléatoire, et 200 points de test.
2. Ajuste des polynômes de degré 1 à 9 sur les points d'entraînement
   (`numpy.polyfit`).
3. Mesure l'erreur (RMSE) sur les points d'entraînement et sur les points de test.
4. Affiche un tableau des erreurs dans le terminal.
5. Enregistre deux figures en 300 dpi (adaptées à l'impression en A3).

## Installation

Il faut Python 3 avec `numpy` (version 1.17 ou plus récente) et `matplotlib`.

```bash
pip install numpy matplotlib
```

## Utilisation

```bash
python surapprentissage.py
```

Le script crée dans le dossier courant :

- `figure1_trois_modeles.png` : trois modèles face aux mêmes données
  (degré 1, 3 et 9).
- `figure2_erreurs.png` : erreur d'entraînement et erreur de test selon le
  degré du polynôme (échelle logarithmique).

## Paramètres

Ils se modifient au début du fichier :

| Paramètre | Valeur par défaut | Rôle |
|---|---|---|
| `SEED` | `42` | Graine aléatoire (change le tirage des points) |
| `N_TRAIN` | `10` | Nombre de points d'entraînement |
| `N_TEST` | `200` | Nombre de points de test |
| `BRUIT` | `0.25` | Écart-type du bruit ajouté aux données |
| `DEGRES` | `range(1, 10)` | Degrés de polynômes testés |

Essayez d'augmenter `N_TRAIN` : avec plus de données, le surapprentissage au
degré 9 diminue.

## Résultats (graine 42)

| Degré | Erreur d'entraînement | Erreur de test |
|---|---|---|
| 1 | 0,463 | 0,487 |
| 3 | 0,161 | 0,298 |
| 6 | 0,092 | 0,796 |
| 9 | 0,000 | ≈ 2994 |

Au degré 9, le polynôme passe par les 10 points d'entraînement (erreur nulle),
mais il se trompe énormément sur de nouvelles données : son erreur de test est
environ 10 000 fois plus grande que celle du degré 3. Le meilleur modèle est
celui de degré 3.

Les valeurs exactes peuvent légèrement varier selon la version de `numpy` ou si
vous changez `SEED`.

## Figures

![Trois modèles](figure1_trois_modeles.png)

![Erreurs d'entraînement et de test](figure2_erreurs.png)

## Pour aller plus loin

- Hastie, Tibshirani, Friedman (2009), *The Elements of Statistical Learning*,
  Springer : <https://doi.org/10.1007/978-0-387-84858-7>
- Belkin et al. (2019), *Reconciling modern machine-learning practice and the
  classical bias-variance trade-off*, PNAS :
  <https://doi.org/10.1073/pnas.1903070116>
- Goodfellow, Bengio, Courville (2016), *Deep Learning*, MIT Press :
  <https://www.deeplearningbook.org>

## Auteur

Donatien Dupré, Licence 1 - Portail Maths-Info, Université d'Évry - Paris-Saclay.
