"""
Expérience sur le surapprentissage : ajustement de polynômes de degré 1 à 9
sur 10 points bruités, puis mesure de l'erreur d'entraînement et de test.

Génère :
  - figure1_trois_modeles.png : degrés 1, 3 et 9 côte à côte
  - figure2_erreurs.png       : erreur d'entraînement vs test selon le degré
Affiche aussi un tableau des erreurs, à recopier dans la Zone 5.

Dépendances : pip install numpy matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt

# --- Paramètres --------------------------------------------------------
SEED = 42            # change-le pour obtenir d'autres tirages
N_TRAIN = 10         # nombre de points d'entraînement
N_TEST = 200         # nombre de points de test
BRUIT = 0.25         # écart-type du bruit
DEGRES = range(1, 10)

ROUGE = "#d62728"
BLEU = "#1f77b4"
VERT = "#2ca02c"
GRIS = "#7f7f7f"

rng = np.random.default_rng(SEED)


def vraie_fonction(x):
    """La règle 'cachée' que le modèle doit retrouver."""
    return np.sin(2 * np.pi * x)


# --- Données -----------------------------------------------------------
x_train = np.sort(rng.uniform(0, 1, N_TRAIN))
y_train = vraie_fonction(x_train) + rng.normal(0, BRUIT, N_TRAIN)

x_test = rng.uniform(0, 1, N_TEST)
y_test = vraie_fonction(x_test) + rng.normal(0, BRUIT, N_TEST)


def erreur_rmse(y_vrai, y_pred):
    """Erreur quadratique moyenne (racine)."""
    return np.sqrt(np.mean((y_vrai - y_pred) ** 2))


# --- Ajustement et mesures ---------------------------------------------
resultats = []
for d in DEGRES:
    coefs = np.polyfit(x_train, y_train, d)
    err_train = erreur_rmse(y_train, np.polyval(coefs, x_train))
    err_test = erreur_rmse(y_test, np.polyval(coefs, x_test))
    resultats.append((d, err_train, err_test))

print(f"{'Degré':>6} | {'Erreur entraînement':>20} | {'Erreur test':>12}")
print("-" * 46)
for d, e_tr, e_te in resultats:
    print(f"{d:>6} | {e_tr:>20.3f} | {e_te:>12.3f}")

# --- Figure 1 : trois modèles, mêmes données ---------------------------
x_fin = np.linspace(0, 1, 400)
cas = [
    (1, "Sous-apprentissage\n(droite, degré 1)", BLEU),
    (3, "Bon modèle\n(degré 3)", VERT),
    (9, "Surapprentissage\n(degré 9)", ROUGE),
]

fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
for ax, (d, titre, couleur) in zip(axes, cas):
    coefs = np.polyfit(x_train, y_train, d)
    ax.plot(x_fin, vraie_fonction(x_fin), "--", color=GRIS, lw=1.5,
            label="Vraie règle")
    ax.plot(x_fin, np.polyval(coefs, x_fin), color=couleur, lw=3,
            label="Modèle")
    ax.scatter(x_train, y_train, color="black", s=60, zorder=5,
               label="Données d'entraînement")
    ax.set_title(titre, fontsize=16, color=couleur, fontweight="bold")
    ax.set_xlabel("x", fontsize=13)
    ax.set_ylim(-2, 2)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("y", fontsize=13)
axes[0].legend(loc="lower left", fontsize=11)
plt.tight_layout()
plt.savefig("figure1_trois_modeles.png", dpi=300)

# --- Figure 2 : erreur d'entraînement vs test --------------------------
degres = [r[0] for r in resultats]
e_train = [r[1] for r in resultats]
e_test = [r[2] for r in resultats]
d_min = degres[int(np.argmin(e_test))]

fig, ax = plt.subplots(figsize=(8, 5.5))
ax.plot(degres, e_train, "o-", color=BLEU, lw=3, ms=8,
        label="Erreur d'entraînement")
ax.plot(degres, e_test, "s-", color=ROUGE, lw=3, ms=8,
        label="Erreur de test")
ax.axvline(d_min, color=GRIS, ls="--")
ax.annotate("Meilleur modèle\n(erreur de test minimale)",
            xy=(d_min, min(e_test)),
            xytext=(d_min + 1, max(e_test) * 0.6),
            fontsize=12, arrowprops=dict(arrowstyle="->"))
ax.set_xlabel("Complexité du modèle (degré du polynôme)", fontsize=13)
ax.set_ylabel("Erreur (RMSE, échelle log)", fontsize=13)
ax.set_yscale("log")  # l'erreur de test explose : échelle logarithmique
ax.set_xticks(degres)
ax.legend(fontsize=12)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figure2_erreurs.png", dpi=300)

print(f"\nDegré avec la plus faible erreur de test : {d_min}")
print("Figures enregistrées : figure1_trois_modeles.png, figure2_erreurs.png")
