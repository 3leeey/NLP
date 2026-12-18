
import json
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent

# 1. Choix des resultats

parser = argparse.ArgumentParser()

parser.add_argument(
    "--final",
    action="store_true"
)

args = parser.parse_args()

if args.final:
    INPUT_PATH = BASE_DIR / "resultats" / "tfidf.json"
    OUTPUT_DIR = BASE_DIR / "resultats" / "graphiques_tfidf"
    titre = "Corpus commun"
else:
    INPUT_PATH = BASE_DIR / "tests_provisoires" / "tfidf_test.json"
    OUTPUT_DIR = BASE_DIR / "tests_provisoires" / "graphiques"
    titre = "Test provisoire"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Chargement des resultats

with open(INPUT_PATH, "r", encoding="utf-8") as f:
    results = json.load(f)

names = [r["classifieur"] for r in results]

short_names = ["SVM", "DT", "RF", "KNN", "LR"]

metrics = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1_score": "F1-score"
}

# 3. Graphiques individuels

for key, label in metrics.items():

    values = [r[key] * 100 for r in results]

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        short_names,
        values,
        color="steelblue"
    )

    ax.bar_label(bars, fmt="%.1f%%")

    ax.set_ylim(0, 110)
    ax.set_ylabel(label + " (%)")
    ax.set_xlabel("Classifieurs")

    ax.set_title(
        f"TF-IDF - {label} - {titre}"
    )

    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{key}.png",
        dpi=200
    )

    plt.close(fig)


# 4. Comparaison globale des metriques

x = np.arange(len(names))
width = 0.2

fig, ax = plt.subplots(figsize=(12, 6))

for i, (key, label) in enumerate(metrics.items()):

    values = [r[key] * 100 for r in results]

    ax.bar(
        x + (i - 1.5) * width,
        values,
        width,
        label=label
    )

ax.set_xticks(x)
ax.set_xticklabels(short_names)
ax.set_ylim(0, 110)
ax.set_ylabel("Performance (%)")

ax.set_title(
    f"Comparaison des classifieurs TF-IDF - {titre}"
)

ax.legend()
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "comparaison_metriques.png",
    dpi=200
)

plt.close(fig)


# 5. Temps d'execution

times = [r["temps"] for r in results]

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(
    short_names,
    times,
    color="darkorange"
)

ax.bar_label(bars, fmt="%.4f")

ax.set_ylabel("Temps (secondes)")
ax.set_title(f"Temps d'execution - {titre}")

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "temps_execution.png",
    dpi=200
)

plt.close(fig)


# 6. Matrices de confusion

for result in results:

    matrix = np.array(
        result["matrice_confusion"]
    )

    labels = result["classes"]

    fig, ax = plt.subplots(figsize=(8, 7))

    im = ax.imshow(matrix, cmap="Blues")

    fig.colorbar(im, ax=ax)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))

    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)

    for i in range(len(labels)):
        for j in range(len(labels)):

            ax.text(
                j, i, matrix[i, j],
                ha="center",
                va="center",
                color="white" if matrix[i, j] > matrix.max() / 2 else "black"
            )

    ax.set_xlabel("Classe predite")
    ax.set_ylabel("Classe reelle")

    ax.set_title(
        result["classifieur"] + " - TF-IDF"
    )

    filename = result["classifieur"].lower()
    filename = filename.replace(" ", "_")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"confusion_{filename}.png",
        dpi=200
    )

    plt.close(fig)


print("\nVISUALISATION TERMINEE")
print("Graphiques sauvegardes dans :", OUTPUT_DIR)
