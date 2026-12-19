import argparse
import json
from pathlib import Path

import arabic_reshaper
from bidi.algorithm import get_display
from gensim.models import Word2Vec
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE


SHORT_NAMES_MAP = {
    "SVM": "SVM",
    "Decision Tree": "DT",
    "Random Forest": "RF",
    "KNN": "KNN",
    "Logistic Regression": "LR",
}


def generer_plot_tsne(model_path, output_path, top_n=30):
    if not model_path.exists():
        print(f"Modele Word2Vec introuvable pour t-SNE : {model_path}")
        return

    model = Word2Vec.load(str(model_path))
    mots = list(model.wv.index_to_key)[:top_n]
    if len(mots) < 5:
        print("Pas assez de mots pour generer le plot t-SNE.")
        return

    tokens = np.array([model.wv[w] for w in mots])
    labels = [get_display(arabic_reshaper.reshape(w)) for w in mots]

    tsne = TSNE(
        n_components=2,
        perplexity=min(5, len(mots) - 1),
        random_state=42,
        init="random",
    )
    new_values = tsne.fit_transform(tokens)

    fig, ax = plt.subplots(figsize=(12, 10))
    for i in range(len(new_values)):
        x, y = new_values[i][0], new_values[i][1]
        ax.scatter(x, y, color="seagreen")
        ax.annotate(
            labels[i],
            xy=(x, y),
            xytext=(5, 2),
            textcoords="offset points",
            ha="right",
            va="bottom",
        )

    ax.set_title("Projection t-SNE des embeddings Word2Vec (TP 8)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


BASE_DIR = Path(__file__).resolve().parent

# 1. Choix des resultats
parser = argparse.ArgumentParser()
parser.add_argument("--final", action="store_true")
args = parser.parse_args()

if args.final:
    INPUT_PATH = BASE_DIR / "resultats" / "word2vec.json"
    MODEL_PATH = BASE_DIR / "resultats" / "word2vec_skipgram.model"
    OUTPUT_DIR = BASE_DIR / "resultats" / "graphiques_word2vec"
    titre = "Corpus commun"
else:
    INPUT_PATH = BASE_DIR / "tests_provisoires" / "word2vec_test.json"
    MODEL_PATH = BASE_DIR / "tests_provisoires" / "word2vec_skipgram.model"
    OUTPUT_DIR = BASE_DIR / "tests_provisoires" / "graphiques_word2vec"
    titre = "Test provisoire"

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"Fichier introuvable : {INPUT_PATH}. "
        "Execute d'abord test_pipeline_word2vec.py."
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Chargement des resultats
with open(INPUT_PATH, "r", encoding="utf-8") as f:
    results = json.load(f)

names = [r["classifieur"] for r in results]
short_names = [SHORT_NAMES_MAP.get(n, n) for n in names]

metrics = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1_score": "F1-score",
}

# 3. Graphiques individuels
for key, label in metrics.items():
    values = [r[key] * 100 for r in results]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(short_names, values, color="seagreen")
    ax.bar_label(bars, fmt="%.1f%%")
    ax.set_ylim(0, 110)
    ax.set_ylabel(label + " (%)")
    ax.set_xlabel("Classifieurs")
    ax.set_title(f"Word2Vec (Skip-Gram) - {label} - {titre}")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{key}.png", dpi=200)
    plt.close(fig)

# 4. Comparaison globale des metriques
x = np.arange(len(names))
width = 0.2

fig, ax = plt.subplots(figsize=(12, 6))
for i, (key, label) in enumerate(metrics.items()):
    values = [r[key] * 100 for r in results]
    ax.bar(x + (i - 1.5) * width, values, width, label=label)

ax.set_xticks(x)
ax.set_xticklabels(short_names)
ax.set_ylim(0, 110)
ax.set_ylabel("Performance (%)")
ax.set_title(f"Comparaison des classifieurs Word2Vec - {titre}")
ax.legend()
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "comparaison_metriques.png", dpi=200)
plt.close(fig)

# 5. Temps d'execution
times = [r["temps"] for r in results]

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(short_names, times, color="darkorange")
ax.bar_label(bars, fmt="%.4f")
ax.set_ylabel("Temps (secondes)")
ax.set_title(f"Temps d'execution Word2Vec - {titre}")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "temps_execution.png", dpi=200)
plt.close(fig)

# 6. Matrices de confusion
for result in results:
    matrix = np.array(result["matrice_confusion"])
    labels = result["classes"]
    seuil = matrix.max() / 2 if matrix.max() > 0 else 0

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(matrix, cmap="Greens")
    fig.colorbar(im, ax=ax)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)

    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(
                j,
                i,
                matrix[i, j],
                ha="center",
                va="center",
                color="white" if matrix[i, j] > seuil else "black",
            )

    ax.set_xlabel("Classe predite")
    ax.set_ylabel("Classe reelle")
    ax.set_title(f"{result['classifieur']} - Word2Vec (Skip-Gram)")

    filename = result["classifieur"].lower().replace(" ", "_")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"confusion_{filename}.png", dpi=200)
    plt.close(fig)

# 7. Projection t-SNE specifique a Word2Vec
generer_plot_tsne(MODEL_PATH, OUTPUT_DIR / "tsne_word2vec.png")

print("\nVISUALISATION WORD2VEC TERMINEE")
print("Graphiques sauvegardes dans :", OUTPUT_DIR)
