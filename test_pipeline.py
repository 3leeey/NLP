
import json
from pathlib import Path
from collections import Counter
import hashlib

from split import create_split, save_split
from tfidf import TFIDF
from evaluation import evaluate_models, save_results


# 1. Configuration des chemins

BASE_DIR = Path(__file__).resolve().parent

CORPUS_DIR = BASE_DIR / "corpus_txt_propre"

TEST_DIR = BASE_DIR / "tests_provisoires"

TEST_DIR.mkdir(parents=True, exist_ok=True)


# 2. Chargement des livres pretraites

documents = []
seen = set()

for folder in sorted(CORPUS_DIR.iterdir()):

    if not folder.is_dir():
        continue

    theme = folder.name

    for file in sorted(folder.glob("*.txt")):

        text = file.read_text(
            encoding="utf-8-sig"
        ).strip()

        if not text:
            print("Livre vide ignore :", file.name)
            continue

        fingerprint = hashlib.sha256(
            " ".join(text.split()).encode("utf-8")
        ).hexdigest()

        if fingerprint in seen:
            print("Doublon ignore :", file.name)
            continue

        seen.add(fingerprint)

        documents.append({
            "id": f"{theme}/{file.name}",
            "theme": theme,
            "text": text
        })


print("\n===== CORPUS PROVISOIRE =====")

print("Nombre de livres :", len(documents))

print("Repartition :", dict(Counter(
    doc["theme"] for doc in documents
)))


# 3. Sauvegarde du corpus provisoire

with open(
    TEST_DIR / "corpus_test.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        documents,
        f,
        ensure_ascii=False,
        indent=4
    )


# 4. Separation Train / Test

split = create_split(documents)

save_split(
    split,
    TEST_DIR / "split_test.json"
)

docs_by_id = {
    doc["id"]: doc
    for doc in documents
}

train_docs = [
    docs_by_id[i]
    for i in split["train"]
]

test_docs = [
    docs_by_id[i]
    for i in split["test"]
]

train_texts = [
    doc["text"] for doc in train_docs
]

test_texts = [
    doc["text"] for doc in test_docs
]

y_train = [
    doc["theme"] for doc in train_docs
]

y_test = [
    doc["theme"] for doc in test_docs
]


# 5. Vectorisation TF-IDF

print("\n===== VECTORISATION TF-IDF =====")

vectorizer = TFIDF()

X_train = vectorizer.fit_transform(
    train_texts
)

X_test = vectorizer.transform(
    test_texts
)

print("Vocabulaire :", len(
    vectorizer.vocabulary
))

print("X_train :", X_train.shape)

print("X_test :", X_test.shape)


# 6. Calcul du taux OOV

oov = vectorizer.calculate_oov(
    test_texts
)

print("\n===== STATISTIQUES OOV =====")

print(oov)


# 7. Evaluation des cinq classifieurs

print("\n===== CLASSIFICATION =====")

results = evaluate_models(
    X_train,
    X_test,
    y_train,
    y_test,
    "TF-IDF"
)


# 8. Sauvegarde des resultats

save_results(
    results,
    TEST_DIR / "tfidf_test.json"
)

save_results(
    oov,
    TEST_DIR / "tfidf_oov_test.json"
)


# 9. Affichage du resume

print("\n===== RESUME DES RESULTATS =====")

for result in results:

    print(
        result["classifieur"],
        "Accuracy :",
        round(result["accuracy"] * 100, 2),
        "%"
    )

best = max(
    results,
    key=lambda r: r["accuracy"]
)

print("\nMeilleur classifieur :",
      best["classifieur"])

print("Meilleure accuracy :",
      best["accuracy"] * 100, "%")

print("\nTEST PIPELINE TERMINE")
