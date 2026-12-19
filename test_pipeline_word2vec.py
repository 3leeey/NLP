import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle
from evaluation import evaluate_models, save_results
from split import create_split, save_split
from word2vec import Word2VecVectorizer


def charger_documents_depuis_txt(corpus_dir):
    documents = []
    seen = set()

    if not corpus_dir.exists():
        raise FileNotFoundError(f"Dossier introuvable : {corpus_dir}")

    for folder in sorted(corpus_dir.iterdir()):
        if not folder.is_dir():
            continue

        theme = folder.name
        for file in sorted(folder.glob("*.txt")):
            text = file.read_text(encoding="utf-8-sig").strip()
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
                "text": text,
            })

    return documents


# 1. Configuration des chemins
BASE_DIR = Path(__file__).resolve().parent
CORPUS_DIR = BASE_DIR / "corpus_txt_propre"

parser = argparse.ArgumentParser()
parser.add_argument("--final", action="store_true")
args = parser.parse_args()

if args.final:
    OUTPUT_DIR = BASE_DIR / "resultats"
    RESULTS_PATH = OUTPUT_DIR / "word2vec.json"
    OOV_PATH = OUTPUT_DIR / "word2vec_oov.json"
    CORPUS_JSON_PATH = BASE_DIR / "data" / "corpus.json"
    SPLIT_JSON_PATH = BASE_DIR / "data" / "split.json"
    titre_mode = "CORPUS COMMUN (FINAL)"
else:
    OUTPUT_DIR = BASE_DIR / "tests_provisoires"
    RESULTS_PATH = OUTPUT_DIR / "word2vec_test.json"
    OOV_PATH = OUTPUT_DIR / "word2vec_oov_test.json"
    CORPUS_JSON_PATH = OUTPUT_DIR / "corpus_test.json"
    SPLIT_JSON_PATH = OUTPUT_DIR / "split_test.json"
    titre_mode = "CORPUS PROVISOIRE"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = OUTPUT_DIR / "word2vec_skipgram.model"
DEMO_PKL_PATH = OUTPUT_DIR / "modele_demo.pkl"

# 2. Chargement du corpus
if args.final and CORPUS_JSON_PATH.exists():
    with open(CORPUS_JSON_PATH, "r", encoding="utf-8") as f:
        documents = json.load(f)
else:
    documents = charger_documents_depuis_txt(CORPUS_DIR)
    CORPUS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CORPUS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(documents, f, ensure_ascii=False, indent=4)

themes_presents = dict(Counter(doc["theme"] for doc in documents))
print(f"\n===== {titre_mode} =====")
print("Nombre de livres :", len(documents))
print("Repartition :", themes_presents)

if len(themes_presents) < 2:
    raise ValueError("Il faut au moins 2 categories non vides dans le corpus.")

# 3. Separation Train / Test (split commun avec TF-IDF)
if args.final and SPLIT_JSON_PATH.exists():
    with open(SPLIT_JSON_PATH, "r", encoding="utf-8") as f:
        split = json.load(f)
    print("\nSplit commun charge :", SPLIT_JSON_PATH)
else:
    split = create_split(documents)
    save_split(split, SPLIT_JSON_PATH)

docs_by_id = {doc["id"]: doc for doc in documents}
train_docs = [docs_by_id[i] for i in split["train"]]
test_docs = [docs_by_id[i] for i in split["test"]]

train_texts = [doc["text"] for doc in train_docs]
test_texts = [doc["text"] for doc in test_docs]
y_train = [doc["theme"] for doc in train_docs]
y_test = [doc["theme"] for doc in test_docs]

# 4. Vectorisation Word2Vec (Skip-Gram)
print("\n===== VECTORISATION WORD2VEC (SKIP-GRAM) =====")
vectorizer = Word2VecVectorizer(
    vector_size=100,
    window=5,
    min_count=2,
    sg=1,
    seed=42,
)
X_train = vectorizer.fit_transform(train_texts)
X_test = vectorizer.transform(test_texts)

print("Vocabulaire train :", len(vectorizer.vocabulary))
print("Vocabulaire Word2Vec (min_count=2) :", len(vectorizer.model.wv))
print("X_train :", X_train.shape)
print("X_test :", X_test.shape)

# 5. Calcul du taux OOV
oov = vectorizer.calculate_oov(test_texts)
print("\n===== STATISTIQUES OOV =====")
print(oov)

# 6. Evaluation des cinq classifieurs
print("\n===== CLASSIFICATION =====")
results, trained_models = evaluate_models(
    X_train,
    X_test,
    y_train,
    y_test,
    "Word2Vec (Skip-Gram)",
    return_models=True,
)

# 7. Sauvegardes (JSON, modele Word2Vec et meilleur classifieur pour demo)
save_results(results, RESULTS_PATH)
save_results(oov, OOV_PATH)
vectorizer.save(MODEL_PATH)

best = max(results, key=lambda r: r["f1_score"])
with open(DEMO_PKL_PATH, "wb") as f_pkl:
    pickle.dump(
        {
            "type": "word2vec",
            "model_name": best["classifieur"],
            "clf": trained_models[best["classifieur"]],
            "w2v_file": MODEL_PATH.name,
        },
        f_pkl,
    )
print(f"Modele de demo sauvegarde : {DEMO_PKL_PATH} ({best['classifieur']})")

# 8. Resume
print("\n===== RESUME DES RESULTATS =====")
for result in results:
    print(
        f"{result['classifieur']:<22} | "
        f"Accuracy : {round(result['accuracy'] * 100, 2)}% | "
        f"F1 : {round(result['f1_score'] * 100, 2)}%"
    )

print("\nMeilleur classifieur (F1) :", best["classifieur"])
print("Meilleur F1-score :", round(best["f1_score"] * 100, 2), "%")
print("\nTEST PIPELINE WORD2VEC TERMINE")
