
import json
from pathlib import Path

from split import create_split, save_split
from tfidf import TFIDF
from evaluation import evaluate_models, save_results


BASE_DIR = Path(__file__).resolve().parent

CORPUS_PATH = BASE_DIR / "data" / "corpus.json"

SPLIT_PATH = BASE_DIR / "data" / "split.json"

RESULTS_PATH = BASE_DIR / "resultats" / "tfidf.json"


def main():

    # 1. Chargement du corpus

    if not CORPUS_PATH.exists():

        print("Le corpus commun n'est pas encore disponible.")

        print("Fichier attendu :", CORPUS_PATH)

        return

    with open(CORPUS_PATH, "r", encoding="utf-8") as f:

        documents = json.load(f)

    print("Nombre de livres :", len(documents))

    # 2. Chargement ou creation du split

    if SPLIT_PATH.exists():

        with open(SPLIT_PATH, "r", encoding="utf-8") as f:

            split = json.load(f)

    else:

        split = create_split(documents)

        save_split(split, SPLIT_PATH)

    # 3. Recuperation des documents

    docs_by_id = {
        doc["id"]: doc
        for doc in documents
    }

    train_ids = split["train"]

    test_ids = split["test"]

    if set(train_ids) & set(test_ids):

        raise ValueError("Chevauchement entre Train et Test.")

    if set(train_ids + test_ids) != set(docs_by_id):

        raise ValueError("Split incompatible avec le corpus.")

    train_docs = [
        docs_by_id[i] for i in train_ids
    ]

    test_docs = [
        docs_by_id[i] for i in test_ids
    ]

    # 4. Textes et classes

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

    print("Train :", len(train_texts))

    print("Test :", len(test_texts))

    # 5. Vectorisation TF-IDF

    vectorizer = TFIDF()

    X_train = vectorizer.fit_transform(train_texts)

    X_test = vectorizer.transform(test_texts)

    print("\nVocabulaire :", len(vectorizer.vocabulary))

    print("X_train :", X_train.shape)

    print("X_test :", X_test.shape)

    # 6. Statistiques OOV

    oov = vectorizer.calculate_oov(test_texts)

    print("\nStatistiques OOV :", oov)

    # 7. Classification et evaluation

    results = evaluate_models(
        X_train,
        X_test,
        y_train,
        y_test,
        "TF-IDF"
    )

    # 8. Sauvegarde des resultats

    save_results(results, RESULTS_PATH)

    save_results(
        oov,
        BASE_DIR / "resultats" / "tfidf_oov.json"
    )

    print("\nClassification TF-IDF terminee.")


if __name__ == "__main__":

    main()
