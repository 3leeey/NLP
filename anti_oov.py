from pathlib import Path
import sys
import json
from nltk import ngrams


# 1. Paramètre de la représentation : fragments de trois caractères.
N = 3
DOSSIER_SCRIPT = Path(__file__).resolve().parent
CORPUS_PATH = DOSSIER_SCRIPT / "data" / "corpus.json"
SPLIT_PATH = DOSSIER_SCRIPT / "data" / "split.json"
DOSSIER_RESULTATS = DOSSIER_SCRIPT / "resultats"


# 2. Transformer un livre prétraité en N-grammes de caractères.
def extraire_ngrammes_caracteres(doc, n=3):
    ngrammes_doc = []

    for mot in doc:
        if len(mot) >= n:
            for ng in ngrams(mot, n):
                ngrammes_doc.append("".join(ng))
        elif mot:
            ngrammes_doc.append(mot)

    return ngrammes_doc


# 3. Appliquer la transformation à tous les livres d'un corpus.
def preparer_corpus_ngrammes(corpus, n=3):
    return [
        extraire_ngrammes_caracteres(doc, n)
        for doc in corpus
    ]


# 4. Mesurer les mots inconnus (OOV) et leur couverture par fragments.
def mesurer_oov(docs_train, docs_test, n=3):
    vocab_mots = set(mot for doc in docs_train for mot in doc)

    vocab_ng = set(extraire_ngrammes_caracteres(vocab_mots, n))

    mots_test = [mot for doc in docs_test for mot in doc]
    mots_oov = [mot for mot in mots_test if mot not in vocab_mots]

    nb_total = len(mots_test)
    nb_oov = len(mots_oov)
    nb_oov_couverts = 0

    for mot in mots_oov:
        fragments = extraire_ngrammes_caracteres([mot], n)
        if any(ng in vocab_ng for ng in fragments):
            nb_oov_couverts += 1

    taux_oov = 100 * nb_oov / nb_total if nb_total else 0

    couverture = 100 * nb_oov_couverts / nb_oov if nb_oov else None

    return {
        "n": n,
        "nb_mots_test": nb_total,
        "nb_oov": nb_oov,
        "taux_oov_test": round(taux_oov, 2),
        "nb_oov_couverts": nb_oov_couverts,
        "couverture_oov_pct": round(couverture, 2)
        if couverture is not None else None,
        "taille_vocab_mots": len(vocab_mots),
        "taille_vocab_ngrammes": len(vocab_ng)
    }


# 5. Chargement du corpus et du split commun de Rayane.
def charger_split():
    if not CORPUS_PATH.exists() or not SPLIT_PATH.exists():
        raise FileNotFoundError(
            "Il faut d'abord le corpus commun data/corpus.json "
            "et le split commun data/split.json."
        )

    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        documents = json.load(f)

    with open(SPLIT_PATH, "r", encoding="utf-8") as f:
        split = json.load(f)

    docs_by_id = {doc["id"]: doc for doc in documents}
    train_ids = split["train"]
    test_ids = split["test"]

    if len(docs_by_id) != len(documents):
        raise ValueError("Identifiants dupliques dans le corpus.")

    if len(set(train_ids + test_ids)) != len(train_ids + test_ids):
        raise ValueError("Identifiants dupliques ou chevauchement Train/Test.")

    if set(train_ids + test_ids) != set(docs_by_id):
        raise ValueError("Split incompatible avec le corpus.")

    train_docs = [docs_by_id[i] for i in train_ids]
    test_docs = [docs_by_id[i] for i in test_ids]

    docs_train = [doc["text"].split() for doc in train_docs]
    docs_test = [doc["text"].split() for doc in test_docs]
    y_train = [doc["theme"] for doc in train_docs]
    y_test = [doc["theme"] for doc in test_docs]

    return docs_train, docs_test, y_train, y_test


# 6. Vectorisation et evaluation avec les modules communs.
def executer_anti_oov():
    from tfidf import TFIDF
    from evaluation import evaluate_models, save_results

    docs_train, docs_test, y_train, y_test = charger_split()

    print("Train :", len(docs_train))
    print("Test :", len(docs_test))

    ng_train = [
        " ".join(extraire_ngrammes_caracteres(doc, N))
        for doc in docs_train
    ]
    ng_test = [
        " ".join(extraire_ngrammes_caracteres(doc, N))
        for doc in docs_test
    ]

    vectorizer = TFIDF()
    X_train = vectorizer.fit_transform(ng_train)
    X_test = vectorizer.transform(ng_test)

    if not vectorizer.vocabulary:
        raise ValueError("Le vocabulaire des trigrammes est vide.")

    print("Vocabulaire :", len(vectorizer.vocabulary))
    print("X_train :", X_train.shape)
    print("X_test :", X_test.shape)

    resultats = evaluate_models(
        X_train, X_test, y_train, y_test, "Anti-OOV"
    )

    save_results(resultats, DOSSIER_RESULTATS / "anti_oov.json")

    bilan_oov = mesurer_oov(docs_train, docs_test, N)
    bilan_oov["oov_fragments"] = vectorizer.calculate_oov(ng_test)
    save_results(bilan_oov, DOSSIER_RESULTATS / "oov.json")

    print("\n=== Bilan OOV ===")
    print(json.dumps(bilan_oov, ensure_ascii=False, indent=2))


# 7. Petit test indépendant du corpus et des autres étudiants.
def tester_anti_oov():
    docs_train = [["علوم", "علمي"], ["فلسفة", "فكر"]]
    docs_test = [["العلوم", "فلسفة"], ["قمر"]]

    print("Données fictives :")
    print("TRAIN :", docs_train)
    print("TEST  :", docs_test)

    print("\nTrigrammes de العلوم :")
    print(extraire_ngrammes_caracteres(["العلوم"], N))

    print("\nBilan OOV sur les données fictives :")
    print(json.dumps(
        mesurer_oov(docs_train, docs_test, N),
        ensure_ascii=False, indent=2
    ))


# 8. Exécuter uniquement lorsque le fichier est lancé directement.
if __name__ == "__main__":
    if "--test" in sys.argv:
        tester_anti_oov()
    else:
        try:
            executer_anti_oov()
        except (FileNotFoundError, ValueError, ImportError) as erreur:
            print("Erreur :", erreur)
            sys.exit(1)
