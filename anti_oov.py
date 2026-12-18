import os
import sys
import json
from nltk import ngrams


# 1. Paramètre de la représentation : fragments de trois caractères.
N = 3
DOSSIER_SCRIPT = os.path.dirname(os.path.abspath(__file__))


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

    ng_train = preparer_corpus_ngrammes(docs_train, n)
    vocab_ng = set(ng for doc in ng_train for ng in doc)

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


# 5. Exécution sur le corpus commun.
def executer_anti_oov():
    from bow import creer_vocabulaire
    from tfidf import calculer_idf, tfidf_vectoriser_corpus
    from evaluation import (
        charger_split,
        evaluer_representation,
        enregistrer_resultats
    )

    docs_train, docs_test, y_train, y_test = charger_split()

    ng_train = preparer_corpus_ngrammes(docs_train, N)
    ng_test = preparer_corpus_ngrammes(docs_test, N)

    vocab_ng = creer_vocabulaire(ng_train)
    if not vocab_ng:
        raise ValueError("Le vocabulaire des N-grammes est vide.")

    idf_ng = calculer_idf(ng_train, vocab_ng)

    X_train = tfidf_vectoriser_corpus(ng_train, vocab_ng, idf_ng)
    X_test = tfidf_vectoriser_corpus(ng_test, vocab_ng, idf_ng)

    resultats, _ = evaluer_representation(
        "TF-IDF Char-Ngrams (Anti-OOV)",
        X_train, X_test, y_train, y_test
    )

    enregistrer_resultats(resultats, "resultats/anti_oov.json")

    bilan_oov = mesurer_oov(docs_train, docs_test, N)

    dossier = os.path.join(DOSSIER_SCRIPT, "resultats")
    os.makedirs(dossier, exist_ok=True)

    with open(os.path.join(dossier, "oov.json"), "w", encoding="utf-8") as f:
        json.dump(bilan_oov, f, ensure_ascii=False, indent=2)

    print("\n=== Bilan OOV ===")
    print(json.dumps(bilan_oov, ensure_ascii=False, indent=2))


# 6. Petit test indépendant du corpus et des autres étudiants.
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


# 7. Exécuter uniquement lorsque le fichier est lancé directement.
if __name__ == "__main__":
    if "--test" in sys.argv:
        tester_anti_oov()
    else:
        executer_anti_oov()
