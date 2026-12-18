import os
import sys
import json
import math
import tempfile

import numpy as np
import matplotlib.pyplot as plt


# 1. Configuration : les quatre fichiers transmis par les étudiants.
DOSSIER_SCRIPT = os.path.dirname(os.path.abspath(__file__))
DOSSIER_RESULTATS = os.path.join(DOSSIER_SCRIPT, "resultats")

FICHIERS = {
    "BoW": "bow.json",
    "TF-IDF": "tfidf.json",
    "Word2Vec": "word2vec.json",
    "Anti-OOV": "anti_oov.json"
}

CLASSIFIEURS = [
    "SVM",
    "Decision Tree",
    "Random Forest",
    "KNN",
    "Logistic Regression"
]

METRIQUES = ["accuracy", "precision", "recall", "f1_score"]


# 2. Charger les résultats des quatre représentations.
def charger_resultats(dossier=DOSSIER_RESULTATS):
    tous_resultats = []

    cles = ["representation", "classifieur"] + METRIQUES

    for representation, fichier in FICHIERS.items():
        chemin = os.path.join(dossier, fichier)

        if not os.path.isfile(chemin):
            raise FileNotFoundError(f"Résultats manquants : {chemin}")

        with open(chemin, "r", encoding="utf-8-sig") as f:
            resultats = json.load(f)

        if not isinstance(resultats, list) or len(resultats) != 5:
            raise ValueError(f"{fichier} doit contenir exactement 5 résultats.")

        par_classifieur = {}
        noms_representations = set()

        for ligne in resultats:
            resultat = {}

            for cle in cles:
                if cle not in ligne:
                    raise ValueError(
                        f"Format incompatible dans {fichier} : clé {cle} manquante. "
                        "Utiliser evaluation.evaluate_models pour chaque représentation."
                    )
                resultat[cle] = ligne[cle]

            # Tous les résultats réels doivent utiliser la moyenne macro.
            if "rapport" not in ligne or "macro avg" not in ligne["rapport"]:
                raise ValueError(f"Rapport macro manquant dans {fichier}.")

            macro = ligne["rapport"]["macro avg"]
            for metrique, cle_rapport in [
                ("precision", "precision"), ("recall", "recall"),
                ("f1_score", "f1-score")
            ]:
                if not math.isclose(resultat[metrique], macro[cle_rapport],
                                    abs_tol=1e-8):
                    raise ValueError(f"Scores non macro dans {fichier}.")

            nom = resultat["classifieur"]
            noms_representations.add(resultat["representation"])

            if nom not in CLASSIFIEURS or nom in par_classifieur:
                raise ValueError(f"Classifieur inattendu ou dupliqué dans {fichier} : {nom}")

            for metrique in METRIQUES:
                score = resultat[metrique]
                if (not isinstance(score, (int, float))
                        or isinstance(score, bool)
                        or not math.isfinite(score)
                        or not 0 <= score <= 1):
                    raise ValueError(f"Score incorrect : {fichier}, {nom}, {metrique}")

            resultat["representation"] = representation
            par_classifieur[nom] = resultat

        if len(noms_representations) != 1:
            raise ValueError(f"Plusieurs représentations dans {fichier}.")

        for nom in CLASSIFIEURS:
            tous_resultats.append(par_classifieur[nom])

    return tous_resultats


# 3. Comparer les performances et enregistrer les 20 résultats.
def comparer_resultats(resultats, dossier=DOSSIER_RESULTATS):
    os.makedirs(dossier, exist_ok=True)

    with open(os.path.join(dossier, "comparaison.json"), "w", encoding="utf-8") as f:
        json.dump(resultats, f, ensure_ascii=False, indent=2)

    print("\n=== Comparaison des 20 combinaisons ===")
    print(f"{'Représentation':<14} {'Classifieur':<24} {'Accuracy':>9} "
          f"{'Precision':>9} {'Recall':>9} {'F1':>9}")
    print("-" * 80)

    for r in resultats:
        print(f"{r['representation']:<14} {r['classifieur']:<24} "
              f"{r['accuracy']:>9.4f} {r['precision']:>9.4f} "
              f"{r['recall']:>9.4f} {r['f1_score']:>9.4f}")

    for metrique, titre in [("accuracy", "Accuracy"), ("f1_score", "F1-score macro")]:
        meilleur_score = max(r[metrique] for r in resultats)

        print(f"\nMeilleur score {titre} : {meilleur_score:.4f}")

        for r in resultats:
            if r[metrique] == meilleur_score:
                print(f"  {r['representation']} + {r['classifieur']}")


# 4. Créer les graphiques comparatifs pour le rapport et l'interface.
def visualiser_resultats(resultats, dossier=DOSSIER_RESULTATS):
    os.makedirs(dossier, exist_ok=True)

    positions = np.arange(len(CLASSIFIEURS))
    largeur = 0.19

    scores = {
        (r["representation"], r["classifieur"]): r
        for r in resultats
    }

    etiquettes = ["SVM", "Arbre de décision", "Forêt aléatoire", "KNN",
                  "Régression logistique"]

    for metrique, titre, fichier in [
        ("accuracy", "Accuracy", "comparaison_accuracy.png"),
        ("f1_score", "F1-score macro", "comparaison_f1.png")
    ]:
        fig, ax = plt.subplots(figsize=(11, 5.5))

        for i, representation in enumerate(FICHIERS):
            valeurs = [
                scores[(representation, clf)][metrique]
                for clf in CLASSIFIEURS
            ]

            ax.bar(
                positions + (i - 1.5) * largeur,
                valeurs,
                largeur,
                label=representation
            )

        ax.set_xticks(positions)
        ax.set_xticklabels(etiquettes, rotation=12, ha="right")
        ax.set_xlabel("Classifieurs")
        ax.set_ylabel(titre)
        ax.set_title(f"Comparaison des représentations - {titre}")
        ax.set_ylim(0, 1)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=4)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)

        fig.tight_layout()
        fig.savefig(os.path.join(dossier, fichier), dpi=160, bbox_inches="tight")
        plt.close(fig)


# 5. Visualiser les statistiques OOV de la quatrième représentation.
def visualiser_oov(dossier=DOSSIER_RESULTATS):
    chemin = os.path.join(dossier, "oov.json")

    if not os.path.isfile(chemin):
        print("\nBilan OOV non disponible : oov.json manquant.")
        return

    with open(chemin, "r", encoding="utf-8-sig") as f:
        bilan = json.load(f)

    total = bilan["nb_mots_test"]
    nb_oov = bilan["nb_oov"]
    nb_couverts = bilan["nb_oov_couverts"]

    if not 0 <= nb_couverts <= nb_oov <= total:
        raise ValueError("Effectifs OOV incohérents.")

    if total == 0:
        print("Aucun mot de TEST : bilan OOV non calculable.")
        return

    valeurs = [
        100 * (total - nb_oov) / total,
        100 * nb_couverts / total,
        100 * (nb_oov - nb_couverts) / total
    ]

    labels = ["Mots connus", "OOV avec\nfragment connu", "OOV sans\nfragment connu"]

    fig, ax = plt.subplots(figsize=(8, 5))
    barres = ax.bar(labels, valeurs, color=["#4c78a8", "#59a14f", "#e15759"])

    for barre, valeur in zip(barres, valeurs):
        ax.text(barre.get_x() + barre.get_width() / 2,
                valeur + 1, f"{valeur:.1f}%", ha="center")

    ax.set_ylim(0, 110)
    ax.set_ylabel("Pourcentage des mots du TEST")
    ax.set_title("Couverture des mots inconnus par les fragments")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(dossier, "bilan_oov.png"), dpi=160)
    plt.close(fig)

    print(f"\nTaux OOV initial : {100 * nb_oov / total:.2f}% des mots du TEST")
    if nb_oov:
        print(f"Couverture : {100 * nb_couverts / nb_oov:.2f}% des mots OOV")
    else:
        print("Couverture : non applicable, aucun mot OOV.")


# 6. Exécution de la comparaison réelle.
def executer_comparaison(dossier=DOSSIER_RESULTATS):
    resultats = charger_resultats(dossier)
    comparer_resultats(resultats, dossier)
    visualiser_resultats(resultats, dossier)
    visualiser_oov(dossier)
    print("\nFichiers enregistrés dans :", dossier)


# 7. Tester sans attendre les résultats des autres étudiants.
def tester_comparaison():
    with tempfile.TemporaryDirectory() as dossier:
        for i, (representation, fichier) in enumerate(FICHIERS.items()):
            resultats = []

            for j, clf in enumerate(CLASSIFIEURS):
                score = round(0.60 + i * 0.04 + j * 0.02, 4)
                resultats.append({
                    "representation": representation,
                    "classifieur": clf,
                    "accuracy": score,
                    "precision": score,
                    "recall": score,
                    "f1_score": score,
                    "rapport": {"macro avg": {
                        "precision": score, "recall": score, "f1-score": score
                    }}
                })

            with open(os.path.join(dossier, fichier), "w", encoding="utf-8") as f:
                json.dump(resultats, f, ensure_ascii=False, indent=2)

        with open(os.path.join(dossier, "oov.json"), "w", encoding="utf-8") as f:
            json.dump({
                "nb_mots_test": 100,
                "nb_oov": 25,
                "nb_oov_couverts": 15
            }, f)

        print("=== TEST FICTIF - PAS DES RÉSULTATS DU PROJET ===")
        executer_comparaison(dossier)

        assert len(charger_resultats(dossier)) == 20
        for fichier in ["comparaison.json", "comparaison_accuracy.png",
                        "comparaison_f1.png", "bilan_oov.png"]:
            assert os.path.isfile(os.path.join(dossier, fichier))

    print("\nTest réussi. Aucun résultat fictif conservé.")


# 8. Ne rien exécuter automatiquement si le fichier est importé.
if __name__ == "__main__":
    if "--test" in sys.argv:
        tester_comparaison()
    else:
        try:
            executer_comparaison()
        except (FileNotFoundError, ValueError) as erreur:
            print("Erreur :", erreur)
            sys.exit(1)
