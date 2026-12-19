import json
from pathlib import Path

import streamlit as st


# 1. Configuration de l'application
BASE_DIR = Path(__file__).resolve().parent
RESULTATS = BASE_DIR / "resultats"
VISUELS = BASE_DIR / "resultats_visuels"

THEMES = {
    "Histoire": ("history", "histoire"),
    "Business": ("business",),
    "Sciences": ("science", "sciences"),
    "Philosophie": ("philosophy", "philosophie"),
    "Romans": ("novel", "novels", "roman", "romans"),
    "Biographies": ("biography", "biographies", "biographie"),
    "Psychologie": ("psychology", "psychologie"),
    "Économie": ("economy", "economics", "economie", "économie"),
}


# 2. Recherche et lecture des livres
def charger_livres():
    livres = {theme: {} for theme in THEMES}

    # En cas de doublon, preferer les textes originaux aux textes pretraites.
    sources = [
        ("corpus_txt_propre", (".txt",)),
        ("corpus_html", (".html", ".htm")),
        ("corpus_txt", (".txt",)),
    ]

    for dossier, extensions in sources:
        racine = BASE_DIR / dossier
        if not racine.is_dir():
            continue

        for categorie in sorted(racine.iterdir()):
            if not categorie.is_dir():
                continue

            for theme, noms in THEMES.items():
                if categorie.name.casefold() not in noms:
                    continue

                for fichier in sorted(categorie.iterdir()):
                    if fichier.is_file() and fichier.suffix.lower() in extensions:
                        livres[theme][fichier.stem] = fichier

    return livres


def lire_livre(chemin):
    texte = chemin.read_text(encoding="utf-8-sig")

    if chemin.suffix.lower() in (".html", ".htm"):
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(texte, "html.parser")
        paragraphes = soup.find_all("p")
        if paragraphes:
            texte = "\n\n".join(p.get_text() for p in paragraphes)
        else:
            texte = soup.get_text(separator="\n", strip=True)

    return texte


# 3. Consultation du corpus
def afficher_corpus():
    livres = charger_livres()
    total = sum(len(fichiers) for fichiers in livres.values())

    st.header("Consultation du corpus")
    st.metric("Livres disponibles", total)
    st.dataframe(
        [{"Catégorie": theme, "Nombre de livres": len(fichiers)}
         for theme, fichiers in livres.items()],
        hide_index=True
    )

    if total < 200:
        st.info("Le corpus est encore en cours de constitution.")

    theme = st.selectbox("Choisir une catégorie", list(livres))
    if not livres[theme]:
        st.warning("Aucun livre disponible dans cette catégorie.")
        return

    nom = st.selectbox("Choisir un livre", list(livres[theme]))
    chemin = livres[theme][nom]

    try:
        texte = lire_livre(chemin)
    except (OSError, UnicodeError, ImportError) as erreur:
        st.error(f"Impossible de lire ce livre : {erreur}")
        return

    st.subheader(nom.replace("_", " "))
    st.caption(f"Source : {chemin.relative_to(BASE_DIR)}")

    if "corpus_txt_propre" in chemin.relative_to(BASE_DIR).parts:
        st.caption("Version TXT disponible : elle peut être déjà prétraitée.")

    st.markdown(
        "<style>textarea {direction: rtl; text-align: right; "
        "font-size: 18px !important;}</style>",
        unsafe_allow_html=True
    )
    st.text_area("Texte du livre", value=texte, height=480,
                 disabled=True, key=str(chemin))


# 4. Visualisation des resultats
def afficher_resultats():
    st.header("Comparaison des représentations")
    chemin = RESULTATS / "comparaison.json"

    if chemin.is_file():
        try:
            with chemin.open(encoding="utf-8-sig") as f:
                resultats = json.load(f)

            tableau = [
                {
                    "Représentation": r["representation"],
                    "Classifieur": r["classifieur"],
                    "Accuracy": r["accuracy"],
                    "Précision": r["precision"],
                    "Rappel": r["recall"],
                    "F1-score macro": r["f1_score"]
                }
                for r in resultats
            ]
            st.dataframe(tableau, hide_index=True)
            if len(tableau) != 20:
                st.warning("La comparaison ne contient pas encore les 20 combinaisons.")
        except (OSError, ValueError, KeyError, TypeError) as erreur:
            st.error(f"Résultats illisibles ou incompatibles : {erreur}")
    else:
        st.info("Les résultats comparatifs ne sont pas encore disponibles.")

    for nom, titre in [
        ("comparaison_accuracy.png", "Comparaison de l'Accuracy"),
        ("comparaison_f1.png", "Comparaison du F1-score macro"),
        ("bilan_oov.png", "Couverture des mots inconnus")
    ]:
        image = RESULTATS / nom
        if image.is_file():
            st.subheader(titre)
            st.image(str(image), caption=titre)

    chemin_oov = RESULTATS / "oov.json"
    if chemin_oov.is_file():
        try:
            with chemin_oov.open(encoding="utf-8-sig") as f:
                bilan = json.load(f)

            st.subheader("Analyse OOV")
            col1, col2 = st.columns(2)
            col1.metric("Taux OOV du TEST", f"{bilan['taux_oov_test']:.2f} %")
            couverture = bilan["couverture_oov_pct"]
            col2.metric("OOV avec fragment connu",
                        f"{couverture:.2f} %" if couverture is not None else "N/A")
        except (OSError, ValueError, KeyError, TypeError) as erreur:
            st.warning(f"Bilan OOV indisponible : {erreur}")

    st.subheader("Autres visualisations")
    st.caption("Visualisations disponibles : à régénérer sur le corpus final.")
    affiche = False
    for nom, titre in [
        ("wordcloud_corpus.png", "Nuage de mots du corpus"),
        ("tsne_word2vec.png", "Projection t-SNE de Word2Vec")
    ]:
        image = VISUELS / nom
        if image.is_file():
            st.image(str(image), caption=titre)
            affiche = True

    if not affiche:
        st.info("Aucune visualisation supplémentaire disponible.")


# 5. Lancement
def main():
    st.set_page_config(
        page_title="Classification des livres arabes",
        layout="wide"
    )
    st.title("Classification thématique des livres arabes")

    section = st.sidebar.radio(
        "Navigation", ["Consulter le corpus", "Visualiser les résultats"]
    )
    if section == "Consulter le corpus":
        afficher_corpus()
    else:
        afficher_resultats()


if __name__ == "__main__":
    main()
