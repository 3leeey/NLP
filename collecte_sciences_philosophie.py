import os
import re
import time
import requests
from bs4 import BeautifulSoup


#  Configuration

BASE_URL = "https://www.safahat.org"

CATEGORIES_URLS = {
    "science": BASE_URL + "/books/categories/science/",
    "philosophy": BASE_URL + "/books/categories/philosophy/"
}

NB_LIVRES = 25
DOSSIER = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "corpus_txt"
)


# Extraction du texte et des liens

def lien_complet(href):
    if href.startswith("http"):
        return href

    return BASE_URL + "/" + href.lstrip("/")


def extraire_texte(html):
    soup = BeautifulSoup(html, "html.parser")
    contenu = soup.find("main")

    if contenu is None:
        contenu = soup.find("article")

    if contenu is None:
        contenu = soup

    paragraphes = contenu.find_all("p")
    textes = []

    for p in paragraphes:
        texte = p.get_text(" ")
        texte = re.sub(r"\s+", " ", texte).strip()

        if texte:
            textes.append(texte)

    return "\n\n".join(textes)


# Récupération de la page suivante

def trouver_page_suivante(soup, url_categorie, num_page):
    for a in soup.find_all("a", href=True):
        lien = lien_complet(a.get("href"))

        if lien.startswith(url_categorie):
            if re.search(rf"(?:page=|/|p=){num_page}/?$", lien):
                return lien

    return f"{url_categorie.rstrip('/')}/{num_page}/"


# Extraction des chapitres d'un livre

def extraire_livre(url_livre):
    r = requests.get(url_livre, timeout=30)

    if r.status_code != 200:
        return "", ""

    soup = BeautifulSoup(r.content, "html.parser")
    titre = soup.title.get_text().strip() if soup.title else "livre"

    id_match = re.search(r"/books/(\d+)", url_livre)

    if not id_match:
        return titre, ""

    book_id = id_match.group(1)
    chapitres = []

    for a in soup.find_all("a", href=re.compile(rf"/books/{book_id}/\d+/?$")):
        lien = lien_complet(a.get("href")).rstrip("/") + "/"

        if lien.startswith(BASE_URL + "/books/") and lien not in chapitres:
            chapitres.append(lien)

    chapitres.sort(key=lambda lien: int(lien.rstrip("/").split("/")[-1]))

    textes = []

    for lien in chapitres:
        r = requests.get(lien, timeout=30)
        time.sleep(0.5)

        if r.status_code != 200:
            return titre, ""

        texte = extraire_texte(r.content)

        if not texte:
            return titre, ""

        textes.append(texte)

    return titre, "\n\n".join(textes)


# Collecte et sauvegarde des livres en TXT

def collecter_livres(categorie, url_categorie):
    dossier = os.path.join(DOSSIER, categorie)
    os.makedirs(dossier, exist_ok=True)

    liens_visites = set()
    pages_visitees = set()
    total = 0
    page = 1
    url_page = url_categorie

    while total < NB_LIVRES and url_page not in pages_visitees:
        pages_visitees.add(url_page)

        print(f"\n{categorie} - Page {page}")

        try:
            r = requests.get(url_page, timeout=30)
        except requests.RequestException as erreur:
            print("Erreur page :", erreur)
            break

        if r.status_code != 200:
            print("Page inaccessible :", url_page)
            break

        soup = BeautifulSoup(r.content, "html.parser")
        nouveaux_liens = []

        for a in soup.find_all("a", href=re.compile(r"/books/\d+/?$")):
            lien = lien_complet(a.get("href")).rstrip("/") + "/"

            if lien.startswith(BASE_URL + "/books/") and lien not in liens_visites:
                liens_visites.add(lien)
                nouveaux_liens.append(lien)

        if not nouveaux_liens:
            break

        for lien in nouveaux_liens:
            if total >= NB_LIVRES:
                break

            try:
                titre, texte = extraire_livre(lien)

                if len(re.findall(r"[\u0621-\u064A]", texte)) >= 500:
                    titre_propre = re.sub(r"[^\w]+", "_", titre)[:50]
                    book_id = re.search(r"/books/(\d+)", lien).group(1)

                    nom_fichier = f"{book_id}_{titre_propre}.txt"
                    chemin = os.path.join(dossier, nom_fichier)

                    with open(chemin, "w", encoding="utf-8") as f:
                        f.write(texte)

                    total += 1
                    print(f"({total}/{NB_LIVRES}) {titre}")
                else:
                    print("Texte insuffisant :", titre)

            except (requests.RequestException, OSError) as erreur:
                print("Erreur livre :", erreur)

            time.sleep(0.5)

        page += 1
        url_page = trouver_page_suivante(soup, url_categorie, page)
        time.sleep(1)

    print(f"{categorie} : {total}/{NB_LIVRES} livres")
    if total < NB_LIVRES:
        print("Attention : collecte incomplète.")

    return total


#  Lancement et vérification de la collecte

if __name__ == "__main__":
    if os.path.isdir(DOSSIER) and os.listdir(DOSSIER):
        print("corpus_txt existe déjà. Renomme-le avant une nouvelle collecte.")
    else:
        total = 0

        for categorie, url in CATEGORIES_URLS.items():
            total += collecter_livres(categorie, url)

        print("\nNombre total de livres :", total)
        if total != NB_LIVRES * len(CATEGORIES_URLS):
            print("Attention : corpus incomplet.")
