"""
Collecte des livres Romans et Biographies depuis safahat.org.
Étudiant 1 (thèmes : novels + biographies) — Mini-projet NLP HPC 2026-2027.
Sortie : corpus_txt/novels/*.txt et corpus_txt/biographies/*.txt
"""
import os
import re
import time
import zipfile
import requests
from bs4 import BeautifulSoup

BASE_URL = "https://www.safahat.org"

# ⚠️ À REMPLACER par les URL exactes des catégories Romans et Biographies sur safahat.org
CATEGORIES = {
    "novels":      "https://www.safahat.org/books/categories/novels/",
    "biographies": "https://www.safahat.org/books/categories/biographies/",
}

NB_LIVRES_PAR_THEME = 25
DOSSIER_SORTIE = "corpus_txt"
FICHIER_URLS = "urls_sources/etudiant1_urls.txt"


def extraire_texte_epub(chemin_epub):
    """Extrait le texte UTF-8 d'un EPUB (sans prétraitement)."""
    texte = ""
    with zipfile.ZipFile(chemin_epub, "r") as archive:
        for nom in sorted(archive.namelist()):
            if nom.lower().endswith((".xhtml", ".html", ".htm")):
                html = archive.read(nom).decode("utf-8", errors="ignore")
                soup = BeautifulSoup(html, "html.parser")
                texte += soup.get_text(separator=" ") + " "
    return texte


def telecharger_epub(url_epub, chemin_local):
    """Télécharge un EPUB et vérifie son intégrité."""
    try:
        r = requests.get(url_epub, timeout=30)
        if r.status_code == 200 and len(r.content) > 1000:
            with open(chemin_local, "wb") as f:
                f.write(r.content)
            return True
    except Exception as e:
        print(f"    Erreur téléchargement : {e}")
    return False


def collecter_theme(theme, url_categorie, nb_cible=25):
    dossier_theme = os.path.join(DOSSIER_SORTIE, theme)
    os.makedirs(dossier_theme, exist_ok=True)
    os.makedirs("corpus_epub_tmp", exist_ok=True)

    urls_visitees = set()
    telecharges = 0
    page = 1
    url_page = url_categorie

    print(f"\n=== Thème : {theme} ===")

    while telecharges < nb_cible:
        try:
            r = requests.get(url_page, timeout=30)
            if r.status_code != 200:
                print(f"  Fin de pagination (HTTP {r.status_code})")
                break
        except Exception as e:
            print(f"  Erreur page {page} : {e}")
            break

        soup = BeautifulSoup(r.text, "html.parser")
        liens = soup.find_all("a", href=re.compile(r"/books/\d+/?$"))

        nouveaux = []
        for a in liens:
            href = a.get("href")
            lien = href if href.startswith("http") else BASE_URL + href
            if lien not in urls_visitees:
                urls_visitees.add(lien)
                nouveaux.append(lien)

        if not nouveaux:
            print(f"  Aucun nouveau livre sur la page {page}")
            break

        for url_livre in nouveaux:
            if telecharges >= nb_cible:
                break

            try:
                r_livre = requests.get(url_livre, timeout=30)
                soup_livre = BeautifulSoup(r_livre.text, "html.parser")
                tag = soup_livre.find("a", href=re.compile(r"\.epub$", re.I))

                if tag:
                    href_epub = tag.get("href")
                    url_epub = href_epub if href_epub.startswith("http") else BASE_URL + href_epub
                else:
                    m = re.search(r"/books/(\d+)", url_livre)
                    if not m:
                        continue
                    url_epub = f"{BASE_URL}/books/{m.group(1)}.epub"

                titre = soup_livre.title.string.strip() if soup_livre.title else f"livre_{telecharges+1}"
                titre_propre = re.sub(r"[^\w\u0621-\u064A]+", "_", titre)[:50]
                nom_fichier = f"{telecharges+1:02d}_{titre_propre}"

                chemin_epub = os.path.join("corpus_epub_tmp", f"{theme}_{nom_fichier}.epub")
                chemin_txt = os.path.join(dossier_theme, f"{nom_fichier}.txt")

                if telecharger_epub(url_epub, chemin_epub):
                    texte = extraire_texte_epub(chemin_epub)
                    if len(texte.strip()) > 500:
                        with open(chemin_txt, "w", encoding="utf-8") as f:
                            f.write(texte)
                        telecharges += 1
                        print(f"  ({telecharges}/{nb_cible}) {nom_fichier}.txt")

                        with open(FICHIER_URLS, "a", encoding="utf-8") as f_urls:
                            f_urls.write(f"{theme}\t{url_livre}\t{url_epub}\n")
                    os.remove(chemin_epub)

                time.sleep(1)
            except Exception as e:
                print(f"  Erreur sur {url_livre} : {e}")

        page += 1
        url_page = f"{url_categorie.rstrip('/')}/{page}/"
        time.sleep(1)

    print(f"=== Thème {theme} : {telecharges} livres enregistrés ===")


if __name__ == "__main__":
    os.makedirs("urls_sources", exist_ok=True)
    for theme, url in CATEGORIES.items():
        collecter_theme(theme, url, NB_LIVRES_PAR_THEME)