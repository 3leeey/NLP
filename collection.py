from collections import Counter  # TP 5
import os
import re
from bidi.algorithm import get_display
from bs4 import BeautifulSoup  # TP 1
import nltk
from nltk.corpus import stopwords  # TP 2
from nltk.stem.isri import ISRIStemmer  # Adaptation TP 2 pour l'arabe
import numpy as np  # TP 8
import requests  # TP 1
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
import time

# ==============================================================================
# CONFIGURATION GÉNÉRALE
# ==============================================================================
DOSSIER_SCRIPT = os.path.dirname(os.path.abspath(__file__))
BASE_URL = 'https://www.safahat.org'

# Mettre False si les livres HTML (ou les 8 thèmes fusionnés) sont déjà dans corpus_html/
LANCER_COLLECTE = True

CATEGORIES_URLS = {
    'history': 'https://www.safahat.org/books/categories/history/',
    'Business': 'https://www.safahat.org/books/categories/business/',
}
NB_LIVRES_PAR_CATEGORIE = 25
MAX_CHAPITRES_PAR_LIVRE = 15

STOP_WORDS_AR = set(stopwords.words('arabic'))
STEMMER_AR = ISRIStemmer()


# ==============================================================================
# ÉTAPE 1 : COLLECTE DES LIVRES EN HTML (TP 1)
# ==============================================================================
def trouver_page_suivante(soup, url_categorie, num_page):
  for a in soup.find_all('a', href=True):
    href = a.get('href')
    if re.search(rf'(?:page=|/|p=){num_page}/?$', href):
      if href.startswith('http'):
        return href
      return BASE_URL + (href if href.startswith('/') else '/' + href)
  return f"{url_categorie.rstrip('/')}/{num_page}/"


def extraire_html_livre_complet(url_livre):
  resp = requests.get(url_livre)
  if resp.status_code != 200:
    return None, ''

  html_fiche = resp.text
  soup = BeautifulSoup(html_fiche, 'html.parser')
  titre = soup.title.string.strip() if soup.title else 'livre'

  id_match = re.search(r'/books/(\d+)', url_livre)
  if not id_match:
    return titre, html_fiche

  book_id = id_match.group(1)
  liens_chapitres = []
  for a in soup.find_all('a', href=re.compile(rf'/books/{book_id}/\d+/?$')):
    href = a.get('href')
    lien_chap = (
        href
        if href.startswith('http')
        else BASE_URL + (href if href.startswith('/') else '/' + href)
    )
    if lien_chap not in liens_chapitres:
      liens_chapitres.append(lien_chap)

  liens_chapitres.sort(
      key=lambda u: int(re.search(r'/(\d+)/?$', u).group(1))
  )
  if MAX_CHAPITRES_PAR_LIVRE is not None:
    liens_chapitres = liens_chapitres[:MAX_CHAPITRES_PAR_LIVRE]

  contenu_html_total = [html_fiche]
  for url_chap in liens_chapitres:
    try:
      r_chap = requests.get(url_chap)
      if r_chap.status_code == 200:
        contenu_html_total.append(r_chap.text)
      time.sleep(0.5)
    except Exception as e:
      print(f'    Erreur chapitre {url_chap} : {e}')

  return titre, '\n'.join(contenu_html_total)


def collecter_livres_html(
    nom_categorie, url_categorie, nb_cible=NB_LIVRES_PAR_CATEGORIE
):
  dossier_sortie = os.path.join(DOSSIER_SCRIPT, 'corpus_html', nom_categorie)
  os.makedirs(dossier_sortie, exist_ok=True)

  liens_visites = set()
  telecharges = 0
  page = 1
  url_page = url_categorie

  while telecharges < nb_cible:
    print(f'[{nom_categorie}] Exploration page {page} : {url_page}')
    reponse = requests.get(url_page)
    if reponse.status_code != 200:
      break

    soup = BeautifulSoup(reponse.text, 'html.parser')
    balises_a = soup.find_all('a', href=re.compile(r'/books/\d+/?$'))

    nouveaux_liens = []
    for a in balises_a:
      href = a.get('href')
      lien_complet = (
          href
          if href.startswith('http')
          else BASE_URL + (href if href.startswith('/') else '/' + href)
      )
      if lien_complet not in liens_visites:
        liens_visites.add(lien_complet)
        nouveaux_liens.append(lien_complet)

    if not nouveaux_liens:
      break

    for url_livre in nouveaux_liens:
      if telecharges >= nb_cible:
        break
      try:
        titre, html_complet = extraire_html_livre_complet(url_livre)
        if html_complet and len(html_complet) > 1000:
          titre_propre = re.sub(r'[^\w\u0621-\u064A]+', '_', titre)[:50]
          nom_fichier = f'{telecharges + 1:02d}_{titre_propre}.html'
          chemin_fichier = os.path.join(dossier_sortie, nom_fichier)
          with open(chemin_fichier, 'w', encoding='utf-8') as f:
            f.write(html_complet)
          telecharges += 1
          print(f'  ({telecharges}/{nb_cible}) Sauvegardé : {nom_fichier}')
        time.sleep(0.5)
      except Exception as e:
        print(f'  Erreur sur {url_livre} : {e}')

    page += 1
    url_page = trouver_page_suivante(soup, url_categorie, page)
    time.sleep(1)
if __name__ == '__main__':
  for categorie, url in CATEGORIES_URLS.items():
    collecter_livres_html(categorie, url, NB_LIVRES_PAR_CATEGORIE)
