from collections import Counter  # TP 5
import json
import os
import re
import time
import arabic_reshaper
from bidi.algorithm import get_display
from bs4 import BeautifulSoup  # TP 1
from gensim.models import Word2Vec  # TP 8
import matplotlib.pyplot as plt  # TP 3 & TP 8
import nltk
from nltk import ConditionalFreqDist, FreqDist, ngrams  # TP 3 & TP 5
from nltk.corpus import stopwords  # TP 2
from nltk.stem.isri import ISRIStemmer  # Adaptation TP 2 pour l'arabe
import numpy as np  # TP 8
import requests  # TP 1
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE  # TP 8
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from wordcloud import WordCloud as wCloud  # TP 3

DOSSIER_SCRIPT = os.path.dirname(os.path.abspath(__file__))

STOP_WORDS_AR = set(stopwords.words('arabic'))
STEMMER_AR = ISRIStemmer()



def extraire_texte_html(chemin_html):
  with open(chemin_html, 'r', encoding='utf-8') as html:
    soup = BeautifulSoup(html, 'html.parser')
  paragraphes = soup.find_all('p')
  if paragraphes:
    return ' '.join(p.get_text() for p in paragraphes)
  return soup.get_text()


def nettoyer_et_pretraiter_arabe(texte):
  """Tokenisation par RegexpTokenizer (TP 2), Stopwords et Stemming."""
  ExpReg = nltk.RegexpTokenizer(r'[\u0621-\u064A\u064B-\u065F\u0670]+')
  tokens = ExpReg.tokenize(texte)
  tokens_sans_sw = [t for t in tokens if t not in STOP_WORDS_AR and len(t) > 1]
  tokens_racines = [STEMMER_AR.stem(t) for t in tokens_sans_sw]
  return tokens_racines


def charger_corpus(dossier_racine_html=None):
  if dossier_racine_html is None:
    dossier_racine_html = os.path.join(DOSSIER_SCRIPT, 'corpus_html')

  corpus_docs, labels, noms_fichiers = [], [], []
  if not os.path.exists(dossier_racine_html):
    return corpus_docs, labels, noms_fichiers

  dossier_txt_base = os.path.join(DOSSIER_SCRIPT, 'corpus_txt_propre')
  os.makedirs(dossier_txt_base, exist_ok=True)

  themes_trouves = sorted([
      d
      for d in os.listdir(dossier_racine_html)
      if os.path.isdir(os.path.join(dossier_racine_html, d))
  ])

  for theme in themes_trouves:
    dossier = os.path.join(dossier_racine_html, theme)
    dossier_sortie = os.path.join(dossier_txt_base, theme)
    os.makedirs(dossier_sortie, exist_ok=True)

    for fichier in sorted(os.listdir(dossier)):
      if fichier.lower().endswith(('.html', '.htm')):
        chemin_html = os.path.join(dossier, fichier)
        try:
          texte_brut = extraire_texte_html(chemin_html)
          tokens_racines = nettoyer_et_pretraiter_arabe(texte_brut)
          if len(tokens_racines) > 0:
            corpus_docs.append(tokens_racines)
            labels.append(theme)
            noms_fichiers.append(fichier)

            nom_txt = os.path.splitext(fichier)[0] + '.txt'
            with open(
                os.path.join(dossier_sortie, nom_txt), 'w', encoding='utf-8'
            ) as out:
              out.write(' '.join(tokens_racines))
        except Exception as e:
          print(f'Erreur sur {fichier} : {e}')

  print('Répartition des livres chargés par thème :', dict(Counter(labels)))
  return corpus_docs, labels, noms_fichiers
if __name__ == '__main__':
  docs, labels, noms = charger_corpus()
  print(f'Total chargé : {len(docs)} livres')