from word2vec import (entrainer_word2vec,
                      word2vec_vectoriser_corpus
                      )

import json
import os
import arabic_reshaper
from bidi.algorithm import get_display
import matplotlib.pyplot as plt  # TP 3 & TP 8
from nltk.corpus import stopwords  # TP 2
import numpy as np  # TP 8
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE  # TP 8
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from extraction import (charger_corpus)
import pickle

DOSSIER_SCRIPT = os.path.dirname(os.path.abspath(__file__))

def generer_plot_tsne(model, chemin_sortie):
  mots = list(model.wv.index_to_key)[:30]
  if len(mots) < 5:
    return
  tokens = np.array([model.wv[w] for w in mots])
  labels = [get_display(arabic_reshaper.reshape(w)) for w in mots]

  tsne = TSNE(
      n_components=2,
      perplexity=min(5, len(mots) - 1),
      random_state=42,
      init='random',
  )
  new_values = tsne.fit_transform(tokens)

  plt.figure(figsize=(12, 10))
  for i in range(len(new_values)):
    x, y = new_values[i][0], new_values[i][1]
    plt.scatter(x, y)
    plt.annotate(
        labels[i],
        xy=(x, y),
        xytext=(5, 2),
        textcoords='offset points',
        ha='right',
        va='bottom',
    )
  plt.title('Projection t-SNE des embeddings Word2Vec (TP 8)')
  plt.savefig(chemin_sortie, bbox_inches='tight')
  plt.close()

def evaluer_representation(nom_rep, X_train, X_test, y_train, y_test):
  classifieurs = {
      'SVM': SVC(kernel='linear', random_state=42),
      'Arbre de décision': DecisionTreeClassifier(random_state=42),
      'Forêt aléatoire': RandomForestClassifier(
          n_estimators=100, random_state=42
      ),
      'KNN': KNeighborsClassifier(n_neighbors=5),
      'Régression logistique': LogisticRegression(
          max_iter=1000, random_state=42
      ),
  }

  print(f'\n==================== {nom_rep} ====================')
  print(
      f"{'Classifieur':<24} | {'Accuracy':<8} | {'Precision':<9} |"
      f" {'Recall':<8} | {'F1-Score':<8}"
  )
  print('-' * 70)

  resultats, modeles_entraines = [], {}
  for nom_clf, clf in classifieurs.items():
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = round(accuracy_score(y_test, y_pred), 4)
    prec = round(
        precision_score(y_test, y_pred, average='weighted', zero_division=0), 4
    )
    rec = round(
        recall_score(y_test, y_pred, average='weighted', zero_division=0), 4
    )
    f1 = round(
        f1_score(y_test, y_pred, average='weighted', zero_division=0), 4
    )

    print(
        f'{nom_clf:<24} | {acc:<8.4f} | {prec:<9.4f} | {rec:<8.4f} | {f1:<8.4f}'
    )
    resultats.append({
        'Representation': nom_rep,
        'Classifieur': nom_clf,
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1-Score': f1,
    })
    modeles_entraines[nom_clf] = clf

  return resultats, modeles_entraines

def creer_vocabulaire(corpus_train):
  mots_uniques = sorted(list(set(mot for doc in corpus_train for mot in doc)))
  return {mot: idx for idx, mot in enumerate(mots_uniques)}

if __name__ == '__main__':
  dossier_visuels = os.path.join(DOSSIER_SCRIPT, 'resultat')
  os.makedirs(dossier_visuels, exist_ok=True)
  # 2. Chargement & Statistiques
  corpus_docs, labels, _ = charger_corpus()
  if len(set(labels)) < 2:
    print(
        'Erreur : il faut au moins 2 catégories non vides dans corpus_html/.'
    )
    exit()


  # 3. Découpage Train / Test
  docs_train, docs_test, y_train, y_test = train_test_split(
      corpus_docs, labels, test_size=0.2, random_state=42, stratify=labels
  )
  vocabulaire = creer_vocabulaire(docs_train)
  
  tokens_test = [t for doc in docs_test for t in doc]
  oov_count = sum(1 for t in tokens_test if t not in vocabulaire)
  taux_oov = (round(100 * oov_count / len(tokens_test), 2) if len(tokens_test) > 0 else 0)
  print(f'\nVocabulaire train : {len(vocabulaire)} termes | Taux OOV test :'f' {taux_oov}%')
  
  tous_resultats = []
  w2v_model = entrainer_word2vec(docs_train)
  oov_w2v = sum(1 for t in tokens_test if t not in w2v_model.wv)
  taux_oov_w2v = (
      round(100 * oov_w2v / len(tokens_test), 2) if len(tokens_test) > 0 else 0
  )
  print(
      f'Vocabulaire Word2Vec : {len(w2v_model.wv)} termes | Taux OOV Word2Vec :'
      f' {taux_oov_w2v}%'
  )
  
  w2v_model.save(os.path.join(dossier_visuels, 'word2vec_skipgram.model'))

  res_w2v, modeles_w2v = evaluer_representation(
        '3. Word2Vec (Skip-Gram)',
        word2vec_vectoriser_corpus(docs_train, w2v_model),
        word2vec_vectoriser_corpus(docs_test, w2v_model),
        y_train,
        y_test,
    )
  tous_resultats.extend(res_w2v)
  # Export JSON et modèle sauvegardé pour l'interface Streamlit
  with open(
        os.path.join(dossier_visuels, 'word2vec.json'),
        'w',
        encoding='utf-8',
    ) as f:
      json.dump(
          {
              'taux_oov_test': taux_oov,
              'taille_vocab': len(vocabulaire),
              'taux_oov_w2v': taux_oov_w2v,
              'taille_vocab_w2v': len(w2v_model.wv),
              'resultats': tous_resultats,
          },
          f,
          ensure_ascii=False,
          indent=2,
      )
  print('\nPipeline terminé ! Fichiers générés dans resultats_visuels/')
  with open(os.path.join(dossier_visuels, 'modele_demo.pkl'), 'wb') as f_pkl:
    pickle.dump(
      {
          'type': 'word2vec',
          'clf': modeles_w2v['SVM'],
          'w2v_file': 'word2vec_skipgram.model',
      },
      f_pkl,
  )