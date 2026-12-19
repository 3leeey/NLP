from pathlib import Path
from gensim.models import Word2Vec
import numpy as np


def entrainer_word2vec(
    corpus_train_tokens,
    vector_size=100,
    window=5,
    min_count=2,
    sg=1,
    seed=42,
):
    return Word2Vec(
        sentences=corpus_train_tokens,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=sg,
        seed=seed,
    )


def word2vec_vectoriser_corpus(corpus_tokens, model):
    dim = model.vector_size
    if not corpus_tokens:
        return np.empty((0, dim), dtype=np.float32)

    vecteurs_docs = []
    for doc in corpus_tokens:
        vecteurs_mots = [model.wv[mot] for mot in doc if mot in model.wv]
        if vecteurs_mots:
            vecteurs_docs.append(np.mean(vecteurs_mots, axis=0))
        else:
            vecteurs_docs.append(np.zeros(dim, dtype=np.float32))
    return np.array(vecteurs_docs, dtype=np.float32)


class Word2VecVectorizer:
    """Meme interface que TFIDF (fit_transform / transform / calculate_oov)."""

    def __init__(self, vector_size=100, window=5, min_count=2, sg=1, seed=42):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.sg = sg
        self.seed = seed
        self.model = None
        self.vocabulary = {}

    @staticmethod
    def _tokenize_docs(texts):
        return [
            text.split() if isinstance(text, str) else list(text)
            for text in texts
        ]

    def fit(self, train_texts):
        tokenized_train = self._tokenize_docs(train_texts)
        mots_uniques = sorted({mot for doc in tokenized_train for mot in doc})
        self.vocabulary = {mot: idx for idx, mot in enumerate(mots_uniques)}

        self.model = entrainer_word2vec(
            tokenized_train,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            sg=self.sg,
            seed=self.seed,
        )
        return self

    def transform(self, texts):
        if self.model is None:
            raise RuntimeError(
                "Appelle fit() ou fit_transform() avant transform()."
            )
        tokenized = self._tokenize_docs(texts)
        return word2vec_vectoriser_corpus(tokenized, self.model)

    def fit_transform(self, train_texts):
        self.fit(train_texts)
        return self.transform(train_texts)

    def calculate_oov(self, test_texts):
        if self.model is None:
            raise RuntimeError(
                "Appelle fit() ou fit_transform() avant calculate_oov()."
            )

        tokenized_test = self._tokenize_docs(test_texts)
        tokens_test = [tok for doc in tokenized_test for tok in doc]
        total_tokens = len(tokens_test)

        # 1. OOV par rapport au vocabulaire complet du train (comparable a TF-IDF)
        oov_vocab = sum(1 for tok in tokens_test if tok not in self.vocabulary)
        taux_oov_vocab = (
            round(100 * oov_vocab / total_tokens, 2) if total_tokens > 0 else 0.0
        )

        # 2. OOV reel par rapport a model.wv (filtre par min_count)
        oov_w2v = sum(1 for tok in tokens_test if tok not in self.model.wv)
        taux_oov_w2v = (
            round(100 * oov_w2v / total_tokens, 2) if total_tokens > 0 else 0.0
        )

        docs_nuls = sum(
            1
            for doc in tokenized_test
            if not any(tok in self.model.wv for tok in doc)
        )

        return {
            "representation": (
                "Word2Vec (Skip-Gram)" if self.sg == 1 else "Word2Vec (CBOW)"
            ),
            "taille_vocab_train": len(self.vocabulary),
            "taille_vocab_w2v": len(self.model.wv),
            "tokens_test": total_tokens,
            "oov_vocab_count": oov_vocab,
            "taux_oov_vocab_pct": taux_oov_vocab,
            "oov_w2v_count": oov_w2v,
            "taux_oov_w2v_pct": taux_oov_w2v,
            "docs_vecteur_nul": docs_nuls,
        }

    def save(self, path):
        if self.model is None:
            raise RuntimeError("Aucun modele Word2Vec a sauvegarder.")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(str(target))
