
import math
import numpy as np
from collections import Counter


class TFIDF:

    def __init__(self):
        self.vocabulary = {}
        self.idf = {}

    # 1. Construction du vocabulaire Train

    def fit(self, documents):

        self.vocabulary = {}
        self.idf = {}

        vocabulary = set()
        df = Counter()

        for document in documents:

            tokens = document.split()

            vocabulary.update(tokens)

            df.update(set(tokens))

        self.vocabulary = {
            word: i
            for i, word in enumerate(sorted(vocabulary))
        }

        # Nombre de documents Train
        N = len(documents)

        # Calcul IDF
        for word in self.vocabulary:

            self.idf[word] = math.log(
                N / (df[word] + 1)
            )

        return self

    # 2. Transformation des documents

    def transform(self, documents):

        X = np.zeros(
            (len(documents), len(self.vocabulary)),
            dtype=np.float32
        )

        for i, document in enumerate(documents):

            tokens = document.split()

            counts = Counter(tokens)

            total = len(tokens)

            if total == 0:
                continue

            for word, count in counts.items():

                if word in self.vocabulary:

                    j = self.vocabulary[word]

                    tf = count / total

                    X[i, j] = tf * self.idf[word]

        return X

    # 3. Apprentissage et transformation

    def fit_transform(self, documents):

        self.fit(documents)

        return self.transform(documents)

    # 4. Calcul du taux OOV

    def calculate_oov(self, documents):

        total = 0
        unknown = 0

        for document in documents:

            tokens = document.split()

            total += len(tokens)

            for word in tokens:

                if word not in self.vocabulary:

                    unknown += 1

        rate = (
            unknown / total * 100
            if total > 0 else 0
        )

        return {
            "total_tokens": total,
            "oov_tokens": unknown,
            "oov_rate": rate
        }


# 5. Test du module

if __name__ == "__main__":

    train = [
        "اقتصاد تجارة سوق",
        "اقتصاد استثمار مال",
        "نفس سلوك انسان",
        "نفس تفكير شعور"
    ]

    test = [
        "اقتصاد سوق بنك",
        "نفس سلوك"
    ]

    vectorizer = TFIDF()

    X_train = vectorizer.fit_transform(train)

    X_test = vectorizer.transform(test)

    print("Module TF-IDF operationnel.")

    print("Vocabulaire :", len(vectorizer.vocabulary))

    print("X_train :", X_train.shape)

    print("X_test :", X_test.shape)

    print("Statistiques OOV :")

    print(vectorizer.calculate_oov(test))
