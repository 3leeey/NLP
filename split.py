
import json
from pathlib import Path
from collections import Counter
from sklearn.model_selection import train_test_split


# 1. Chemins des fichiers

BASE_DIR = Path(__file__).resolve().parent

CORPUS_PATH = BASE_DIR / "data" / "corpus.json"

SPLIT_PATH = BASE_DIR / "data" / "split.json"


# 2. Separation Train / Test

def create_split(documents):

    ids = [doc["id"] for doc in documents]

    labels = [doc["theme"] for doc in documents]

    if len(set(ids)) != len(ids):
        raise ValueError("Identifiants dupliques dans le corpus.")

    train_ids, test_ids = train_test_split(
        ids,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    split = {
        "random_state": 42,
        "test_size": 0.2,
        "train": train_ids,
        "test": test_ids
    }

    # Verification des repartitions

    labels_by_id = {
        doc["id"]: doc["theme"]
        for doc in documents
    }

    print("\nNombre total de livres :", len(documents))

    print("Nombre de livres Train :", len(train_ids))

    print("Nombre de livres Test :", len(test_ids))

    print("\nRepartition Train :")

    print(dict(Counter(
        labels_by_id[i] for i in train_ids
    )))

    print("\nRepartition Test :")

    print(dict(Counter(
        labels_by_id[i] for i in test_ids
    )))

    return split


# 3. Sauvegarde JSON

def save_split(split, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(path, "w", encoding="utf-8") as f:

        json.dump(
            split,
            f,
            ensure_ascii=False,
            indent=4
        )

    print("\nSplit sauvegarde :", path)


# 4. Programme principal

if __name__ == "__main__":

    if not CORPUS_PATH.exists():

        print("corpus.json non disponible.")

        print("Execution du test temporaire.")

        documents = [
            {
                "id": f"{theme}_{i}",
                "theme": theme
            }
            for theme in ["economie", "psychologie"]
            for i in range(25)
        ]

        split = create_split(documents)

        save_split(
            split,
            BASE_DIR / "data" / "split_test.json"
        )

    else:

        with open(
            CORPUS_PATH,
            "r",
            encoding="utf-8"
        ) as f:

            documents = json.load(f)

        split = create_split(documents)

        save_split(split, SPLIT_PATH)
