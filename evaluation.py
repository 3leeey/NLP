
import time
import json
from pathlib import Path

from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# 1. Definition des cinq classifieurs

def get_classifiers():
    return {
        "SVM": SVC(kernel="linear"),

        "Decision Tree": DecisionTreeClassifier(
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ),

        "KNN": KNeighborsClassifier(
            n_neighbors=5
        ),

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42
        )
    }


# 2. Evaluation des classifieurs

def evaluate_models(X_train, X_test,
                    y_train, y_test,
                    representation):

    results = []
    classifiers = get_classifiers()

    labels = sorted(set(y_train) | set(y_test))

    for name, model in classifiers.items():

        print(f"\nEvaluation : {representation} - {name}")

        start = time.perf_counter()

        # Entrainement
        model.fit(X_train, y_train)

        # Prediction
        y_pred = model.predict(X_test)

        elapsed = time.perf_counter() - start

        # Calcul des metriques
        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test, y_pred,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            y_test, y_pred,
            average="macro",
            zero_division=0
        )

        f1 = f1_score(
            y_test, y_pred,
            average="macro",
            zero_division=0
        )

        # Matrice de confusion
        matrix = confusion_matrix(
            y_test, y_pred,
            labels=labels
        )

        # Rapport de classification
        report = classification_report(
            y_test, y_pred,
            labels=labels,
            output_dict=True,
            zero_division=0
        )

        result = {
            "representation": representation,
            "classifieur": name,
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "temps": float(elapsed),
            "classes": labels,
            "matrice_confusion": matrix.tolist(),
            "rapport": report
        }

        results.append(result)

        print(f"Accuracy  : {accuracy:.4f}")
        print(f"Precision : {precision:.4f}")
        print(f"Recall    : {recall:.4f}")
        print(f"F1-score  : {f1:.4f}")
        print(f"Temps     : {elapsed:.4f} s")

    return results


# 3. Sauvegarde des resultats en JSON

def save_results(results, filename):

    path = Path(filename)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            results,
            f,
            ensure_ascii=False,
            indent=4
        )

    print(f"\nResultats sauvegardes : {path}")


# 4. Verification du module

if __name__ == "__main__":

    print("Module evaluation operationnel.")

    print("\nClassifieurs disponibles :")

    for name in get_classifiers():
        print("-", name)
