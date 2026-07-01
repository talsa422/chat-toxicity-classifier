"""Trains a TF-IDF + classical ML classifier for gaming chat toxicity.

Usage:
    python src/train.py

Features combine word n-grams (topical/slang signal) with character n-grams
(catches obfuscated toxic words like "s1ktir" or "a$$" that word-level
tokens would miss). Logistic Regression and Linear SVM are each tried
across a few regularization strengths; whichever scores highest on the
validation set (macro F1, since classes are imbalanced) is kept, evaluated
on the test set, and saved to models/.
"""

import os

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

from data_loader import LABEL_NAMES, load_splits
from preprocess import clean_series

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

C_VALUES = (0.1, 1, 10)


def build_vectorizer():
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2), min_df=3, max_features=60000, sublinear_tf=True
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=3,
                    max_features=60000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def main():
    train_df, val_df, test_df = load_splits()

    X_train = clean_series(train_df["message"])
    y_train = train_df["target"]
    X_val = clean_series(val_df["message"])
    y_val = val_df["target"]
    X_test = clean_series(test_df["message"])
    y_test = test_df["target"]

    vectorizer = build_vectorizer()
    X_train_vec = vectorizer.fit_transform(X_train)
    X_val_vec = vectorizer.transform(X_val)
    X_test_vec = vectorizer.transform(X_test)

    candidates = {}
    for c in C_VALUES:
        candidates[f"logistic_regression(C={c})"] = LogisticRegression(
            max_iter=1000, class_weight="balanced", C=c
        )
        candidates[f"linear_svc(C={c})"] = LinearSVC(
            class_weight="balanced", C=c, max_iter=5000
        )

    best_name, best_model, best_score = None, None, -1
    for name, model in candidates.items():
        model.fit(X_train_vec, y_train)
        val_pred = model.predict(X_val_vec)
        score = f1_score(y_val, val_pred, average="macro")
        print(f"[{name}] validation macro F1: {score:.4f}")
        if score > best_score:
            best_name, best_model, best_score = name, model, score

    print(f"\nBest model: {best_name} (validation macro F1: {best_score:.4f})")

    test_pred = best_model.predict(X_test_vec)
    print("\nTest set report:")
    print(
        classification_report(
            y_test, test_pred, target_names=[LABEL_NAMES[i] for i in sorted(LABEL_NAMES)]
        )
    )

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(vectorizer, os.path.join(MODELS_DIR, "vectorizer.joblib"))
    joblib.dump(best_model, os.path.join(MODELS_DIR, "classifier.joblib"))
    print(f"\nSaved vectorizer + {best_name} to {MODELS_DIR}")


if __name__ == "__main__":
    main()
