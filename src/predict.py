"""Classifies chat messages using the trained model.

Usage:
    python src/predict.py "gg ez noobs" "nice play team, well played"
    echo "some message" | python src/predict.py
"""

import os
import sys

import joblib

from data_loader import LABEL_NAMES
from lexicon import lexicon_severity
from preprocess import clean_text

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def load_model():
    vectorizer = joblib.load(os.path.join(MODELS_DIR, "vectorizer.joblib"))
    model = joblib.load(os.path.join(MODELS_DIR, "classifier.joblib"))
    return vectorizer, model


def predict(messages, vectorizer, model):
    cleaned = [clean_text(m) for m in messages]
    vectors = vectorizer.transform(cleaned)
    predictions = model.predict(vectors)

    labels = []
    for message, prediction in zip(messages, predictions):
        lexicon_match = lexicon_severity(message)
        severity = max(prediction, lexicon_match) if lexicon_match is not None else prediction
        labels.append(LABEL_NAMES[severity])
    return labels


def main():
    messages = sys.argv[1:]
    if not messages:
        messages = [line.strip() for line in sys.stdin if line.strip()]
    if not messages:
        print("Usage: python src/predict.py \"message one\" \"message two\" ...")
        return

    vectorizer, model = load_model()
    labels = predict(messages, vectorizer, model)
    for message, label in zip(messages, labels):
        print(f"[{label}] {message}")


if __name__ == "__main__":
    main()
