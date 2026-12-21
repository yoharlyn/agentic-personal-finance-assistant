"""Clasificación supervisada y evaluación con comercios reservados."""
from __future__ import annotations

import csv
import re
import unicodedata
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

from .data import CATEGORIES

CONFIDENCE_THRESHOLD = 0.45
UNKNOWN = "Sin clasificar"


def clean_text(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(c for c in decomposed if not unicodedata.combining(c))
    return re.sub(r"\d+", " ", plain)


def read_labels(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def train_model(directory: Path) -> Pipeline:
    rows = read_labels(directory / "train.csv")
    model = Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2), sublinear_tf=True)),
        ("classifier", LogisticRegression(random_state=42, max_iter=1000, C=4)),
    ])
    model.fit([row["descripcion"] for row in rows], [row["categoria"] for row in rows])
    return model


def classify(model: Pipeline, descriptions: list[str]) -> list[tuple[str, float]]:
    if not descriptions:
        return []
    probabilities = model.predict_proba(descriptions)
    results = []
    for row in probabilities:
        best = int(row.argmax())
        confidence = float(row[best])
        category = str(model.classes_[best]) if confidence >= CONFIDENCE_THRESHOLD else UNKNOWN
        results.append((category, confidence))
    return results


def evaluate(model: Pipeline, directory: Path) -> dict:
    train = read_labels(directory / "train.csv")
    test = read_labels(directory / "test.csv")
    assert {row["comercio"] for row in train}.isdisjoint({row["comercio"] for row in test})
    truth = [row["categoria"] for row in test]
    classified = classify(model, [row["descripcion"] for row in test])
    predicted = [category for category, _ in classified]
    labels = [*CATEGORIES, UNKNOWN]
    return {
        "train_rows": len(train), "test_rows": len(test),
        "train_merchants": len({row["comercio"] for row in train}),
        "test_merchants": len({row["comercio"] for row in test}),
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, labels=list(CATEGORIES), average="macro", zero_division=0)),
        "coverage": sum(p != UNKNOWN for p in predicted) / len(predicted),
        "classification_report": classification_report(truth, predicted, labels=list(CATEGORIES), output_dict=True, zero_division=0),
        "labels": labels, "confusion_matrix": confusion_matrix(truth, predicted, labels=labels).tolist(),
    }
