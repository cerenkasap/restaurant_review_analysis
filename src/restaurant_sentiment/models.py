"""The recipes that are compared. Each one takes raw review text."""

from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from .embeddings import SentenceEmbedder
from .text import remove_stop_words, remove_stop_words_keep_negations

# Strength of the L2 penalty (1/C in older versions of scikit-learn).
ALPHA_GRID = [0.03, 0.1, 0.3, 1, 3, 10]


def _tuned(steps) -> GridSearchCV:
    """Put the steps before a logistic regression whose penalty is chosen on training data only."""
    pipeline = Pipeline([*steps, ("classifier", LogisticRegression(max_iter=2000))])
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    return GridSearchCV(pipeline, {"classifier__alpha": ALPHA_GRID}, cv=folds, scoring="accuracy")


def build_recipes(known_embeddings=None) -> dict:
    """Return every recipe by name. "Counts" are TF-IDF weights of the words or characters."""
    return {
        "Always one class": DummyClassifier(strategy="most_frequent"),
        "Stop words removed": _tuned(
            [("clean", FunctionTransformer(remove_stop_words)), ("tfidf", TfidfVectorizer())]
        ),
        "Stop words removed, negations kept": _tuned(
            [
                ("clean", FunctionTransformer(remove_stop_words_keep_negations)),
                ("tfidf", TfidfVectorizer()),
            ]
        ),
        "Word counts": _tuned([("tfidf", TfidfVectorizer())]),
        "Character counts": _tuned(
            [("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True))]
        ),
        "Sentence embeddings": _tuned([("embed", SentenceEmbedder(known_embeddings))]),
    }


BASELINE = "Word counts"
FINAL = "Sentence embeddings"
