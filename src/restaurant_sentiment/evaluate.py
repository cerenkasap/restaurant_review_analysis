"""Compare the recipes and write reports/metrics.json, errors.csv and the figure.

Run with ``python -m restaurant_sentiment.evaluate``.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import RepeatedStratifiedKFold

from .data import ROOT, load_reviews
from .embeddings import embed
from .models import BASELINE, FINAL, build_recipes
from .text import has_negation

FOLDS, REPEATS = 5, 10
REPORTS = ROOT / "reports"

SUBJECTS = ["food", "service", "pizza", "burger", "soup", "staff", "dessert", "atmosphere"]
POSITIVE = ["good", "great", "amazing", "friendly", "fresh", "worth it"]


def negation_pairs() -> list[tuple[str, str]]:
    """Sentence pairs that differ only by "not", so the right answer has to flip."""
    return [
        (f"The {subject} was {word}.", f"The {subject} was not {word}.")
        for subject in SUBJECTS
        for word in POSITIVE
    ]


def corrected_interval(differences: np.ndarray, test_share: float) -> tuple[float, float]:
    """95% interval for a mean difference over repeated CV (Nadeau and Bengio, 2003).

    Folds share training data, so the usual standard error is too small. The
    correction adds the test/train size ratio to 1/n.
    """
    n = len(differences)
    variance = differences.var(ddof=1) * (1 / n + test_share / (1 - test_share))
    margin = stats.t.ppf(0.975, n - 1) * np.sqrt(variance)
    return differences.mean() - margin, differences.mean() + margin


def _fit_and_predict(model, texts, labels, train, test):
    return clone(model).fit(texts[train], labels[train]).predict(texts[test])


def cross_validate(model, texts, labels, splits) -> np.ndarray:
    """Return a (repeats, reviews) table of predictions made without seeing the review."""
    predictions = Parallel(n_jobs=-1)(
        delayed(_fit_and_predict)(model, texts, labels, train, test) for train, test in splits
    )
    table = np.empty((REPEATS, len(texts)), dtype=int)
    for i, ((_, test), predicted) in enumerate(zip(splits, predictions, strict=True)):
        table[i // FOLDS, test] = predicted
    return table


def pair_result(model, texts, labels) -> dict:
    fitted = clone(model).fit(texts, labels)
    plain, negated = zip(*negation_pairs(), strict=True)
    plain_right = fitted.predict(np.array(plain, dtype=object)) == 1
    negated_right = fitted.predict(np.array(negated, dtype=object)) == 0
    return {
        "pairs": len(plain),
        "both_right": int((plain_right & negated_right).sum()),
        "plain_right": int(plain_right.sum()),
        "negated_right": int(negated_right.sum()),
    }


def summarise(names: list[str] | None = None) -> tuple[dict, pd.DataFrame, np.ndarray]:
    """Cross-validate the named recipes (all of them by default).

    Returns the metrics, the reviews, and the final recipe's predictions for each repeat.
    """
    reviews = load_reviews()
    texts = reviews["text"].to_numpy(dtype=object)
    labels = reviews["label"].to_numpy()
    negated = np.array([has_negation(t) for t in texts])

    splitter = RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=0)
    splits = list(splitter.split(texts, labels))
    recipes = build_recipes(dict(zip(texts, embed(list(texts)), strict=True)))
    if names:
        recipes = {name: recipes[name] for name in names}

    results, fold_scores, tables = {}, {}, {}
    for name, model in recipes.items():
        table = cross_validate(model, texts, labels, splits)
        correct = table == labels
        scores = np.array([correct[i // FOLDS, test].mean() for i, (_, test) in enumerate(splits)])
        tables[name], fold_scores[name] = table, scores
        results[name] = {
            "accuracy": scores.mean(),
            "fold_sd": scores.std(ddof=1),
            "accuracy_with_negation": correct[:, negated].mean(),
            "accuracy_without_negation": correct[:, ~negated].mean(),
            "negation_pairs": pair_result(model, texts, labels),
        }
        print(f"{name:32} {scores.mean():.3f}")

    for name in results:
        if name != BASELINE:
            difference = fold_scores[name] - fold_scores[BASELINE]
            low, high = corrected_interval(difference, 1 / FOLDS)
            gain = {"mean": difference.mean(), "low": low, "high": high}
            results[name]["gain_over_baseline"] = gain

    matrix = sum(confusion_matrix(labels, row) for row in tables[FINAL]) / REPEATS
    metrics = {
        "reviews": len(texts),
        "positive": int(labels.sum()),
        "with_negation": int(negated.sum()),
        # What you score on each group by always guessing its more common class.
        "majority_accuracy_with_negation": max(labels[negated].mean(), 1 - labels[negated].mean()),
        "majority_accuracy_without_negation": max(
            labels[~negated].mean(), 1 - labels[~negated].mean()
        ),
        "protocol": f"{FOLDS}-fold cross-validation repeated {REPEATS} times",
        "final_recipe": FINAL,
        "final_confusion_matrix_rows_true_negative_positive": matrix.tolist(),
        "recipes": results,
    }
    rounded = json.loads(json.dumps(metrics), parse_float=lambda x: round(float(x), 4))
    return rounded, reviews.assign(has_negation=negated), tables[FINAL]


def main() -> None:
    metrics, reviews, predictions = summarise()
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    wrong_share = (predictions != reviews["label"].to_numpy()).mean(axis=0)
    errors = reviews.assign(wrong_share=wrong_share)
    errors = errors[errors["wrong_share"] >= 0.5].sort_values(
        ["wrong_share", "text"], ascending=[False, True]
    )
    errors = errors[["text", "label", "wrong_share", "has_negation"]]
    errors.to_csv(REPORTS / "errors.csv", index=False)
    print(f"{len(errors)} reviews are wrong in at least half of the repeats")


if __name__ == "__main__":
    main()
