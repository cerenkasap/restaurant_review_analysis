"""Compare new reviews with the training reviews, using the population stability index (PSI).

PSI measures how much a distribution moved. Common reading: below 0.1 is stable, 0.1 to 0.25 is
worth watching, above 0.25 is a significant shift.

Text has no columns to compare, so each review is described by four numbers: its length, whether
it has a negation, how close it is to the training reviews in meaning, and its predicted chance
of being positive.

Run with ``python -m restaurant_sentiment.drift --data new_reviews.csv`` (needs a "text" column).
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import joblib
import numpy as np

from .text import has_negation

WATCH, ALERT = 0.1, 0.25
BINS = 5


def describe(texts: list[str], vectors: np.ndarray, scores: np.ndarray, centre: np.ndarray) -> dict:
    """Return the four numbers for every review, one array per feature."""
    return {
        "words": np.array([len(t.split()) for t in texts], dtype=float),
        "has_negation": np.array([has_negation(t) for t in texts], dtype=float),
        "similarity_to_training": np.asarray(vectors @ centre, dtype=float),
        "positive_probability": np.asarray(scores, dtype=float),
    }


def _shares(values: np.ndarray, edges: list[float]) -> list[float]:
    counts = np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1)
    return (counts / len(values)).tolist()


def build_profile(texts: list[str], vectors: np.ndarray, scores: np.ndarray) -> dict:
    """Summarise the training reviews, so monitoring doesn't need their text."""
    centre = vectors.mean(axis=0)
    centre = centre / np.linalg.norm(centre)
    features = {}
    for name, values in describe(texts, vectors, scores, centre).items():
        quantiles = np.quantile(values, np.linspace(0, 1, BINS + 1)[1:-1])
        edges = [0.5] if name == "has_negation" else sorted({float(q) for q in quantiles})
        features[name] = {"edges": edges, "shares": _shares(values, edges)}
    return {"centre": centre, "features": features}


def psi(expected: list[float], actual: list[float], floor: float = 1e-3) -> float:
    e, a = np.maximum(expected, floor), np.maximum(actual, floor)
    return float(((a - e) * np.log(a / e)).sum())


def compare(described: dict, profile: dict) -> dict[str, float]:
    return {
        name: round(psi(ref["shares"], _shares(described[name], ref["edges"])), 4)
        for name, ref in profile["features"].items()
    }


def status(values: dict[str, float]) -> str:
    worst = max(values.values())
    return "alert" if worst > ALERT else "watch" if worst > WATCH else "stable"


class LiveDrift:
    """Drift of the most recent reviews. Keeps four numbers per review and never the text."""

    def __init__(self, profile: dict, window: int = 500, minimum: int = 100):
        self.profile, self.minimum = profile, minimum
        self.recent: deque[tuple[float, ...]] = deque(maxlen=window)

    def add(self, text: str, vector: np.ndarray, score: float) -> None:
        described = describe([text], vector[None], np.array([score]), self.profile["centre"])
        self.recent.append(tuple(float(v[0]) for v in described.values()))

    def values(self) -> dict[str, float]:
        """PSI per feature, or nothing while there are too few reviews to judge."""
        rows = list(self.recent)
        if len(rows) < self.minimum:
            return {}
        columns = np.array(rows).T
        return compare(dict(zip(self.profile["features"], columns, strict=True)), self.profile)


def check(texts: list[str], bundle: dict) -> dict:
    vectors = bundle["model"][:-1].transform(texts)
    scores = bundle["model"][-1].predict_proba(vectors)[:, 1]
    values = compare(
        describe(texts, vectors, scores, bundle["profile"]["centre"]), bundle["profile"]
    )
    return {
        "reviews": len(texts),
        "status": status(values),
        "positive_share": round(float((scores >= 0.5).mean()), 4),
        "psi": values,
    }


def main() -> None:
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help='CSV file with a "text" column')
    parser.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    args = parser.parse_args()

    report = check(pd.read_csv(args.data)["text"].tolist(), joblib.load(args.model))
    print(json.dumps(report, indent=2))
    if report["status"] == "alert":
        raise SystemExit("Significant drift: label some of these reviews before trusting scores.")


if __name__ == "__main__":
    main()
