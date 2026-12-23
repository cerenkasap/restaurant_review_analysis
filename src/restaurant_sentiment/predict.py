"""Classify reviews from the command line.

    restaurant-sentiment "The tacos were great" "The tacos were not great"

The first call trains the final recipe on all reviews and saves it in ``models/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np

from .data import ROOT, load_reviews
from .embeddings import embed
from .models import FINAL, build_recipes

MODEL_PATH = ROOT / "models" / "sentiment.joblib"


def train(path: Path = MODEL_PATH):
    """Fit the final recipe on every review and save it."""
    reviews = load_reviews()
    texts = reviews["text"].to_numpy(dtype=object)
    # Encode once for the penalty search, then drop the vectors so they aren't saved.
    known = dict(zip(texts, embed(list(texts)), strict=True))
    model = build_recipes(known)[FINAL].fit(texts, reviews["label"].to_numpy()).best_estimator_
    model.set_params(embed__known=None)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return model


def load_model(path: Path = MODEL_PATH):
    return joblib.load(path) if path.exists() else train(path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Classify restaurant reviews.")
    parser.add_argument("reviews", nargs="+", help="one or more reviews, each in quotes")
    parser.add_argument("--retrain", action="store_true", help="train again before predicting")
    args = parser.parse_args(argv)

    model = train() if args.retrain else load_model()
    chances = model.predict_proba(np.array(args.reviews, dtype=object))[:, 1]
    for review, chance in zip(args.reviews, chances, strict=True):
        label = "positive" if chance >= 0.5 else "negative"
        print(f"{label}  {chance:.2f}  {review}")


if __name__ == "__main__":
    main()
