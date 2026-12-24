"""Classify reviews from the command line.

    restaurant-sentiment "The tacos were great" "The tacos were not great"

Uses the model in ``artifacts/`` when there is one, and trains it otherwise.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib

from .data import ROOT

MODEL_PATH = ROOT / "artifacts" / "model.joblib"


def load_model(path: Path = MODEL_PATH):
    """Return the final recipe, trained now if there is no saved model."""
    if path.exists():
        return joblib.load(path)["new"]
    from .train import fit_bundle  # needs the training libraries

    print("No saved model yet. Training one, which takes a few seconds.")
    return fit_bundle()["new"]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Classify restaurant reviews.")
    parser.add_argument("reviews", nargs="+", help="one or more reviews, each in quotes")
    args = parser.parse_args(argv)

    chances = load_model().predict_proba(args.reviews)[:, 1]
    for review, chance in zip(args.reviews, chances, strict=True):
        label = "positive" if chance >= 0.5 else "negative"
        print(f"{label}  {chance:.2f}  {review}")


if __name__ == "__main__":
    main()
