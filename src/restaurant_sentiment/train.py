"""Train the 2022 recipe and the final recipe on all reviews and save them for the API.

Writes ``artifacts/model.joblib`` and ``artifacts/metrics.json``. The metrics come from
cross-validation, so no review is scored by a model that saw it.

Run with ``python -m restaurant_sentiment.train``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib

from .data import DATA_PATH, load_reviews
from .drift import build_profile
from .embeddings import embed
from .evaluate import summarise
from .models import FINAL, REFERENCE, build_recipes

ARTIFACTS = Path("artifacts")


def fit_bundle() -> dict:
    """Fit both recipes on every review, with the profile that the drift check needs."""
    reviews = load_reviews()
    texts, labels = reviews["text"].to_numpy(dtype=object), reviews["label"].to_numpy()
    vectors = embed(list(texts))
    known = dict(zip(texts, vectors, strict=True))
    recipes = build_recipes(known)
    old = recipes[REFERENCE].fit(texts, labels).best_estimator_
    new = recipes[FINAL].fit(texts, labels).best_estimator_
    scores = new.predict_proba(texts)[:, 1]
    # Drop the vectors, so the reviews are not saved inside the model.
    new.set_params(embed__known=None)
    return {"old": old, "new": new, "profile": build_profile(list(texts), vectors, scores)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    args = parser.parse_args()

    metrics, _, _ = summarise([REFERENCE, FINAL])
    metrics["data_sha256"] = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    bundle = fit_bundle()
    bundle["metrics"] = metrics

    args.artifacts.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.artifacts / "model.joblib", compress=3)
    (args.artifacts / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    size = (args.artifacts / "model.joblib").stat().st_size / 1e6
    print(f"Saved {args.artifacts / 'model.joblib'} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
