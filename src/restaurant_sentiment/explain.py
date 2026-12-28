"""Show which words move the model's answer."""

from __future__ import annotations

import numpy as np

# Leaving out words one at a time means encoding the review once per word.
MAX_WORDS = 40


def explain(pipeline, words: list[str]) -> tuple[float, np.ndarray, list[float]]:
    """Score a review, and measure each word by how the score moves without it.

    Returns the chance of positive, the review's vector, and one number per word in log-odds:
    above 0 pushes towards positive, below 0 towards negative.
    """
    versions = [" ".join(words)]
    if 1 < len(words) <= MAX_WORDS:
        versions += [" ".join(words[:i] + words[i + 1 :]) for i in range(len(words))]
    vectors = pipeline[:-1].transform(versions)
    log_odds = pipeline[-1].decision_function(vectors)
    chance = float(1 / (1 + np.exp(-log_odds[0])))
    pushes = (log_odds[0] - log_odds[1:]).tolist() or [0.0] * len(words)
    return chance, vectors[0], pushes
