"""Show what each recipe reads in a review, and which words move its answer."""

from __future__ import annotations

import numpy as np

from .text import clean

# Leaving out words one at a time means encoding the review once per word.
MAX_WORDS = 40


def old_words(pipeline, words: list[str]) -> list[dict]:
    """What the 2022 recipe keeps of each word, and that word's push in log-odds."""
    vectorizer, classifier = pipeline["tfidf"], pipeline["classifier"]
    row = vectorizer.transform([clean(" ".join(words))])
    push = row.multiply(classifier.coef_[0]).toarray()[0]
    split = vectorizer.build_analyzer()
    result = []
    for word in words:
        kept = clean(word)
        known = {t for t in split(kept) if t in vectorizer.vocabulary_}
        result.append(
            {
                "word": word,
                "kept": bool(kept),
                "known": bool(known),
                "push": float(sum(push[vectorizer.vocabulary_[t]] for t in known)),
            }
        )
    return result


def new_words(pipeline, words: list[str]) -> tuple[float, np.ndarray, list[dict]]:
    """Score a review, and measure each word by how the score moves without it.

    Returns the chance of positive, the review's vector, and one entry per word.
    """
    versions = [" ".join(words)]
    if 1 < len(words) <= MAX_WORDS:
        versions += [" ".join(words[:i] + words[i + 1 :]) for i in range(len(words))]
    vectors = pipeline[:-1].transform(versions)
    log_odds = pipeline[-1].decision_function(vectors)
    chance = float(1 / (1 + np.exp(-log_odds[0])))
    pushes = (log_odds[0] - log_odds[1:]).tolist() or [0.0] * len(words)
    return (
        chance,
        vectors[0],
        [{"word": w, "push": p} for w, p in zip(words, pushes, strict=True)],
    )
