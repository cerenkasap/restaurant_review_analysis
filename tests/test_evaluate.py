import numpy as np
import pytest
from sklearn.model_selection import RepeatedStratifiedKFold

from restaurant_sentiment.evaluate import (
    FOLDS,
    REPEATS,
    corrected_interval,
    cross_validate,
    negation_pairs,
)
from restaurant_sentiment.models import build_recipes


class Memoriser:
    """Knows only the reviews it was trained on; answers -1 for any other."""

    def __sklearn_clone__(self):
        return Memoriser()

    def fit(self, texts, labels):
        self.seen = dict(zip(texts, labels, strict=True))
        return self

    def predict(self, texts):
        return np.array([self.seen.get(t, -1) for t in texts])


def test_predictions_never_come_from_a_model_that_saw_the_review():
    texts = np.array([f"review {i}" for i in range(40)], dtype=object)
    labels = np.arange(40) % 2
    splitter = RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=0)
    table = cross_validate(Memoriser(), texts, labels, list(splitter.split(texts, labels)))
    assert table.shape == (REPEATS, 40)
    assert (table == -1).all()


def test_corrected_interval_is_wider_than_the_plain_one():
    differences = np.random.default_rng(0).normal(0.05, 0.02, 50)
    low, high = corrected_interval(differences, 0.2)
    plain_width = 2 * 1.96 * differences.std(ddof=1) / np.sqrt(50)
    assert low < differences.mean() < high
    assert high - low > 2 * plain_width


def test_pairs_differ_only_by_not():
    for plain, negated in negation_pairs():
        assert negated.replace(" not ", " ") == plain


@pytest.mark.parametrize("name", ["2022 cleaning + TF-IDF", "Raw text, word TF-IDF"])
def test_recipes_learn_a_simple_task(name):
    texts = np.array(["good food", "bad food"] * 20, dtype=object)
    labels = np.array([1, 0] * 20)
    model = build_recipes()[name].fit(texts, labels)
    assert model.predict(["good soup", "bad soup"]).tolist() == [1, 0]
