import numpy as np
import pytest

from restaurant_sentiment.data import load_reviews
from restaurant_sentiment.drift import LiveDrift, check, psi

OFF_TOPIC = [f"The battery of phone number {i} dies after two hours of calls." for i in range(150)]


def test_psi_is_zero_only_for_equal_shares():
    assert psi([0.5, 0.5], [0.5, 0.5]) == 0
    assert psi([0.5, 0.5], [0.9, 0.1]) > 0.25


@pytest.mark.model
def test_reviews_like_the_training_data_do_not_alert(bundle):
    sample = load_reviews()["text"].sample(300, random_state=0).tolist()
    assert check(sample, bundle)["status"] == "stable"


@pytest.mark.model
def test_texts_about_something_else_alert(bundle):
    report = check(OFF_TOPIC, bundle)
    assert report["status"] == "alert"
    assert report["psi"]["similarity_to_training"] > 0.25


def test_live_drift_waits_for_enough_reviews_and_stores_no_text():
    profile = {
        "centre": np.array([1.0, 0.0]),
        "features": {
            name: {"edges": [0.5], "shares": [0.5, 0.5]}
            for name in [
                "words",
                "has_negation",
                "similarity_to_training",
                "positive_probability",
            ]
        },
    }
    live = LiveDrift(profile, window=5, minimum=3)
    for _ in range(2):
        live.add("not good", np.array([1.0, 0.0]), 0.1)
    assert live.values() == {}
    for _ in range(10):
        live.add("not good", np.array([1.0, 0.0]), 0.1)
    assert live.values()["has_negation"] > 0.25
    assert len(live.recent) == 5
    assert all(isinstance(value, float) for row in live.recent for value in row)
