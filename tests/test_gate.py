import copy

import pytest

from restaurant_sentiment.gate import failures
from restaurant_sentiment.models import BASELINE, FINAL

GOOD = {
    "recipes": {
        BASELINE: {"accuracy": 0.82, "accuracy_with_negation": 0.79},
        FINAL: {
            "accuracy": 0.90,
            "accuracy_with_negation": 0.86,
            "negation_pairs": {"pairs": 48, "both_right": 42},
        },
    }
}


def changed(**values):
    metrics = copy.deepcopy(GOOD)
    pairs = values.pop("both_right", 42)
    metrics["recipes"][FINAL].update(values)
    metrics["recipes"][FINAL]["negation_pairs"]["both_right"] = pairs
    return metrics


def test_gate_passes_a_first_or_equal_model():
    assert failures(GOOD, None) == []
    assert failures(GOOD, GOOD) == []
    assert failures(changed(accuracy=0.89), GOOD) == []


@pytest.mark.parametrize(
    ("candidate", "released", "reason"),
    [
        (changed(accuracy=0.85), None, "below the minimum"),
        (changed(both_right=20), None, "negation pairs"),
        (changed(accuracy_with_negation=0.75), None, "than by counting words"),
        (changed(accuracy=0.88), GOOD, "accuracy fell"),
        (changed(accuracy_with_negation=0.80), GOOD, "with a negation fell"),
    ],
)
def test_gate_blocks_a_worse_model(candidate, released, reason):
    problems = failures(candidate, released)
    assert len(problems) == 1
    assert reason in problems[0]
