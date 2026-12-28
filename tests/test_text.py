import subprocess
import sys

import pytest

from restaurant_sentiment.text import clean, has_negation


def test_removing_stop_words_makes_opposite_reviews_identical():
    assert clean("The crust is not good.") == clean("The crust is good.") == "crust good"


def test_negations_can_be_kept():
    assert clean("The crust is not good.", keep_negations=True) == "crust not good"


@pytest.mark.parametrize(
    "text", ["Not tasty", "I won't be back", "I wont be back", "Never again", "no flavor", "can’t"]
)
def test_negation_is_found(text):
    assert has_negation(text)


@pytest.mark.parametrize(
    "text", ["Great restaurant", "I want more", "Went twice", "A notable place"]
)
def test_words_that_only_look_like_negation(text):
    assert not has_negation(text)


@pytest.mark.parametrize("module", ["api", "predict", "gate", "drift"])
def test_the_released_image_needs_no_training_libraries(module):
    """The image leaves out pandas, matplotlib and nltk."""
    code = (
        "import sys; sys.modules.update(dict.fromkeys(['pandas', 'matplotlib', 'nltk']));"
        f"import restaurant_sentiment.{module}"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
