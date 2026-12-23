import pytest

from restaurant_sentiment.text import clean, has_negation


def test_2022_cleaning_makes_opposite_reviews_identical():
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
