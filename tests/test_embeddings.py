import numpy as np
import pytest

from restaurant_sentiment.embeddings import SentenceEmbedder, embed


def test_known_vectors_are_used_without_the_encoder():
    known = {"a": np.array([1.0, 0.0]), "b": np.array([0.0, 1.0])}
    assert SentenceEmbedder(known).transform(["b", "a"]).tolist() == [[0, 1], [1, 0]]


@pytest.mark.model
def test_embeddings_are_unit_length_and_reflect_meaning():
    food, meal, car = embed(["The food was great", "What a lovely meal", "The car needs new tyres"])
    assert np.linalg.norm(food) == pytest.approx(1, abs=1e-5)
    assert food @ meal > food @ car


@pytest.mark.model
def test_padding_does_not_change_a_vector():
    alone = embed(["Good soup"])[0]
    padded = embed(["Good soup", "a much longer review " * 10])[0]
    assert np.allclose(alone, padded, atol=1e-4)


@pytest.mark.model
def test_command_line_flips_with_negation(bundle, monkeypatch, capsys):
    from restaurant_sentiment import predict

    monkeypatch.setattr(predict, "load_model", lambda: bundle["model"])
    predict.main(["The food was great.", "The food was not great."])
    first, second = capsys.readouterr().out.splitlines()
    assert first.startswith("positive")
    assert second.startswith("negative")


@pytest.mark.model
def test_saved_model_does_not_hold_the_reviews(bundle):
    assert bundle["model"]["embed"].known is None
