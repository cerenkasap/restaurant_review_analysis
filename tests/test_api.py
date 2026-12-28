import joblib
import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def client(bundle, tmp_path_factory):
    from restaurant_sentiment.api import app

    path = tmp_path_factory.mktemp("model") / "model.joblib"
    joblib.dump(bundle, path)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MODEL_PATH", str(path))
        with TestClient(app) as test_client:
            yield test_client


def predict(client, text):
    response = client.post("/predict", json={"text": text})
    assert response.status_code == 200
    return response.json()


def test_not_flips_the_answer(client):
    assert predict(client, "The crust is good.")["sentiment"] == "positive"
    assert predict(client, "The crust is not good.")["sentiment"] == "negative"


def test_the_word_that_matters_most_stands_out(client):
    words = predict(client, "The crust is not good.")["words"]
    assert max(words, key=lambda w: abs(w["push"]))["word"] == "not"


@pytest.mark.parametrize("text", ["Great!", "!!!", "the", "🌮", "Ünïcode wörds – and dashes"])
def test_unusual_text_gets_an_answer(client, text):
    result = predict(client, text)
    assert [w["word"] for w in result["words"]] == text.split()


def test_long_text_skips_the_word_influence(client):
    result = predict(client, "good " * 50)
    assert all(w["push"] == 0 for w in result["words"])


@pytest.mark.parametrize("text", ["", "   ", "a" * 301])
def test_empty_and_very_long_text_is_rejected(client, text):
    assert client.post("/predict", json={"text": text}).status_code == 422


def test_page_health_and_metrics(client):
    assert "Good meal or bad meal?" in client.get("/").text
    assert client.get("/static/demo.js").status_code == 200
    assert client.get("/health").json()["metrics"]["reviews"] == 995
    predict(client, "Lovely soup")
    assert "reviews_scored_total" in client.get("/metrics").text
