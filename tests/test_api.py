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


def compare(client, text):
    response = client.post("/compare", json={"text": text})
    assert response.status_code == 200
    return response.json()


def test_only_the_rebuild_notices_not(client):
    plain, negated = (
        compare(client, "The crust is good."),
        compare(client, "The crust is not good."),
    )
    assert plain["old"]["probability"] == negated["old"]["probability"]
    assert plain["new"]["sentiment"] == "positive"
    assert negated["new"]["sentiment"] == "negative"


def test_words_show_what_was_deleted_and_what_mattered(client):
    result = compare(client, "The crust is not good.")
    assert [w["word"] for w in result["old"]["words"] if w["kept"]] == ["crust", "good."]
    assert result["old"]["reads"] == "crust good"
    strongest = max(result["new"]["words"], key=lambda w: abs(w["push"]))
    assert strongest["word"] == "not"


@pytest.mark.parametrize("text", ["Great!", "!!!", "the", "🌮", "Ünïcode wörds – and dashes"])
def test_unusual_text_gets_an_answer(client, text):
    result = compare(client, text)
    assert len(result["old"]["words"]) == len(result["new"]["words"]) == len(text.split())


def test_long_text_skips_the_word_influence(client):
    result = compare(client, "good " * 50)
    assert all(w["push"] == 0 for w in result["new"]["words"])


@pytest.mark.parametrize("text", ["", "   ", "a" * 301])
def test_empty_and_very_long_text_is_rejected(client, text):
    assert client.post("/compare", json={"text": text}).status_code == 422


def test_page_health_and_metrics(client):
    assert "Can it read" in client.get("/").text
    assert client.get("/static/demo.js").status_code == 200
    assert client.get("/health").json()["metrics"]["reviews"] == 995
    compare(client, "Lovely soup")
    assert "reviews_scored_total" in client.get("/metrics").text
