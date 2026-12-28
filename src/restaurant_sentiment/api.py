"""Demo page and prediction API. Start it with ``uvicorn restaurant_sentiment.api:app``."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import joblib
from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, StringConstraints

from .drift import LiveDrift
from .explain import new_words, old_words

STATIC = Path(__file__).parent / "static"

SCORED = Counter("reviews_scored", "Reviews scored", ["sentiment"])
DISAGREED = Counter("reviews_recipes_disagreed", "Reviews where the two recipes disagree")
PROBABILITY = Histogram(
    "reviews_positive_probability",
    "Predicted chance of positive, to spot a shift in live scores",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)
LATENCY = Histogram("reviews_compare_seconds", "Time to score and explain one review")
DRIFT = Gauge("reviews_drift_psi", "PSI of recent reviews against training", ["feature"])


class Review(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]

    model_config = {"json_schema_extra": {"example": {"text": "The tacos were not great."}}}


class Word(BaseModel):
    word: str
    push: float
    """How much the word moves the answer: above 0 towards positive, below 0 towards negative."""


class OldWord(Word):
    kept: bool
    known: bool


class Answer(BaseModel):
    sentiment: str
    probability: float
    """Chance of positive."""


class OldAnswer(Answer):
    reads: str
    words: list[OldWord]


class NewAnswer(Answer):
    words: list[Word]


class Comparison(BaseModel):
    text: str
    old: OldAnswer
    new: NewAnswer


def sentiment(probability: float) -> str:
    return "positive" if probability >= 0.5 else "negative"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.bundle = joblib.load(os.environ.get("MODEL_PATH", "artifacts/model.joblib"))
    app.state.drift = LiveDrift(app.state.bundle["profile"])
    compare(app, "Load the encoder before the first visitor.")
    yield


def compare(app: FastAPI, text: str) -> tuple[Comparison, object]:
    bundle = app.state.bundle
    words = text.split()
    old_chance = float(bundle["old"].predict_proba([text])[0, 1])
    explained = old_words(bundle["old"], words)
    chance, vector, new_explained = new_words(bundle["new"], words)
    return Comparison(
        text=text,
        old={
            "sentiment": sentiment(old_chance),
            "probability": old_chance,
            "reads": bundle["old"]["clean"].transform([text])[0],
            "words": explained,
        },
        new={"sentiment": sentiment(chance), "probability": chance, "words": new_explained},
    ), vector


app = FastAPI(
    title="Restaurant review sentiment",
    description="Compares a 2022 text model with its rebuild. "
    "[Code and evaluation](https://github.com/cerenkasap/restaurant_review_analysis)",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health(request: Request) -> dict:
    return {
        "status": "ok",
        "version": os.environ.get("MODEL_VERSION", "local"),
        "metrics": request.app.state.bundle["metrics"],
    }


@app.get("/metrics")
def metrics(request: Request) -> Response:
    """Live metrics in the Prometheus format."""
    for feature, value in request.app.state.drift.values().items():
        DRIFT.labels(feature).set(value)
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/compare")
@LATENCY.time()
def compare_recipes(review: Review, request: Request) -> Comparison:
    """Score one review with both recipes. The text is not stored or logged."""
    result, vector = compare(request.app, review.text)
    SCORED.labels(result.new.sentiment).inc()
    PROBABILITY.observe(result.new.probability)
    if result.old.sentiment != result.new.sentiment:
        DISAGREED.inc()
    request.app.state.drift.add(review.text, vector, result.new.probability)
    return result
