"""Demo page and prediction API. Start it with ``uvicorn restaurant_sentiment.api:app``."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import joblib
import numpy as np
from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, StringConstraints

from .drift import LiveDrift
from .explain import explain

STATIC = Path(__file__).parent / "static"

SCORED = Counter("reviews_scored", "Reviews scored", ["sentiment"])
PROBABILITY = Histogram(
    "reviews_positive_probability",
    "Predicted chance of positive, to spot a shift in live scores",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)
LATENCY = Histogram("reviews_predict_seconds", "Time to score and explain one review")
DRIFT = Gauge("reviews_drift_psi", "PSI of recent reviews against training", ["feature"])


class Review(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]

    model_config = {"json_schema_extra": {"example": {"text": "The tacos were not great."}}}


class Word(BaseModel):
    word: str
    push: float
    """How much the word moves the answer: above 0 towards positive, below 0 towards negative."""


class Prediction(BaseModel):
    text: str
    sentiment: str
    probability: float
    """Chance of positive."""
    words: list[Word]


def sentiment(probability: float) -> str:
    return "positive" if probability >= 0.5 else "negative"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.bundle = joblib.load(os.environ.get("MODEL_PATH", "artifacts/model.joblib"))
    app.state.drift = LiveDrift(app.state.bundle["profile"])
    score(app, "Load the encoder before the first visitor.")
    yield


def score(app: FastAPI, text: str) -> tuple[Prediction, np.ndarray]:
    words = text.split()
    chance, vector, pushes = explain(app.state.bundle["model"], words)
    prediction = Prediction(
        text=text,
        sentiment=sentiment(chance),
        probability=chance,
        words=[{"word": w, "push": p} for w, p in zip(words, pushes, strict=True)],
    )
    return prediction, vector


app = FastAPI(
    title="Restaurant review sentiment",
    description="Tells whether a short restaurant review is positive or negative. "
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


@app.post("/predict")
@LATENCY.time()
def predict(review: Review, request: Request) -> Prediction:
    """Score one review and show which words mattered. The text is not stored or logged."""
    prediction, vector = score(request.app, review.text)
    SCORED.labels(prediction.sentiment).inc()
    PROBABILITY.observe(prediction.probability)
    request.app.state.drift.add(review.text, vector, prediction.probability)
    return prediction
