# Train in the first stage, so the image always holds a model built from the code beside it.
# It runs on the build machine; only the small API stage is built for each platform.
FROM --platform=$BUILDPLATFORM python:3.12-slim AS train
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv
WORKDIR /app
ENV RESTAURANT_SENTIMENT_CACHE=/app/encoder NLTK_DATA=/app/nltk_data
COPY pyproject.toml uv.lock README.md ./
COPY src src
RUN uv sync --locked --no-dev --extra train
# The encoder and the word lists go into the image, so the API downloads nothing when it starts.
RUN mkdir -p "$NLTK_DATA" && uv run --no-sync python -c "\
from restaurant_sentiment import embeddings, text; \
embeddings.download_model(); text.clean('ready')"
COPY data data
RUN uv run --no-sync python -m restaurant_sentiment.train

FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src src
RUN uv sync --locked --no-dev --extra api
COPY --from=train /app/encoder encoder
COPY --from=train /app/nltk_data nltk_data
COPY --from=train /app/artifacts artifacts
RUN useradd --create-home app
USER app
ARG MODEL_VERSION=local
ENV MODEL_VERSION=$MODEL_VERSION RESTAURANT_SENTIMENT_CACHE=/app/encoder \
    NLTK_DATA=/app/nltk_data RESTAURANT_SENTIMENT_THREADS=1
EXPOSE 8000
CMD [".venv/bin/uvicorn", "restaurant_sentiment.api:app", "--host", "0.0.0.0", "--port", "8000"]
