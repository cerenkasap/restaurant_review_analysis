"""Sentence embeddings from all-MiniLM-L6-v2, run locally with ONNX Runtime."""

from __future__ import annotations

import hashlib
import os
import tarfile
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

# The ONNX export that Chroma publishes and uses as its default embedding model.
MODEL_URL = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
MODEL_SHA256 = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3"
MAX_TOKENS = 256


def cache_dir() -> Path:
    default = Path.home() / ".cache" / "restaurant-sentiment"
    return Path(os.environ.get("RESTAURANT_SENTIMENT_CACHE", default))


def download_model() -> Path:
    """Download the encoder once, check its hash, and return its folder."""
    folder = cache_dir() / "onnx"
    if (folder / "model.onnx").exists():
        return folder
    cache_dir().mkdir(parents=True, exist_ok=True)
    archive = cache_dir() / "onnx.tar.gz"
    urllib.request.urlretrieve(MODEL_URL, archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != MODEL_SHA256:
        archive.unlink()
        raise RuntimeError(f"Unexpected hash for {MODEL_URL}: {digest}")
    with tarfile.open(archive) as tar:
        tar.extractall(cache_dir(), filter="data")
    archive.unlink()
    return folder


@lru_cache(maxsize=1)
def _load():
    import onnxruntime
    from tokenizers import Tokenizer

    folder = download_model()
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_truncation(MAX_TOKENS)
    tokenizer.enable_padding()
    onnxruntime.disable_telemetry_events()
    options = onnxruntime.SessionOptions()
    options.enable_cpu_mem_arena = False
    # 0 lets the runtime use every core. The API sets 1, because it gets half a core.
    options.intra_op_num_threads = int(os.environ.get("RESTAURANT_SENTIMENT_THREADS", 0))
    session = onnxruntime.InferenceSession(
        str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"]
    )
    return tokenizer, session


def embed(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Return one unit-length vector per text (mean of the token vectors)."""
    tokenizer, session = _load()
    batches = []
    for start in range(0, len(texts), batch_size):
        encoded = tokenizer.encode_batch(texts[start : start + batch_size])
        ids = np.array([e.ids for e in encoded], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
        hidden = session.run(
            None,
            {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)},
        )[0]
        weights = mask[..., None]
        batches.append((hidden * weights).sum(axis=1) / weights.sum(axis=1))
    vectors = np.concatenate(batches)
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)


class SentenceEmbedder(TransformerMixin, BaseEstimator):
    """Scikit-learn step that maps texts to embeddings.

    The encoder is frozen, so nothing is learned in ``fit``. ``known`` holds vectors
    that are already computed, which saves re-encoding during cross-validation.
    """

    def __init__(self, known: dict[str, np.ndarray] | None = None):
        self.known = known

    def fit(self, X, y=None):
        return self

    def __sklearn_is_fitted__(self):
        return True

    def transform(self, X):
        texts = list(X)
        known = self.known or {}
        missing = [t for t in dict.fromkeys(texts) if t not in known]
        fresh = dict(zip(missing, embed(missing), strict=True)) if missing else {}
        return np.stack([known[t] if t in known else fresh[t] for t in texts])
