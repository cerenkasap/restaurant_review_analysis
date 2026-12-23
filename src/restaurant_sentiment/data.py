"""Load the reviews and remove repeated ones."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "Restaurant_Reviews.tsv"


def normalise(text: pd.Series) -> pd.Series:
    """Key used to spot repeats: lower case, letters and digits only."""
    return text.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()


def load_reviews(path: Path = DATA_PATH) -> pd.DataFrame:
    """Return unique reviews with columns ``text`` and ``label`` (1 = positive).

    A review that appears twice could sit in both the training and the test fold,
    so only its first copy is kept.
    """
    raw = pd.read_csv(path, sep="\t").rename(columns={"Review": "text", "Liked": "label"})
    return raw[~normalise(raw["text"]).duplicated()].reset_index(drop=True)
