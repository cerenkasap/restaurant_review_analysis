"""Negation detection, and the standard text cleaning that the evaluation compares."""

from __future__ import annotations

import re
import string
from functools import cache

NEGATIONS = frozenset({"not", "no", "nor"})
_NEGATION_PATTERN = re.compile(r"\b(?:not|no|never|nor|cannot|\w+n['’]?t)\b", re.IGNORECASE)
_NT_LOOKALIKES = re.compile(r"^\w+nt$", re.IGNORECASE)
_NT_WORDS = frozenset(
    "dont didnt wont wasnt isnt cant couldnt wouldnt arent werent doesnt hasnt havent hadnt "
    "shouldnt aint".split()
)
_PUNCTUATION = str.maketrans("", "", string.punctuation)


def has_negation(text: str) -> bool:
    """True if the text has an explicit negation such as "not", "never" or "didn't"."""
    for word in _NEGATION_PATTERN.findall(text):
        # "restaurant" and "want" end in "nt" too; only accept known forms without apostrophe.
        if not _NT_LOOKALIKES.match(word) or word.lower() in _NT_WORDS:
            return True
    return False


def _is_installed(name: str) -> bool:
    """NLTK keeps a corpus as a folder or as a zip file, depending on how it was installed."""
    import nltk

    for path in (f"corpora/{name}", f"corpora/{name}.zip"):
        try:
            nltk.data.find(path)
            return True
        except LookupError:
            pass
    return False


@cache
def _nltk_resources():
    import nltk  # only the evaluation needs it, so the released image leaves it out

    for name in ("stopwords", "wordnet"):
        if not _is_installed(name):
            nltk.download(name, quiet=True)
    stopwords = frozenset(nltk.corpus.stopwords.words("english"))
    return stopwords, nltk.WordNetLemmatizer()


@cache
def clean(text: str, keep_negations: bool = False) -> str:
    """Apply the usual cleaning: drop punctuation and stop words, lower case, lemmas.

    NLTK's stop word list contains "not", "no" and "nor". ``keep_negations=True``
    leaves those three in and changes nothing else.
    """
    stopwords, lemmatizer = _nltk_resources()
    if keep_negations:
        stopwords = stopwords - NEGATIONS
    tokens = re.split(r"\W+", text.translate(_PUNCTUATION).lower())
    return " ".join(lemmatizer.lemmatize(t) for t in tokens if t and t not in stopwords)


def remove_stop_words(texts) -> list[str]:
    return [clean(t) for t in texts]


def remove_stop_words_keep_negations(texts) -> list[str]:
    return [clean(t, keep_negations=True) for t in texts]
