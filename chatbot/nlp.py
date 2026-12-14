"""Lightweight NLP preprocessing and hybrid TF-IDF vectorization using NumPy."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

import numpy as np

STOP_WORDS = frozenset({
    "a", "an", "the", "is", "are", "am", "was", "were", "be", "been",
    "to", "of", "in", "on", "at", "for", "with", "and", "or", "by",
    "it", "this", "that", "i", "me", "my", "we", "our", "you", "your",
    "do", "does", "did", "can", "could", "would", "will", "please",
})

_PUNCT_RE = re.compile(r"[^a-z0-9\s-]")
_SPACE_RE = re.compile(r"\s+")


def light_stem(word: str) -> str:
    """Apply conservative suffix normalization for commercial English queries."""
    if len(word) <= 3:
        return word
    for suffix in ("ingly", "edly", "iness", "ation", "ment", "ness", "ing", "ies", "ied", "ers", "es", "ed", "ly", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            if suffix in ("ies", "ied"):
                return word[: -len(suffix)] + "y"
            return word[: -len(suffix)]
    return word


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, and normalize whitespace."""
    cleaned = _PUNCT_RE.sub(" ", text.lower())
    return _SPACE_RE.sub(" ", cleaned).strip()


def tokenize(text: str, remove_stopwords: bool = False) -> list[str]:
    """Tokenize and stem text into normalized tokens."""
    norm = normalize_text(text)
    if not norm:
        return []
    tokens = []
    for raw in norm.split():
        if remove_stopwords and raw in STOP_WORDS:
            continue
        tokens.append(light_stem(raw))
    return tokens


def extract_features(text: str) -> list[str]:
    """Extract word unigrams, word bigrams, and character trigrams for typo resilience."""
    norm = normalize_text(text)
    if not norm:
        return []

    raw_words = norm.split()
    stemmed = [light_stem(w) for w in raw_words]
    filtered = [light_stem(w) for w in raw_words if w not in STOP_WORDS] or stemmed

    features: list[str] = []
    # Unigrams (weighted by appearing both stemmed and raw when different)
    for tok in filtered:
        features.append(f"w:{tok}")

    # Word bigrams preserve commercial phrase intent (e.g., "track order", "free shipping")
    for i in range(len(stemmed) - 1):
        features.append(f"bg:{stemmed[i]}_{stemmed[i + 1]}")

    # Character 3-grams give natural resilience against typos like "shpping" or "refnd"
    padded = f"^{norm}$"
    if len(padded) >= 3:
        for i in range(len(padded) - 2):
            gram = padded[i : i + 3]
            if " " not in gram:
                features.append(f"c3:{gram}")

    return features


class HybridTfidfVectorizer:
    """Serializable TF-IDF vectorizer over word n-grams and character trigrams."""

    def __init__(self, vocabulary: dict[str, int] | None = None, idf: list[float] | None = None):
        self.vocabulary: dict[str, int] = vocabulary or {}
        self.idf: np.ndarray = np.array(idf, dtype=np.float64) if idf is not None else np.array([], dtype=np.float64)

    def fit(self, documents: Iterable[str]) -> "HybridTfidfVectorizer":
        docs_features = [extract_features(doc) for doc in documents]
        num_docs = len(docs_features)
        df: Counter[str] = Counter()
        for feats in docs_features:
            df.update(set(feats))

        sorted_terms = sorted(df.keys())
        self.vocabulary = {term: idx for idx, term in enumerate(sorted_terms)}
        idf_vals = [math.log((1.0 + num_docs) / (1.0 + df[term])) + 1.0 for term in sorted_terms]
        self.idf = np.array(idf_vals, dtype=np.float64)
        return self

    def transform(self, documents: Iterable[str]) -> np.ndarray:
        if not self.vocabulary:
            raise ValueError("Vectorizer must be fitted before calling transform().")

        docs = list(documents)
        matrix = np.zeros((len(docs), len(self.vocabulary)), dtype=np.float64)

        for row_idx, doc in enumerate(docs):
            feats = extract_features(doc)
            if not feats:
                continue
            counts = Counter(feats)
            for term, cnt in counts.items():
                col_idx = self.vocabulary.get(term)
                if col_idx is not None:
                    # Sublinear TF scaling * IDF
                    tf = 1.0 + math.log(cnt)
                    matrix[row_idx, col_idx] = tf * self.idf[col_idx]

            norm = np.linalg.norm(matrix[row_idx])
            if norm > 0.0:
                matrix[row_idx] /= norm

        return matrix

    def to_dict(self) -> dict:
        return {
            "vocabulary": self.vocabulary,
            "idf": self.idf.tolist(),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "HybridTfidfVectorizer":
        return cls(vocabulary=payload["vocabulary"], idf=payload["idf"])
