"""Vectorization module — Bag-of-Words and TF-IDF via scikit-learn.

Full implementation in Phase 2.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Union

from lexicli.utils import get_logger

logger = get_logger(__name__)


class Vectorizer:
    """Fit and transform text documents into numeric matrices.

    Parameters
    ----------
    method:
        ``"bow"`` for Bag-of-Words (``CountVectorizer``) or
        ``"tfidf"`` for TF-IDF (``TfidfVectorizer``).
    max_features:
        Maximum vocabulary size (``None`` = unlimited).
    """

    def __init__(
        self,
        method: str = "tfidf",
        max_features: Optional[int] = None,
        **kwargs,
    ) -> None:
        if method not in {"bow", "tfidf"}:
            raise ValueError(f"method must be 'bow' or 'tfidf', got '{method}'")
        self.method = method
        self.max_features = max_features
        self._extra_kwargs = kwargs
        self._vectorizer = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, texts: List[str]):
        """Fit the vectorizer on *texts*."""
        vec = self._build_vectorizer()
        vec.fit(texts)
        self._vectorizer = vec
        logger.debug(f"Fitted {self.method.upper()} vectorizer on {len(texts)} docs | vocab={len(vec.vocabulary_)}")
        return self

    def transform(self, texts: List[str]):
        """Transform *texts* using the already-fitted vectorizer."""
        if self._vectorizer is None:
            raise RuntimeError("Vectorizer has not been fitted yet. Call fit() first.")
        return self._vectorizer.transform(texts)

    def fit_transform(self, texts: List[str]):
        """Fit on *texts*, then return the transformed matrix."""
        self.fit(texts)
        return self.transform(texts)

    def save(self, path: Union[str, Path]) -> None:
        """Persist the fitted vectorizer to disk using joblib."""
        import joblib
        if self._vectorizer is None:
            raise RuntimeError("Cannot save an unfitted vectorizer.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"method": self.method, "vectorizer": self._vectorizer}, path)
        logger.info(f"Vectorizer saved to '{path}'")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Vectorizer":
        """Load a fitted vectorizer from disk."""
        import joblib
        data = joblib.load(path)
        instance = cls(method=data["method"])
        instance._vectorizer = data["vectorizer"]
        logger.info(f"Vectorizer loaded from '{path}'")
        return instance

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_vectorizer(self):
        try:
            from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
        except ImportError as exc:
            raise ImportError(
                "scikit-learn is required for vectorization. "
                "Install with: pip install scikit-learn"
            ) from exc

        kw = {"max_features": self.max_features, **self._extra_kwargs}
        if self.method == "bow":
            return CountVectorizer(**kw)
        return TfidfVectorizer(**kw)
