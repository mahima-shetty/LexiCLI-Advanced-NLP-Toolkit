"""Classical NLP module.

Classes
-------
NLPTask        — abstract base class
Classifier     — sklearn text classification (SVM / Naive Bayes / Logistic)
Summarizer     — extractive summarization (TextRank)
TopicModeler   — LDA topic modeling (sklearn)
NER            — Named Entity Recognition (spaCy / NLTK)

Full implementations land in Phase 4.
"""

from __future__ import annotations

import abc
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from lexicli.utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class NLPTask(abc.ABC):
    """Abstract base class for all classical NLP tasks."""

    @abc.abstractmethod
    def train(self, texts: List[str], labels: Optional[List] = None) -> Dict[str, Any]:
        """Fit the model on *texts* (and *labels* if supervised)."""

    @abc.abstractmethod
    def predict(self, texts: List[str]) -> List:
        """Run inference on *texts* and return predictions."""

    @abc.abstractmethod
    def save(self, path: Union[str, Path]) -> None:
        """Persist the fitted model to *path*."""

    @classmethod
    @abc.abstractmethod
    def load(cls, path: Union[str, Path]) -> "NLPTask":
        """Load a fitted model from *path*."""


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

class Classifier(NLPTask):
    """sklearn-backed text classifier.

    Parameters
    ----------
    model_type:
        One of ``"svm"``, ``"naive_bayes"``, or ``"logistic"``.
    """

    _MODEL_TYPES = {"svm", "naive_bayes", "logistic"}

    def __init__(self, model_type: str = "logistic") -> None:
        if model_type not in self._MODEL_TYPES:
            raise ValueError(f"model_type must be one of {self._MODEL_TYPES}")
        self.model_type = model_type
        self._pipeline = None

    def train(self, texts: List[str], labels: Optional[List] = None) -> Dict[str, Any]:
        """Train classifier and return evaluation metrics."""
        if labels is None:
            raise ValueError("Classifier.train() requires labels.")

        try:
            from sklearn.pipeline import Pipeline
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.svm import LinearSVC
            from sklearn.naive_bayes import MultinomialNB
            from sklearn.linear_model import LogisticRegression
            from sklearn.model_selection import train_test_split
            from sklearn.metrics import accuracy_score, classification_report
        except ImportError as exc:
            raise ImportError("scikit-learn is required. Install with: pip install scikit-learn") from exc

        estimator = {
            "svm": LinearSVC(max_iter=2000),
            "naive_bayes": MultinomialNB(),
            "logistic": LogisticRegression(max_iter=1000),
        }[self.model_type]

        self._pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=50_000)),
            ("clf", estimator),
        ])

        X_train, X_test, y_train, y_test = train_test_split(
            texts, labels, test_size=0.2, random_state=42
        )
        self._pipeline.fit(X_train, y_train)
        preds = self._pipeline.predict(X_test)
        metrics: Dict[str, Any] = {
            "accuracy": accuracy_score(y_test, preds),
            "report": classification_report(y_test, preds),
        }
        logger.info(f"Classifier ({self.model_type}) accuracy={metrics['accuracy']:.4f}")
        return metrics

    def predict(self, texts: List[str]) -> List:
        if self._pipeline is None:
            raise RuntimeError("Model not trained. Call train() or load() first.")
        return self._pipeline.predict(texts).tolist()

    def save(self, path: Union[str, Path]) -> None:
        import joblib
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model_type": self.model_type, "pipeline": self._pipeline}, path)
        logger.info(f"Classifier saved to '{path}'")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Classifier":
        import joblib
        data = joblib.load(path)
        instance = cls(model_type=data["model_type"])
        instance._pipeline = data["pipeline"]
        logger.info(f"Classifier loaded from '{path}'")
        return instance


# ---------------------------------------------------------------------------
# Summarizer
# ---------------------------------------------------------------------------

class Summarizer(NLPTask):
    """Extractive summarization using a basic TextRank-like approach.

    Full TextRank (graph-based) implementation in Phase 4.

    Parameters
    ----------
    ratio:
        Fraction of sentences to keep (0 < ratio ≤ 1).
    """

    def __init__(self, ratio: float = 0.2) -> None:
        if not (0 < ratio <= 1):
            raise ValueError("ratio must be in (0, 1]")
        self.ratio = ratio

    def summarize(self, text: str) -> str:
        """Return an extractive summary of *text*."""
        import re
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        n_keep = max(1, round(len(sentences) * self.ratio))
        # Phase 1 stub: keep first n sentences (TextRank in Phase 4)
        return " ".join(sentences[:n_keep])

    def train(self, texts: List[str], labels: Optional[List] = None) -> Dict[str, Any]:
        return {}

    def predict(self, texts: List[str]) -> List[str]:
        return [self.summarize(t) for t in texts]

    def save(self, path: Union[str, Path]) -> None:
        import joblib
        joblib.dump({"ratio": self.ratio}, path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Summarizer":
        import joblib
        data = joblib.load(path)
        return cls(ratio=data["ratio"])


# ---------------------------------------------------------------------------
# TopicModeler
# ---------------------------------------------------------------------------

class TopicModeler(NLPTask):
    """LDA topic modeling via sklearn.

    Full implementation in Phase 4.

    Parameters
    ----------
    n_topics:
        Number of topics to discover.
    """

    def __init__(self, n_topics: int = 5, max_iter: int = 20) -> None:
        self.n_topics = n_topics
        self.max_iter = max_iter
        self._lda = None
        self._vectorizer = None

    def fit(self, texts: List[str]) -> List[List[str]]:
        """Fit LDA and return the top words per topic."""
        try:
            from sklearn.decomposition import LatentDirichletAllocation
            from sklearn.feature_extraction.text import CountVectorizer
        except ImportError as exc:
            raise ImportError("scikit-learn is required.") from exc

        self._vectorizer = CountVectorizer(max_features=10_000, stop_words="english")
        dtm = self._vectorizer.fit_transform(texts)
        self._lda = LatentDirichletAllocation(
            n_components=self.n_topics,
            max_iter=self.max_iter,
            random_state=42,
        )
        self._lda.fit(dtm)
        feature_names = self._vectorizer.get_feature_names_out()
        topics = []
        for comp in self._lda.components_:
            top_idx = comp.argsort()[::-1][:20]
            topics.append([feature_names[i] for i in top_idx])
        return topics

    def train(self, texts: List[str], labels: Optional[List] = None) -> Dict[str, Any]:
        topics = self.fit(texts)
        return {"topics": topics}

    def predict(self, texts: List[str]) -> List:
        if self._lda is None or self._vectorizer is None:
            raise RuntimeError("Model not fitted. Call fit() or train() first.")
        dtm = self._vectorizer.transform(texts)
        return self._lda.transform(dtm).tolist()

    def save(self, path: Union[str, Path]) -> None:
        import joblib
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "n_topics": self.n_topics,
            "lda": self._lda,
            "vectorizer": self._vectorizer,
        }, path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "TopicModeler":
        import joblib
        data = joblib.load(path)
        instance = cls(n_topics=data["n_topics"])
        instance._lda = data["lda"]
        instance._vectorizer = data["vectorizer"]
        return instance


# ---------------------------------------------------------------------------
# NER
# ---------------------------------------------------------------------------

class NER(NLPTask):
    """Named Entity Recognition using spaCy or NLTK.

    Full implementation in Phase 4.

    Parameters
    ----------
    backend:
        ``"spacy"`` or ``"nltk"``.
    model:
        spaCy model name (only used for the spaCy backend).
    """

    def __init__(self, backend: str = "spacy", model: str = "en_core_web_sm") -> None:
        if backend not in {"spacy", "nltk"}:
            raise ValueError("backend must be 'spacy' or 'nltk'")
        self.backend = backend
        self.model = model
        self._nlp = None

    def extract(self, text: str) -> List[Dict[str, str]]:
        """Extract named entities from *text*.

        Returns
        -------
        list[dict]
            Each dict has keys ``"text"`` and ``"label"``.
        """
        if self.backend == "spacy":
            return self._extract_spacy(text)
        return self._extract_nltk(text)

    def _extract_spacy(self, text: str) -> List[Dict[str, str]]:
        if self._nlp is None:
            try:
                import spacy
                try:
                    self._nlp = spacy.load(self.model)
                except OSError:
                    raise OSError(
                        f"spaCy model '{self.model}' not found. "
                        f"Install with: python -m spacy download {self.model}"
                    )
            except ImportError as exc:
                raise ImportError("spacy is required. Install with: pip install spacy") from exc
        doc = self._nlp(text)
        return [{"text": ent.text, "label": ent.label_} for ent in doc.ents]

    def _extract_nltk(self, text: str) -> List[Dict[str, str]]:
        try:
            import nltk
            for resource in ("punkt", "averaged_perceptron_tagger", "maxent_ne_chunker", "words"):
                try:
                    nltk.data.find(f"tokenizers/{resource}")
                except LookupError:
                    nltk.download(resource, quiet=True)
            tokens = nltk.word_tokenize(text)
            tagged = nltk.pos_tag(tokens)
            chunked = nltk.ne_chunk(tagged, binary=False)
            entities = []
            for subtree in chunked:
                if hasattr(subtree, "label"):
                    entity_text = " ".join(w for w, _ in subtree.leaves())
                    entities.append({"text": entity_text, "label": subtree.label()})
            return entities
        except ImportError as exc:
            raise ImportError("nltk is required. Install with: pip install nltk") from exc

    # NER doesn't support supervised training via this interface —
    # delegate to Phase 4 for fine-tuning.

    def train(self, texts: List[str], labels: Optional[List] = None) -> Dict[str, Any]:
        raise NotImplementedError("NER fine-tuning is implemented in Phase 4.")

    def predict(self, texts: List[str]) -> List:
        return [self.extract(t) for t in texts]

    def save(self, path: Union[str, Path]) -> None:
        import joblib
        joblib.dump({"backend": self.backend, "model": self.model}, path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "NER":
        import joblib
        data = joblib.load(path)
        return cls(backend=data["backend"], model=data["model"])
