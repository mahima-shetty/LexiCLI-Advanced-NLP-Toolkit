"""Text preprocessing module — Preprocessor class."""

from __future__ import annotations

import re
import string
from typing import List, Optional

from lexicli.utils import get_logger

logger = get_logger(__name__)

_SUPPORTED_STEPS = {"clean", "tokenize", "stem", "lemmatize"}

# Steps that return a list of tokens rather than a string.
_TOKENIZING_STEPS = {"tokenize"}


class Preprocessor:
    """Pipeline-style text preprocessor.

    Parameters
    ----------
    language:
        NLTK/spaCy language code (default ``"english"``).
    lowercase:
        Convert text to lowercase during cleaning (default ``True``).
    remove_stopwords:
        Strip stop-words during the clean step (default ``True``).
    use_nltk_tokenizer:
        When ``True`` (default) use NLTK's ``word_tokenize``; falls back to
        whitespace splitting if NLTK is unavailable.
    """

    def __init__(
        self,
        language: str = "english",
        lowercase: bool = True,
        remove_stopwords: bool = True,
        use_nltk_tokenizer: bool = True,
    ) -> None:
        self.language = language
        self.lowercase = lowercase
        self.remove_stopwords = remove_stopwords
        self.use_nltk_tokenizer = use_nltk_tokenizer
        self._stopwords: Optional[set] = None
        self._stemmer = None
        self._lemmatizer = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, texts: List[str], steps: Optional[List[str]] = None) -> List[str]:
        """Apply a sequence of preprocessing steps to *texts*.

        The pipeline always outputs strings (token lists are joined with
        spaces) so the result can be passed directly to vectorizers.

        Parameters
        ----------
        texts:
            Raw input documents.
        steps:
            Ordered list of step names.  Allowed values:
            ``"clean"``, ``"tokenize"``, ``"stem"``, ``"lemmatize"``.
            Defaults to ``["clean", "tokenize", "lemmatize"]``.

        Returns
        -------
        list[str]
            Processed documents joined with single spaces.
        """
        if steps is None:
            steps = ["clean", "tokenize", "lemmatize"]

        unknown = set(steps) - _SUPPORTED_STEPS
        if unknown:
            raise ValueError(
                f"Unknown preprocessing steps: {unknown}. Supported: {_SUPPORTED_STEPS}"
            )

        logger.debug("Running steps %s on %d documents", steps, len(texts))

        # Work on string representations throughout; normalise to str after
        # each step so every method always receives a plain string.
        results: List[str] = list(texts)
        for step in steps:
            if step == "tokenize":
                # tokenize returns List[str] — join immediately so downstream
                # steps (stem/lemmatize) still receive plain strings.
                results = [" ".join(self.tokenize(doc)) for doc in results]
            else:
                method = getattr(self, step)
                results = [method(doc) for doc in results]

        return results

    def clean(self, text: str) -> str:
        """Remove noise: HTML tags, URLs, punctuation, extra whitespace.

        Optionally lowercases and removes stop-words.
        """
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"https?://\S+|www\.\S+", " ", text)
        if self.lowercase:
            text = text.lower()
        text = text.translate(
            str.maketrans(string.punctuation, " " * len(string.punctuation))
        )
        text = re.sub(r"\s+", " ", text).strip()
        if self.remove_stopwords:
            sw = self._get_stopwords()
            text = " ".join(t for t in text.split() if t not in sw)
        return text

    def tokenize(self, text: str) -> List[str]:
        """Tokenize *text* into a list of word tokens.

        Uses NLTK's ``word_tokenize`` when available (handles contractions,
        punctuation attachment, etc.).  Falls back to whitespace splitting.
        """
        if self.use_nltk_tokenizer:
            try:
                import nltk

                try:
                    tokens = nltk.word_tokenize(text)
                except LookupError:
                    nltk.download("punkt", quiet=True)
                    nltk.download("punkt_tab", quiet=True)
                    tokens = nltk.word_tokenize(text)

                # Keep only alphabetic tokens (strips stray punctuation tokens).
                return [t for t in tokens if t.isalpha()]
            except ImportError:
                logger.warning("nltk not installed — falling back to whitespace tokenizer")

        return text.split()

    def stem(self, text: str) -> str:
        """Return a stemmed version of *text* using NLTK PorterStemmer."""
        stemmer = self._get_stemmer()
        tokens = text.split() if isinstance(text, str) else text
        return " ".join(stemmer.stem(tok) for tok in tokens)

    def lemmatize(self, text: str) -> str:
        """Return a lemmatized version of *text* using NLTK WordNetLemmatizer."""
        lemmatizer = self._get_lemmatizer()
        tokens = text.split() if isinstance(text, str) else text
        return " ".join(lemmatizer.lemmatize(tok) for tok in tokens)

    # ------------------------------------------------------------------
    # Lazy-loaded NLP resources
    # ------------------------------------------------------------------

    def _get_stopwords(self) -> set:
        if self._stopwords is None:
            try:
                import nltk
                from nltk.corpus import stopwords as nltk_sw

                try:
                    self._stopwords = set(nltk_sw.words(self.language))
                except LookupError:
                    nltk.download("stopwords", quiet=True)
                    self._stopwords = set(nltk_sw.words(self.language))
            except ImportError:
                logger.warning("nltk not installed — stopword removal skipped")
                self._stopwords = set()
        return self._stopwords

    def _get_stemmer(self):
        if self._stemmer is None:
            try:
                from nltk.stem import PorterStemmer

                self._stemmer = PorterStemmer()
            except ImportError as exc:
                raise ImportError(
                    "nltk is required for stemming. Install with: pip install nltk"
                ) from exc
        return self._stemmer

    def _get_lemmatizer(self):
        if self._lemmatizer is None:
            try:
                import nltk
                from nltk.stem import WordNetLemmatizer

                try:
                    self._lemmatizer = WordNetLemmatizer()
                    self._lemmatizer.lemmatize("test")
                except LookupError:
                    nltk.download("wordnet", quiet=True)
                    nltk.download("omw-1.4", quiet=True)
                    self._lemmatizer = WordNetLemmatizer()
            except ImportError as exc:
                raise ImportError(
                    "nltk is required for lemmatization. Install with: pip install nltk"
                ) from exc
        return self._lemmatizer
