"""Embeddings module — Word2Vec and GloVe with t-SNE visualization."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from lexicli.utils import get_logger

logger = get_logger(__name__)


class Embedder:
    """Train, save, load, and visualize word embeddings.

    Supports two embedding methods:

    * ``"word2vec"`` — trains a gensim Word2Vec model from raw text.
    * ``"glove"`` — loads pre-trained GloVe vectors from a text file
      (``glove.6B.100d.txt`` format).

    Parameters
    ----------
    method:
        ``"word2vec"`` or ``"glove"``.
    dim:
        Embedding dimensionality used when *training* Word2Vec.
    window:
        Word2Vec context window size.
    min_count:
        Minimum word frequency for Word2Vec.
    workers:
        Number of parallel workers for Word2Vec training.
    """

    def __init__(
        self,
        method: str = "word2vec",
        dim: int = 100,
        window: int = 5,
        min_count: int = 1,
        workers: int = 4,
        **kwargs,
    ) -> None:
        if method not in {"word2vec", "glove"}:
            raise ValueError(f"method must be 'word2vec' or 'glove', got '{method}'")
        self.method = method
        self.dim = dim
        self.window = window
        self.min_count = min_count
        self.workers = workers
        self._extra_kwargs = kwargs
        # Holds either a gensim Word2Vec or KeyedVectors object
        self._model = None

    # ------------------------------------------------------------------
    # Public API — training & loading
    # ------------------------------------------------------------------

    def train(self, texts: List[str]) -> "Embedder":
        """Train a Word2Vec model on *texts*.

        Parameters
        ----------
        texts:
            List of documents (strings). Each document is whitespace-tokenized
            internally, so pass pre-processed text for best results.

        Returns
        -------
        self
        """
        if self.method != "word2vec":
            raise NotImplementedError(
                "Training is only supported for Word2Vec. "
                "For GloVe, use Embedder.load_glove() with a pre-trained file."
            )
        try:
            from gensim.models import Word2Vec
        except ImportError as exc:
            raise ImportError("gensim is required. Install with: pip install gensim") from exc

        tokenized = [doc.split() for doc in texts]
        logger.info(
            "Training Word2Vec: dim=%d, window=%d, min_count=%d, docs=%d",
            self.dim, self.window, self.min_count, len(tokenized),
        )
        self._model = Word2Vec(
            sentences=tokenized,
            vector_size=self.dim,
            window=self.window,
            min_count=self.min_count,
            workers=self.workers,
            **self._extra_kwargs,
        )
        return self

    @classmethod
    def load_glove(cls, path: Union[str, Path]) -> "Embedder":
        """Load pre-trained GloVe vectors from a text file.

        The file should follow the standard GloVe distribution format::

            word float float … float

        One token per line.  Both ``glove.6B.*d.txt`` and
        ``word2vec``-header formats are supported (the header line is
        detected automatically).

        Parameters
        ----------
        path:
            Path to the GloVe ``.txt`` / ``.vec`` file.

        Returns
        -------
        Embedder
            Loaded embedder with ``method="glove"``.
        """
        try:
            from gensim.models import KeyedVectors
        except ImportError as exc:
            raise ImportError("gensim is required. Install with: pip install gensim") from exc

        path = Path(path)
        logger.info("Loading GloVe vectors from '%s' …", path)
        instance = cls(method="glove")

        # Detect whether the file already has a word2vec-style header
        with path.open("r", encoding="utf-8") as fh:
            first_line = fh.readline().strip().split()

        # A word2vec header has exactly two numeric tokens: vocab_size dim
        has_header = len(first_line) == 2 and all(t.isdigit() for t in first_line)

        instance._model = KeyedVectors.load_word2vec_format(
            str(path), binary=False, no_header=not has_header
        )
        instance.dim = instance._model.vector_size
        logger.info(
            "Loaded %d GloVe vectors (dim=%d)", len(instance._model), instance.dim
        )
        return instance

    def save(self, path: Union[str, Path]) -> None:
        """Save the embedding model to disk.

        Word2Vec models are saved in gensim's native binary format.
        GloVe (KeyedVectors) models are saved in gensim's KeyedVectors format.
        """
        if self._model is None:
            raise RuntimeError("No model to save. Call train() or load_glove() first.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        try:
            from gensim.models import Word2Vec
        except ImportError as exc:
            raise ImportError("gensim is required.") from exc

        if isinstance(self._model, Word2Vec):
            self._model.save(str(path))
        else:
            # KeyedVectors (GloVe or loaded word2vec keyed-vectors)
            self._model.save(str(path))

        logger.info("Embedding model saved to '%s'", path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Embedder":
        """Load a previously *saved* Embedder from disk.

        This restores models saved via :meth:`save`.  To load raw GloVe
        distribution files, use :meth:`load_glove` instead.

        Supported formats:

        * gensim Word2Vec native format (no extension or ``.model``)
        * gensim KeyedVectors format (``.kv``)
        * word2vec text format (``.txt``, ``.vec``) — treated as GloVe
        """
        try:
            from gensim.models import Word2Vec, KeyedVectors
        except ImportError as exc:
            raise ImportError("gensim is required. Install with: pip install gensim") from exc

        path = Path(path)
        suffix = path.suffix.lower()

        instance = cls.__new__(cls)
        instance.window = 5
        instance.min_count = 1
        instance.workers = 4
        instance._extra_kwargs = {}
        instance._model = None

        if suffix in {".txt", ".vec"}:
            # Raw GloVe / word2vec text format
            return cls.load_glove(path)
        elif suffix == ".kv":
            instance._model = KeyedVectors.load(str(path))
            instance.method = "glove"
            instance.dim = instance._model.vector_size
        else:
            # Try Word2Vec native format first
            try:
                instance._model = Word2Vec.load(str(path))
                instance.method = "word2vec"
                instance.dim = instance._model.vector_size
            except Exception:
                # Fall back to KeyedVectors
                instance._model = KeyedVectors.load(str(path))
                instance.method = "glove"
                instance.dim = instance._model.vector_size

        logger.info("Embedding model loaded from '%s'", path)
        return instance

    # ------------------------------------------------------------------
    # Public API — word / vector operations
    # ------------------------------------------------------------------

    def _get_keyed_vectors(self):
        """Return the underlying KeyedVectors regardless of model type."""
        if self._model is None:
            raise RuntimeError("No model loaded. Call train() or load() first.")
        try:
            from gensim.models import Word2Vec
        except ImportError as exc:
            raise ImportError("gensim is required.") from exc
        if isinstance(self._model, Word2Vec):
            return self._model.wv
        return self._model

    def get_vector(self, word: str) -> np.ndarray:
        """Return the embedding vector for *word*.

        Raises
        ------
        KeyError
            If the word is not in the vocabulary.
        """
        kv = self._get_keyed_vectors()
        if word not in kv:
            raise KeyError(f"Word '{word}' not in vocabulary.")
        return kv[word]

    def most_similar(self, word: str, topn: int = 10) -> List[Tuple[str, float]]:
        """Return the *topn* most similar words to *word*.

        Parameters
        ----------
        word:
            Query word.
        topn:
            Number of nearest neighbours to return.

        Returns
        -------
        list of (word, similarity) tuples
        """
        kv = self._get_keyed_vectors()
        return kv.most_similar(word, topn=topn)

    def get_document_vector(self, text: str) -> np.ndarray:
        """Compute a document-level embedding by averaging its word vectors.

        Words not in the vocabulary are silently skipped.  If no words are
        found a zero vector of length :attr:`dim` is returned.

        Parameters
        ----------
        text:
            Whitespace-tokenised text string.

        Returns
        -------
        numpy.ndarray of shape ``(dim,)``
        """
        kv = self._get_keyed_vectors()
        tokens = text.split()
        vecs = [kv[t] for t in tokens if t in kv]
        if not vecs:
            logger.warning("No in-vocabulary words found in document; returning zero vector.")
            return np.zeros(self.dim, dtype=np.float32)
        return np.mean(vecs, axis=0)

    def get_document_vectors(self, texts: List[str]) -> np.ndarray:
        """Compute document-level embeddings for a list of documents.

        Parameters
        ----------
        texts:
            List of pre-processed text strings.

        Returns
        -------
        numpy.ndarray of shape ``(n_docs, dim)``
        """
        return np.vstack([self.get_document_vector(t) for t in texts])

    @property
    def vocab(self) -> List[str]:
        """Return the list of vocabulary words."""
        kv = self._get_keyed_vectors()
        return list(kv.key_to_index.keys())

    @property
    def vocab_size(self) -> int:
        """Number of words in the vocabulary."""
        return len(self.vocab)

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def visualize(
        self,
        n_words: int = 200,
        output_path: Optional[Union[str, Path]] = None,
        perplexity: float = 30.0,
        n_iter: int = 1000,
        title: Optional[str] = None,
    ) -> None:
        """Plot word vectors projected to 2-D with t-SNE.

        Parameters
        ----------
        n_words:
            Number of most-frequent words to include.
        output_path:
            If provided the plot is saved here (PNG/PDF); otherwise it is
            displayed interactively via ``plt.show()``.
        perplexity:
            t-SNE perplexity parameter.  Typical range 5–50.
        n_iter:
            Number of optimisation iterations for t-SNE.
        title:
            Optional custom plot title.
        """
        kv = self._get_keyed_vectors()

        try:
            import matplotlib.pyplot as plt
            from sklearn.manifold import TSNE
            import sklearn
        except ImportError as exc:
            raise ImportError(
                "matplotlib and scikit-learn are required for visualization. "
                "Install with: pip install matplotlib scikit-learn"
            ) from exc

        vocab_words = list(kv.key_to_index.keys())[:n_words]
        n_words = len(vocab_words)
        if n_words == 0:
            raise RuntimeError("The model vocabulary is empty; nothing to visualize.")

        vectors = np.array([kv[w] for w in vocab_words])

        # t-SNE requires perplexity < n_samples
        effective_perplexity = min(perplexity, max(1.0, n_words - 1))
        if effective_perplexity != perplexity:
            logger.warning(
                "Adjusted t-SNE perplexity from %.1f to %.1f (must be < n_words=%d)",
                perplexity, effective_perplexity, n_words,
            )

        # scikit-learn ≥ 1.5 renamed n_iter → max_iter and enforces ≥ 250
        sklearn_version = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
        iter_kwarg = "max_iter" if sklearn_version >= (1, 5) else "n_iter"
        min_iter = 250 if sklearn_version >= (1, 5) else 1
        effective_n_iter = max(n_iter, min_iter)
        if effective_n_iter != n_iter:
            logger.warning(
                "Adjusted t-SNE iterations from %d to %d (scikit-learn minimum)",
                n_iter, effective_n_iter,
            )

        logger.info(
            "Running t-SNE on %d words (perplexity=%.1f, n_iter=%d) …",
            n_words, effective_perplexity, effective_n_iter,
        )

        tsne = TSNE(
            n_components=2,
            random_state=42,
            init="pca",
            learning_rate="auto",
            perplexity=effective_perplexity,
            **{iter_kwarg: effective_n_iter},
        )
        reduced = tsne.fit_transform(vectors)

        fig, ax = plt.subplots(figsize=(14, 10))
        ax.scatter(reduced[:, 0], reduced[:, 1], alpha=0.5, s=12, color="steelblue")
        for i, word in enumerate(vocab_words):
            ax.annotate(word, (reduced[i, 0], reduced[i, 1]), fontsize=7, alpha=0.75)

        plot_title = title or f"{self.method.upper()} Embeddings — t-SNE Projection"
        ax.set_title(plot_title, fontsize=13)
        ax.set_axis_off()
        plt.tight_layout()

        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            logger.info("Plot saved to '%s'", output_path)
        else:
            plt.show()

        plt.close(fig)

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:  # pragma: no cover
        trained = self._model is not None
        return (
            f"Embedder(method={self.method!r}, dim={self.dim}, "
            f"vocab_size={self.vocab_size if trained else 'N/A'}, trained={trained})"
        )
