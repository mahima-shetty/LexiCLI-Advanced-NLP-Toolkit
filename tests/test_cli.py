"""Tests for the CLI entry point and core utilities."""

from __future__ import annotations

import pytest
from click.testing import CliRunner

from lexicli.cli import cli


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def runner():
    return CliRunner()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

class TestCLIRoot:
    def test_help(self, runner):
        result = runner.invoke(cli, ["--help"], obj={})
        assert result.exit_code == 0
        assert "lexicli" in result.output.lower()

    def test_version(self, runner):
        result = runner.invoke(cli, ["--version"], obj={})
        assert result.exit_code == 0
        from lexicli import __version__
        assert __version__ in result.output

    def test_preprocess_help(self, runner):
        result = runner.invoke(cli, ["preprocess", "--help"], obj={})
        assert result.exit_code == 0
        assert "--input" in result.output

    def test_vectorize_help(self, runner):
        result = runner.invoke(cli, ["vectorize", "--help"], obj={})
        assert result.exit_code == 0

    def test_embed_help(self, runner):
        result = runner.invoke(cli, ["embed", "--help"], obj={})
        assert result.exit_code == 0

    def test_train_help(self, runner):
        result = runner.invoke(cli, ["train", "--help"], obj={})
        assert result.exit_code == 0

    def test_deploy_help(self, runner):
        result = runner.invoke(cli, ["deploy", "--help"], obj={})
        assert result.exit_code == 0

    def test_models_help(self, runner):
        result = runner.invoke(cli, ["models", "--help"], obj={})
        assert result.exit_code == 0


# ---------------------------------------------------------------------------
# Utils
# ---------------------------------------------------------------------------

class TestConfig:
    def test_load_config_defaults(self):
        from lexicli.utils import load_config
        cfg = load_config()
        assert "model_dir" in cfg
        assert "log_level" in cfg

    def test_save_and_reload_config(self, tmp_path):
        from lexicli.utils import save_config, load_config
        cfg_path = tmp_path / "test_config.yaml"
        save_config({"model_dir": "my_models", "log_level": "DEBUG"}, cfg_path)
        loaded = load_config(cfg_path)
        assert loaded["model_dir"] == "my_models"
        assert loaded["log_level"] == "DEBUG"


class TestDataIO:
    def test_load_csv(self, tmp_path):
        from lexicli.utils import load_texts
        csv_file = tmp_path / "data.csv"
        csv_file.write_text("text,label\nhello world,pos\nfoo bar,neg\n")
        texts, labels = load_texts(csv_file)
        assert texts == ["hello world", "foo bar"]
        assert labels == ["pos", "neg"]

    def test_load_txt(self, tmp_path):
        from lexicli.utils import load_texts
        txt_file = tmp_path / "data.txt"
        txt_file.write_text("first line\nsecond line\n")
        texts, labels = load_texts(txt_file)
        assert texts == ["first line", "second line"]
        assert labels is None

    def test_save_and_reload_csv(self, tmp_path):
        from lexicli.utils import save_texts, load_texts
        out = tmp_path / "out.csv"
        save_texts(["hello", "world"], out, labels=["a", "b"])
        texts, labels = load_texts(out)
        assert texts == ["hello", "world"]
        assert labels == ["a", "b"]

    def test_missing_file_raises(self):
        from lexicli.utils import load_texts
        with pytest.raises(FileNotFoundError):
            load_texts("/nonexistent/path/data.csv")

    def test_unsupported_format_raises(self, tmp_path):
        from lexicli.utils import load_texts
        f = tmp_path / "data.json"
        f.write_text("{}")
        with pytest.raises(ValueError, match="Unsupported"):
            load_texts(f)


# ---------------------------------------------------------------------------
# Preprocessor
# ---------------------------------------------------------------------------

class TestPreprocessor:
    def test_clean(self):
        from lexicli.preprocessing import Preprocessor
        p = Preprocessor(remove_stopwords=False)
        result = p.clean("<b>Hello</b> World!")
        assert "<" not in result
        assert "hello world" == result

    def test_tokenize(self):
        from lexicli.preprocessing import Preprocessor
        p = Preprocessor()
        tokens = p.tokenize("hello world")
        assert tokens == ["hello", "world"]

    def test_run_unknown_step_raises(self):
        from lexicli.preprocessing import Preprocessor
        p = Preprocessor()
        with pytest.raises(ValueError, match="Unknown"):
            p.run(["test"], steps=["invalid_step"])

    def test_run_clean(self):
        from lexicli.preprocessing import Preprocessor
        p = Preprocessor(remove_stopwords=False)
        results = p.run(["Hello World!"], steps=["clean"])
        assert results == ["hello world"]


# ---------------------------------------------------------------------------
# Vectorizer
# ---------------------------------------------------------------------------

class TestVectorizer:
    def test_tfidf_fit_transform(self):
        from lexicli.vectorization import Vectorizer
        v = Vectorizer(method="tfidf")
        matrix = v.fit_transform(["hello world", "foo bar"])
        assert matrix.shape[0] == 2

    def test_bow_fit_transform(self):
        from lexicli.vectorization import Vectorizer
        v = Vectorizer(method="bow")
        matrix = v.fit_transform(["hello world", "foo bar"])
        assert matrix.shape[0] == 2

    def test_transform_without_fit_raises(self):
        from lexicli.vectorization import Vectorizer
        v = Vectorizer()
        with pytest.raises(RuntimeError):
            v.transform(["test"])

    def test_save_load(self, tmp_path):
        from lexicli.vectorization import Vectorizer
        v = Vectorizer(method="tfidf")
        v.fit(["hello world", "foo bar"])
        path = tmp_path / "vec.pkl"
        v.save(path)
        v2 = Vectorizer.load(path)
        result = v2.transform(["hello world"])
        assert result.shape[0] == 1

    def test_invalid_method_raises(self):
        from lexicli.vectorization import Vectorizer
        with pytest.raises(ValueError):
            Vectorizer(method="unknown")


# ---------------------------------------------------------------------------
# Phase 2 — extended Preprocessor tests
# ---------------------------------------------------------------------------

class TestPreprocessorPhase2:
    """Full Phase 2 preprocessing pipeline tests."""

    def test_stem_returns_shorter_tokens(self):
        from lexicli.preprocessing import Preprocessor

        p = Preprocessor(remove_stopwords=False, use_nltk_tokenizer=False)
        result = p.stem("running runs runner")
        # PorterStemmer should collapse to a common root
        assert "run" in result

    def test_lemmatize_returns_base_form(self):
        from lexicli.preprocessing import Preprocessor

        p = Preprocessor(remove_stopwords=False, use_nltk_tokenizer=False)
        result = p.lemmatize("running")
        # WordNetLemmatizer defaults to noun form; "running" → "running"
        # but "dogs" → "dog"
        assert isinstance(result, str)
        dogs = p.lemmatize("dogs")
        assert dogs == "dog"

    def test_run_full_pipeline(self):
        from lexicli.preprocessing import Preprocessor

        p = Preprocessor(remove_stopwords=False, use_nltk_tokenizer=False)
        results = p.run(["The dogs are running fast!"], steps=["clean", "tokenize", "lemmatize"])
        assert len(results) == 1
        # should be a string, not a list
        assert isinstance(results[0], str)
        # lemmatize should convert "dogs" → "dog"
        assert "dog" in results[0]

    def test_run_stem_pipeline(self):
        from lexicli.preprocessing import Preprocessor

        p = Preprocessor(remove_stopwords=False, use_nltk_tokenizer=False)
        results = p.run(["running runners"], steps=["clean", "tokenize", "stem"])
        assert len(results) == 1
        assert isinstance(results[0], str)
        # stemmer root of "running" / "runners" should be present
        assert "run" in results[0]

    def test_run_multiple_docs(self):
        from lexicli.preprocessing import Preprocessor

        p = Preprocessor(remove_stopwords=False, use_nltk_tokenizer=False)
        results = p.run(["hello world", "foo bar baz"], steps=["clean"])
        assert len(results) == 2

    def test_clean_removes_html_and_url(self):
        from lexicli.preprocessing import Preprocessor

        p = Preprocessor(remove_stopwords=False)
        result = p.clean("<b>Visit https://example.com today</b>")
        assert "<" not in result
        assert "http" not in result
        assert "visit" in result
        assert "today" in result

    def test_clean_with_stopword_removal(self):
        from lexicli.preprocessing import Preprocessor

        p = Preprocessor(remove_stopwords=True, lowercase=True)
        result = p.clean("the quick brown fox jumps over the lazy dog")
        words = result.split()
        # "the", "over" are common English stopwords
        assert "the" not in words

    def test_tokenize_fallback_whitespace(self):
        from lexicli.preprocessing import Preprocessor

        p = Preprocessor(use_nltk_tokenizer=False)
        tokens = p.tokenize("hello world foo")
        assert tokens == ["hello", "world", "foo"]

    def test_run_output_is_always_strings(self):
        """run() must return strings regardless of which steps are used."""
        from lexicli.preprocessing import Preprocessor

        p = Preprocessor(remove_stopwords=False, use_nltk_tokenizer=False)
        for step_combo in [
            ["clean"],
            ["tokenize"],
            ["clean", "tokenize"],
            ["clean", "tokenize", "stem"],
            ["clean", "tokenize", "lemmatize"],
        ]:
            results = p.run(["dogs are running"], steps=step_combo)
            assert all(isinstance(r, str) for r in results), (
                f"Steps {step_combo} produced non-string output"
            )


# ---------------------------------------------------------------------------
# Phase 2 — Classify CLI end-to-end
# ---------------------------------------------------------------------------

class TestClassifyCLI:
    """End-to-end tests for the classify command (Phase 2 MVP)."""

    def test_classify_train_and_save(self, runner, tmp_path):
        csv_file = tmp_path / "train.csv"
        # Enough samples to allow a train/test split
        rows = ["text,label"]
        for _ in range(10):
            rows.append("this is great positive content,pos")
        for _ in range(10):
            rows.append("this is terrible negative content,neg")
        csv_file.write_text("\n".join(rows))
        save_path = tmp_path / "clf.pkl"

        result = runner.invoke(
            cli,
            ["classify", "--input", str(csv_file), "--save", str(save_path)],
            obj={},
        )
        assert result.exit_code == 0, result.output
        assert "Accuracy" in result.output
        assert save_path.exists()

    def test_classify_load_and_predict(self, runner, tmp_path):
        from lexicli.classical_nlp import Classifier

        # Train and save a model programmatically
        clf = Classifier(model_type="logistic")
        texts = ["great product"] * 10 + ["terrible product"] * 10
        labels = ["pos"] * 10 + ["neg"] * 10
        clf.train(texts, labels)
        model_path = tmp_path / "clf.pkl"
        clf.save(model_path)

        # Input file for inference
        csv_file = tmp_path / "test.csv"
        csv_file.write_text("text\ngreat product\nterrible product\n")

        result = runner.invoke(
            cli,
            ["classify", "--input", str(csv_file), "--load", str(model_path)],
            obj={},
        )
        assert result.exit_code == 0, result.output
        # Output should have two prediction lines
        lines = [l for l in result.output.strip().splitlines() if l.strip()]
        assert len(lines) == 2

    def test_classify_train_requires_labels(self, runner, tmp_path):
        csv_file = tmp_path / "no_labels.csv"
        csv_file.write_text("text\nhello world\nfoo bar\n")

        result = runner.invoke(
            cli,
            ["classify", "--input", str(csv_file)],
            obj={},
        )
        assert result.exit_code != 0


# ---------------------------------------------------------------------------
# Phase 2 — Preprocess + Vectorize CLI end-to-end
# ---------------------------------------------------------------------------

class TestPreprocessVectorizeCLI:
    """End-to-end CLI tests for preprocess and vectorize commands."""

    def test_preprocess_csv_clean_only(self, runner, tmp_path):
        input_csv = tmp_path / "raw.csv"
        input_csv.write_text("text,label\n<b>Hello World!</b>,pos\nFoo Bar,neg\n")
        output_csv = tmp_path / "clean.csv"

        result = runner.invoke(
            cli,
            [
                "preprocess",
                "--input", str(input_csv),
                "--output", str(output_csv),
                "--steps", "clean",
            ],
            obj={},
        )
        assert result.exit_code == 0, result.output
        assert output_csv.exists()

        from lexicli.utils import load_texts
        texts, labels = load_texts(output_csv)
        assert len(texts) == 2
        assert "<" not in texts[0]

    def test_preprocess_txt_tokenize_lemmatize(self, runner, tmp_path):
        input_txt = tmp_path / "raw.txt"
        input_txt.write_text("dogs are running\ncats are jumping\n")
        output_txt = tmp_path / "processed.txt"

        result = runner.invoke(
            cli,
            [
                "preprocess",
                "--input", str(input_txt),
                "--output", str(output_txt),
                "--steps", "tokenize,lemmatize",
            ],
            obj={},
        )
        assert result.exit_code == 0, result.output
        assert output_txt.exists()
        content = output_txt.read_text(encoding="utf-8")
        assert len(content.strip()) > 0

    def test_vectorize_tfidf(self, runner, tmp_path):
        input_csv = tmp_path / "texts.csv"
        input_csv.write_text("text\nhello world\nfoo bar baz\n")
        output_file = tmp_path / "matrix.pkl"

        result = runner.invoke(
            cli,
            [
                "vectorize",
                "--input", str(input_csv),
                "--output", str(output_file),
                "--method", "tfidf",
            ],
            obj={},
        )
        assert result.exit_code == 0, result.output
        assert output_file.exists()

    def test_vectorize_bow_with_save_vectorizer(self, runner, tmp_path):
        input_csv = tmp_path / "texts.csv"
        input_csv.write_text("text\nhello world\nfoo bar\n")
        output_file = tmp_path / "matrix.pkl"
        vec_file = tmp_path / "vectorizer.pkl"

        result = runner.invoke(
            cli,
            [
                "vectorize",
                "--input", str(input_csv),
                "--output", str(output_file),
                "--method", "bow",
                "--save-vectorizer", str(vec_file),
            ],
            obj={},
        )
        assert result.exit_code == 0, result.output
        assert output_file.exists()
        assert vec_file.exists()

        # Reload the vectorizer and transform new text
        from lexicli.vectorization import Vectorizer
        v = Vectorizer.load(vec_file)
        matrix = v.transform(["hello world"])
        assert matrix.shape[0] == 1

    def test_preprocess_then_vectorize_pipeline(self, runner, tmp_path):
        """Full MVP pipeline: raw CSV → preprocess → vectorize."""
        raw_csv = tmp_path / "raw.csv"
        raw_csv.write_text("text,label\nhello world,pos\nfoo bar,neg\n")
        clean_csv = tmp_path / "clean.csv"
        matrix_pkl = tmp_path / "matrix.pkl"

        # Step 1: preprocess
        r1 = runner.invoke(
            cli,
            [
                "preprocess",
                "--input", str(raw_csv),
                "--output", str(clean_csv),
                "--steps", "clean",
            ],
            obj={},
        )
        assert r1.exit_code == 0, r1.output

        # Step 2: vectorize
        r2 = runner.invoke(
            cli,
            [
                "vectorize",
                "--input", str(clean_csv),
                "--output", str(matrix_pkl),
                "--method", "tfidf",
            ],
            obj={},
        )
        assert r2.exit_code == 0, r2.output
        assert matrix_pkl.exists()


# ---------------------------------------------------------------------------
# Phase 3 — Embedder unit tests
# ---------------------------------------------------------------------------

class TestEmbedder:
    """Unit tests for the Embedder class (Word2Vec + GloVe + t-SNE)."""

    CORPUS = [
        "the quick brown fox jumps over the lazy dog",
        "machine learning is a subset of artificial intelligence",
        "natural language processing deals with text and speech",
        "word embeddings capture semantic similarity between words",
        "deep neural networks learn hierarchical representations",
        "the fox and the dog are animals",
        "artificial intelligence powers modern technology",
        "text classification is a common nlp task",
        "embeddings are dense vector representations of words",
        "language models predict the next word in a sequence",
    ]

    def test_word2vec_train_returns_self(self):
        from lexicli.embeddings import Embedder

        e = Embedder(method="word2vec", dim=20)
        result = e.train(self.CORPUS)
        assert result is e

    def test_word2vec_invalid_method_raises(self):
        from lexicli.embeddings import Embedder

        with pytest.raises(ValueError, match="method must be"):
            Embedder(method="fasttext")

    def test_train_glove_raises_not_implemented(self):
        from lexicli.embeddings import Embedder

        e = Embedder(method="glove")
        with pytest.raises(NotImplementedError):
            e.train(self.CORPUS)

    def test_get_vector_returns_array(self):
        from lexicli.embeddings import Embedder
        import numpy as np

        e = Embedder(method="word2vec", dim=20)
        e.train(self.CORPUS)
        vec = e.get_vector("fox")
        assert isinstance(vec, np.ndarray)
        assert vec.shape == (20,)

    def test_get_vector_unknown_word_raises(self):
        from lexicli.embeddings import Embedder

        e = Embedder(method="word2vec", dim=20)
        e.train(self.CORPUS)
        with pytest.raises(KeyError):
            e.get_vector("xyzzy_not_a_word")

    def test_most_similar_returns_list(self):
        from lexicli.embeddings import Embedder

        e = Embedder(method="word2vec", dim=20)
        e.train(self.CORPUS)
        results = e.most_similar("fox", topn=3)
        assert isinstance(results, list)
        assert len(results) == 3
        assert all(isinstance(word, str) for word, _ in results)

    def test_get_document_vector_shape(self):
        from lexicli.embeddings import Embedder
        import numpy as np

        e = Embedder(method="word2vec", dim=20)
        e.train(self.CORPUS)
        vec = e.get_document_vector("the quick brown fox")
        assert isinstance(vec, np.ndarray)
        assert vec.shape == (20,)

    def test_get_document_vector_oov_returns_zeros(self):
        from lexicli.embeddings import Embedder
        import numpy as np

        e = Embedder(method="word2vec", dim=20)
        e.train(self.CORPUS)
        vec = e.get_document_vector("xyzzy_completely_unknown")
        assert np.allclose(vec, 0.0)

    def test_get_document_vectors_batch(self):
        from lexicli.embeddings import Embedder
        import numpy as np

        e = Embedder(method="word2vec", dim=20)
        e.train(self.CORPUS)
        docs = ["the quick fox", "machine learning"]
        mat = e.get_document_vectors(docs)
        assert isinstance(mat, np.ndarray)
        assert mat.shape == (2, 20)

    def test_vocab_property(self):
        from lexicli.embeddings import Embedder

        e = Embedder(method="word2vec", dim=20)
        e.train(self.CORPUS)
        v = e.vocab
        assert isinstance(v, list)
        assert len(v) > 0
        assert "fox" in v

    def test_vocab_size_property(self):
        from lexicli.embeddings import Embedder

        e = Embedder(method="word2vec", dim=20)
        e.train(self.CORPUS)
        assert e.vocab_size > 0
        assert e.vocab_size == len(e.vocab)

    def test_save_and_load_word2vec(self, tmp_path):
        from lexicli.embeddings import Embedder

        e = Embedder(method="word2vec", dim=20)
        e.train(self.CORPUS)
        path = tmp_path / "w2v.model"
        e.save(path)

        loaded = Embedder.load(path)
        assert loaded.method == "word2vec"
        assert loaded.vocab_size == e.vocab_size

        vec_orig = e.get_vector("fox")
        vec_loaded = loaded.get_vector("fox")
        import numpy as np
        assert np.allclose(vec_orig, vec_loaded, atol=1e-5)

    def test_save_before_train_raises(self, tmp_path):
        from lexicli.embeddings import Embedder

        e = Embedder(method="word2vec", dim=20)
        with pytest.raises(RuntimeError, match="No model to save"):
            e.save(tmp_path / "nope.model")

    def test_get_vector_before_train_raises(self):
        from lexicli.embeddings import Embedder

        e = Embedder(method="word2vec", dim=20)
        with pytest.raises(RuntimeError, match="No model loaded"):
            e.get_vector("fox")

    def test_load_glove_txt_format(self, tmp_path):
        """Test loading a minimal GloVe-format text file."""
        from lexicli.embeddings import Embedder
        import numpy as np

        # Write a tiny fake GloVe file (no header)
        glove_path = tmp_path / "glove_tiny.txt"
        words = ["the", "fox", "dog", "cat", "runs"]
        dim = 10
        lines = []
        for w in words:
            vec = " ".join(f"{v:.6f}" for v in np.random.randn(dim))
            lines.append(f"{w} {vec}")
        glove_path.write_text("\n".join(lines), encoding="utf-8")

        embedder = Embedder.load_glove(glove_path)
        assert embedder.method == "glove"
        assert embedder.dim == dim
        assert "fox" in embedder.vocab
        assert embedder.vocab_size == len(words)

    def test_glove_get_vector(self, tmp_path):
        """GloVe vectors are retrievable after load."""
        from lexicli.embeddings import Embedder
        import numpy as np

        glove_path = tmp_path / "glove_tiny.txt"
        words = ["hello", "world", "test"]
        dim = 8
        vectors = {w: np.random.randn(dim) for w in words}
        lines = [f"{w} {' '.join(f'{v:.6f}' for v in vec)}" for w, vec in vectors.items()]
        glove_path.write_text("\n".join(lines), encoding="utf-8")

        embedder = Embedder.load_glove(glove_path)
        loaded_vec = embedder.get_vector("hello")
        assert loaded_vec.shape == (dim,)

    def test_visualize_saves_file(self, tmp_path):
        """visualize() with output_path saves a PNG file without errors."""
        from lexicli.embeddings import Embedder
        import matplotlib
        matplotlib.use("Agg")  # Non-interactive backend for CI

        e = Embedder(method="word2vec", dim=20)
        e.train(self.CORPUS)

        out_file = tmp_path / "tsne.png"
        e.visualize(n_words=10, output_path=out_file, n_iter=50)
        assert out_file.exists()
        assert out_file.stat().st_size > 0

    def test_visualize_custom_perplexity(self, tmp_path):
        """visualize() adjusts perplexity if it exceeds n_words."""
        from lexicli.embeddings import Embedder
        import matplotlib
        matplotlib.use("Agg")

        e = Embedder(method="word2vec", dim=20)
        e.train(self.CORPUS)

        out_file = tmp_path / "tsne_low_perp.png"
        # Tiny n_words so perplexity must be auto-clamped
        e.visualize(n_words=5, perplexity=50.0, output_path=out_file, n_iter=50)
        assert out_file.exists()

    def test_window_and_min_count_params(self):
        """Embedder accepts window and min_count parameters."""
        from lexicli.embeddings import Embedder

        e = Embedder(method="word2vec", dim=20, window=3, min_count=2)
        assert e.window == 3
        assert e.min_count == 2
        e.train(self.CORPUS)
        assert e.vocab_size > 0


# ---------------------------------------------------------------------------
# Phase 3 — embed / visualize CLI end-to-end tests
# ---------------------------------------------------------------------------

class TestEmbedCLI:
    """End-to-end CLI tests for the embed and visualize commands."""

    CORPUS_LINES = "\n".join([
        "text",
        "the quick brown fox jumps over the lazy dog",
        "machine learning is a subset of artificial intelligence",
        "natural language processing deals with text and speech",
        "word embeddings capture semantic similarity between words",
        "deep neural networks learn hierarchical representations",
        "the fox and the dog are animals in the forest",
        "artificial intelligence powers many modern applications",
        "text classification is a very common nlp task today",
        "embeddings are dense vector representations of words",
        "language models predict the next word in a sequence",
    ])

    def test_embed_help(self, runner):
        result = runner.invoke(cli, ["embed", "--help"], obj={})
        assert result.exit_code == 0
        assert "--method" in result.output
        assert "--glove-file" in result.output

    def test_visualize_help(self, runner):
        result = runner.invoke(cli, ["visualize", "--help"], obj={})
        assert result.exit_code == 0
        assert "--n-words" in result.output
        assert "--perplexity" in result.output

    def test_embed_word2vec_train_and_save(self, runner, tmp_path):
        import matplotlib
        matplotlib.use("Agg")

        corpus_csv = tmp_path / "corpus.csv"
        corpus_csv.write_text(self.CORPUS_LINES)
        model_path = tmp_path / "w2v.model"

        result = runner.invoke(
            cli,
            [
                "embed",
                "--input", str(corpus_csv),
                "--output", str(model_path),
                "--method", "word2vec",
                "--dim", "20",
            ],
            obj={},
        )
        assert result.exit_code == 0, result.output
        assert model_path.exists()
        assert "vocab_size" in result.output

    def test_embed_glove_requires_glove_file(self, runner, tmp_path):
        corpus_csv = tmp_path / "corpus.csv"
        corpus_csv.write_text(self.CORPUS_LINES)
        model_path = tmp_path / "glove.model"

        result = runner.invoke(
            cli,
            [
                "embed",
                "--input", str(corpus_csv),
                "--output", str(model_path),
                "--method", "glove",
            ],
            obj={},
        )
        assert result.exit_code != 0

    def test_embed_word2vec_then_visualize(self, runner, tmp_path):
        import matplotlib
        matplotlib.use("Agg")

        corpus_csv = tmp_path / "corpus.csv"
        corpus_csv.write_text(self.CORPUS_LINES)
        model_path = tmp_path / "w2v.model"
        plot_path = tmp_path / "tsne.png"

        # Step 1: train embeddings
        r1 = runner.invoke(
            cli,
            [
                "embed",
                "--input", str(corpus_csv),
                "--output", str(model_path),
                "--method", "word2vec",
                "--dim", "20",
            ],
            obj={},
        )
        assert r1.exit_code == 0, r1.output
        assert model_path.exists()

        # Step 2: visualize
        r2 = runner.invoke(
            cli,
            [
                "visualize",
                "--model", str(model_path),
                "--output", str(plot_path),
                "--n-words", "10",
                "--n-iter", "50",
            ],
            obj={},
        )
        assert r2.exit_code == 0, r2.output
        assert plot_path.exists()
        assert "Plot saved" in r2.output

    def test_embed_with_window_and_min_count(self, runner, tmp_path):
        corpus_csv = tmp_path / "corpus.csv"
        corpus_csv.write_text(self.CORPUS_LINES)
        model_path = tmp_path / "w2v_custom.model"

        result = runner.invoke(
            cli,
            [
                "embed",
                "--input", str(corpus_csv),
                "--output", str(model_path),
                "--method", "word2vec",
                "--dim", "16",
                "--window", "3",
                "--min-count", "1",
            ],
            obj={},
        )
        assert result.exit_code == 0, result.output
        assert model_path.exists()


# ---------------------------------------------------------------------------
# ModelManager
# ---------------------------------------------------------------------------

class TestModelManager:
    def test_save_and_load(self, tmp_path):
        from lexicli.model_manager import ModelManager
        mgr = ModelManager(model_dir=tmp_path)
        model_obj = {"weights": [1, 2, 3]}
        mgr.save_model(model_obj, "test_model")
        loaded = mgr.load_model("test_model")
        assert loaded == model_obj

    def test_list_models(self, tmp_path):
        from lexicli.model_manager import ModelManager
        mgr = ModelManager(model_dir=tmp_path)
        mgr.save_model({"w": 1}, "model_a")
        mgr.save_model({"w": 2}, "model_b")
        models = mgr.list_models()
        names = [m["name"] for m in models]
        assert "model_a" in names
        assert "model_b" in names

    def test_delete_model(self, tmp_path):
        from lexicli.model_manager import ModelManager
        mgr = ModelManager(model_dir=tmp_path)
        mgr.save_model({"w": 1}, "to_delete")
        mgr.delete_model("to_delete")
        with pytest.raises(FileNotFoundError):
            mgr.load_model("to_delete")

    def test_overwrite_protection(self, tmp_path):
        from lexicli.model_manager import ModelManager
        mgr = ModelManager(model_dir=tmp_path)
        mgr.save_model({"v": 1}, "model_x")
        with pytest.raises(FileExistsError):
            mgr.save_model({"v": 2}, "model_x", overwrite=False)
