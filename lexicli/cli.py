"""LexiCLI entry point — CLI core using Click."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import click

from lexicli import __version__
from lexicli.utils import get_logger, load_config, set_log_level

logger = get_logger("lexicli.cli")


# ---------------------------------------------------------------------------
# Root group
# ---------------------------------------------------------------------------

@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, "-V", "--version", prog_name="lexicli")
@click.option(
    "--config",
    type=click.Path(exists=False, dir_okay=False, path_type=Path),
    default=None,
    help="Path to a YAML config file.",
    metavar="FILE",
)
@click.option(
    "--verbose", "-v",
    is_flag=True,
    default=False,
    help="Enable verbose (DEBUG) logging.",
)
@click.pass_context
def cli(ctx: click.Context, config: Optional[Path], verbose: bool) -> None:
    """LexiCLI — Advanced NLP Toolkit for the terminal.

    Run any sub-command with --help for detailed usage.
    """
    ctx.ensure_object(dict)
    cfg = load_config(config)
    if verbose:
        cfg["log_level"] = "DEBUG"
    set_log_level(cfg["log_level"])
    ctx.obj["config"] = cfg


# ---------------------------------------------------------------------------
# preprocess
# ---------------------------------------------------------------------------

@cli.command("preprocess")
@click.option("--input", "-i", "input_path",
              required=True, type=click.Path(exists=True, path_type=Path),
              help="Input CSV or TXT file.")
@click.option("--output", "-o", "output_path",
              required=True, type=click.Path(path_type=Path),
              help="Output CSV or TXT file.")
@click.option("--steps", "-s",
              default="tokenize,lemmatize",
              show_default=True,
              help="Comma-separated preprocessing steps: clean, tokenize, stem, lemmatize.")
@click.option("--text-col", default="text", show_default=True,
              help="Name of the text column (CSV only).")
@click.pass_context
def cmd_preprocess(
    ctx: click.Context,
    input_path: Path,
    output_path: Path,
    steps: str,
    text_col: str,
) -> None:
    """Preprocess raw text: clean, tokenize, stem, or lemmatize."""
    from lexicli.preprocessing import Preprocessor
    from lexicli.utils import load_texts, save_texts

    cfg = ctx.obj["config"]
    step_list = [s.strip() for s in steps.split(",") if s.strip()]
    logger.info(f"Preprocessing '{input_path}' → '{output_path}' | steps={step_list}")

    texts, labels = load_texts(input_path, text_column=text_col)
    preprocessor = Preprocessor()
    processed = preprocessor.run(texts, steps=step_list)
    save_texts(processed, output_path, labels=labels)
    logger.info(f"Saved {len(processed)} documents to '{output_path}'")


# ---------------------------------------------------------------------------
# vectorize
# ---------------------------------------------------------------------------

@cli.command("vectorize")
@click.option("--input", "-i", "input_path",
              required=True, type=click.Path(exists=True, path_type=Path),
              help="Preprocessed CSV or TXT file.")
@click.option("--output", "-o", "output_path",
              required=True, type=click.Path(path_type=Path),
              help="Output file for the vectorized matrix (joblib).")
@click.option("--method", "-m",
              type=click.Choice(["bow", "tfidf"], case_sensitive=False),
              default="tfidf", show_default=True,
              help="Vectorization method.")
@click.option("--save-vectorizer", "save_vec",
              type=click.Path(path_type=Path), default=None,
              help="Optional path to persist the fitted vectorizer.")
@click.pass_context
def cmd_vectorize(
    ctx: click.Context,
    input_path: Path,
    output_path: Path,
    method: str,
    save_vec: Optional[Path],
) -> None:
    """Vectorize preprocessed text using Bag-of-Words or TF-IDF."""
    from lexicli.vectorization import Vectorizer
    from lexicli.utils import load_texts

    texts, _ = load_texts(input_path)
    logger.info(f"Vectorizing with method='{method}' on {len(texts)} documents")
    vec = Vectorizer(method=method)
    matrix = vec.fit_transform(texts)
    import joblib
    joblib.dump(matrix, output_path)
    logger.info(f"Matrix shape {matrix.shape} saved to '{output_path}'")
    if save_vec:
        vec.save(save_vec)
        logger.info(f"Vectorizer saved to '{save_vec}'")


# ---------------------------------------------------------------------------
# embed
# ---------------------------------------------------------------------------

@cli.command("embed")
@click.option("--input", "-i", "input_path",
              required=True, type=click.Path(exists=True, path_type=Path),
              help="Input CSV or TXT file of documents to train on.")
@click.option("--output", "-o", "output_path",
              required=True, type=click.Path(path_type=Path),
              help="Output path for the saved embedding model.")
@click.option("--method", "-m",
              type=click.Choice(["word2vec", "glove"], case_sensitive=False),
              default="word2vec", show_default=True,
              help="Embedding method: train Word2Vec or load pre-trained GloVe.")
@click.option("--dim", default=100, show_default=True,
              help="Embedding dimensions (Word2Vec only).")
@click.option("--window", default=5, show_default=True,
              help="Context window size (Word2Vec only).")
@click.option("--min-count", default=1, show_default=True,
              help="Minimum word frequency to include (Word2Vec only).")
@click.option("--glove-file", "glove_file",
              type=click.Path(exists=True, path_type=Path), default=None,
              help="Path to a pre-trained GloVe text file (.txt/.vec). "
                   "Required when --method=glove.")
@click.option("--text-col", default="text", show_default=True,
              help="Name of the text column (CSV only).")
@click.pass_context
def cmd_embed(
    ctx: click.Context,
    input_path: Path,
    output_path: Path,
    method: str,
    dim: int,
    window: int,
    min_count: int,
    glove_file: Optional[Path],
    text_col: str,
) -> None:
    """Train Word2Vec or load GloVe embeddings and save the model.

    \b
    Examples
    --------
    Train Word2Vec on your corpus:
      lexicli embed -i texts.csv -o embeddings.model

    Load pre-trained GloVe vectors:
      lexicli embed -i texts.csv -o glove.model --method glove --glove-file glove.6B.100d.txt
    """
    from lexicli.embeddings import Embedder
    from lexicli.utils import load_texts

    texts, _ = load_texts(input_path, text_column=text_col)

    if method.lower() == "glove":
        if glove_file is None:
            raise click.UsageError(
                "--glove-file is required when --method=glove. "
                "Download GloVe vectors from https://nlp.stanford.edu/projects/glove/"
            )
        logger.info("Loading GloVe vectors from '%s'", glove_file)
        embedder = Embedder.load_glove(glove_file)
    else:
        logger.info(
            "Training Word2Vec (dim=%d, window=%d, min_count=%d) on %d documents",
            dim, window, min_count, len(texts),
        )
        embedder = Embedder(method="word2vec", dim=dim, window=window, min_count=min_count)
        embedder.train(texts)

    embedder.save(output_path)
    click.echo(
        f"Embeddings saved to '{output_path}' "
        f"(vocab_size={embedder.vocab_size}, dim={embedder.dim})"
    )


# ---------------------------------------------------------------------------
# visualize
# ---------------------------------------------------------------------------

@cli.command("visualize")
@click.option("--model", "-m", "model_path",
              required=True, type=click.Path(exists=True, path_type=Path),
              help="Saved embedding model (Word2Vec or GloVe).")
@click.option("--output", "-o", "output_path",
              type=click.Path(path_type=Path), default=None,
              help="Save the plot to this file (PNG/PDF) instead of displaying it.")
@click.option("--n-words", default=200, show_default=True,
              help="Number of most-frequent vocabulary words to visualize.")
@click.option("--perplexity", default=30.0, show_default=True,
              help="t-SNE perplexity parameter (typical range 5–50).")
@click.option("--n-iter", default=1000, show_default=True,
              help="Number of t-SNE optimisation iterations.")
@click.option("--title", default=None,
              help="Custom plot title.")
@click.pass_context
def cmd_visualize(
    ctx: click.Context,
    model_path: Path,
    output_path: Optional[Path],
    n_words: int,
    perplexity: float,
    n_iter: int,
    title: Optional[str],
) -> None:
    """Visualize word embeddings projected to 2-D with t-SNE.

    \b
    Examples
    --------
    Display interactively:
      lexicli visualize --model embeddings.model

    Save to file:
      lexicli visualize --model embeddings.model --output tsne.png --n-words 300
    """
    from lexicli.embeddings import Embedder

    embedder = Embedder.load(model_path)
    logger.info(
        "Generating t-SNE plot for top %d words (perplexity=%.1f, n_iter=%d)",
        n_words, perplexity, n_iter,
    )
    embedder.visualize(
        n_words=n_words,
        output_path=output_path,
        perplexity=perplexity,
        n_iter=n_iter,
        title=title,
    )
    if output_path:
        click.echo(f"Plot saved to '{output_path}'")


# ---------------------------------------------------------------------------
# classify
# ---------------------------------------------------------------------------

@cli.command("classify")
@click.option("--input", "-i", "input_path",
              required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--model-type", "-m",
              type=click.Choice(["svm", "naive_bayes", "logistic"], case_sensitive=False),
              default="logistic", show_default=True)
@click.option("--save", "save_path",
              type=click.Path(path_type=Path), default=None,
              help="Save trained classifier.")
@click.option("--load", "load_path",
              type=click.Path(exists=True, path_type=Path), default=None,
              help="Load a pre-trained classifier and run inference.")
@click.pass_context
def cmd_classify(
    ctx: click.Context,
    input_path: Path,
    model_type: str,
    save_path: Optional[Path],
    load_path: Optional[Path],
) -> None:
    """Train or run a classical text classifier (SVM / Naive Bayes / Logistic)."""
    from lexicli.classical_nlp import Classifier
    from lexicli.utils import load_texts

    texts, labels = load_texts(input_path)
    if load_path:
        clf = Classifier.load(load_path)
        preds = clf.predict(texts)
        for text, pred in zip(texts, preds):
            click.echo(f"{pred}\t{text[:80]}")
    else:
        if labels is None:
            raise click.UsageError("Training requires a label column in the input CSV.")
        clf = Classifier(model_type=model_type)
        metrics = clf.train(texts, labels)
        click.echo(f"Accuracy: {metrics.get('accuracy', '?'):.4f}")
        if save_path:
            clf.save(save_path)
            logger.info(f"Classifier saved to '{save_path}'")


# ---------------------------------------------------------------------------
# summarize
# ---------------------------------------------------------------------------

@cli.command("summarize")
@click.option("--input", "-i", "input_path",
              required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--ratio", default=0.2, show_default=True,
              help="Fraction of sentences to keep (0 < ratio ≤ 1).")
@click.pass_context
def cmd_summarize(
    ctx: click.Context,
    input_path: Path,
    ratio: float,
) -> None:
    """Extractive text summarization (TextRank)."""
    from lexicli.classical_nlp import Summarizer
    from lexicli.utils import load_texts

    texts, _ = load_texts(input_path)
    summarizer = Summarizer(ratio=ratio)
    for text in texts:
        summary = summarizer.summarize(text)
        click.echo(summary)
        click.echo("---")


# ---------------------------------------------------------------------------
# topics
# ---------------------------------------------------------------------------

@cli.command("topics")
@click.option("--input", "-i", "input_path",
              required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--n-topics", default=5, show_default=True)
@click.option("--n-words", default=10, show_default=True,
              help="Words per topic to display.")
@click.pass_context
def cmd_topics(
    ctx: click.Context,
    input_path: Path,
    n_topics: int,
    n_words: int,
) -> None:
    """Run LDA topic modeling and print discovered topics."""
    from lexicli.classical_nlp import TopicModeler
    from lexicli.utils import load_texts

    texts, _ = load_texts(input_path)
    modeler = TopicModeler(n_topics=n_topics)
    topics = modeler.fit(texts)
    for i, topic in enumerate(topics):
        click.echo(f"Topic {i + 1}: {', '.join(topic[:n_words])}")


# ---------------------------------------------------------------------------
# ner
# ---------------------------------------------------------------------------

@cli.command("ner")
@click.option("--input", "-i", "input_path",
              required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--backend",
              type=click.Choice(["spacy", "nltk"], case_sensitive=False),
              default="spacy", show_default=True)
@click.pass_context
def cmd_ner(
    ctx: click.Context,
    input_path: Path,
    backend: str,
) -> None:
    """Named Entity Recognition using spaCy or NLTK."""
    from lexicli.classical_nlp import NER
    from lexicli.utils import load_texts

    texts, _ = load_texts(input_path)
    ner = NER(backend=backend)
    for text in texts:
        entities = ner.extract(text)
        click.echo(f"TEXT: {text[:60]}...")
        for ent in entities:
            click.echo(f"  {ent['label']:15s} {ent['text']}")
        click.echo("---")


# ---------------------------------------------------------------------------
# train (deep learning)
# ---------------------------------------------------------------------------

@cli.command("train")
@click.option("--input", "-i", "input_path",
              required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--model", "-m",
              type=click.Choice(["lstm", "bert"], case_sensitive=False),
              default="lstm", show_default=True)
@click.option("--task",
              type=click.Choice(["classification", "ner"], case_sensitive=False),
              default="classification", show_default=True)
@click.option("--epochs", default=3, show_default=True)
@click.option("--save", "save_path",
              required=True, type=click.Path(path_type=Path),
              help="Where to save the trained model.")
@click.pass_context
def cmd_train(
    ctx: click.Context,
    input_path: Path,
    model: str,
    task: str,
    epochs: int,
    save_path: Path,
) -> None:
    """Train an LSTM or BERT model for a given NLP task."""
    from lexicli.deep_learning import DLModel
    from lexicli.utils import load_texts

    texts, labels = load_texts(input_path)
    if labels is None:
        raise click.UsageError("Training requires a label column in the input CSV.")

    dl = DLModel(model_type=model, task=task, epochs=epochs)
    metrics = dl.train(texts, labels)
    click.echo(f"Training complete — {metrics}")
    dl.save(save_path)
    logger.info(f"Model saved to '{save_path}'")


# ---------------------------------------------------------------------------
# models (model management)
# ---------------------------------------------------------------------------

@cli.group("models")
def cmd_models() -> None:
    """Model management: list, load, delete saved models."""


@cmd_models.command("list")
@click.option("--dir", "model_dir", default="models", show_default=True,
              type=click.Path(path_type=Path),
              help="Directory to scan for saved models.")
def models_list(model_dir: Path) -> None:
    """List all saved models in a directory."""
    from lexicli.model_manager import ModelManager

    mgr = ModelManager(model_dir=model_dir)
    models = mgr.list_models()
    if not models:
        click.echo("No models found.")
        return
    for m in models:
        click.echo(f"  {m['name']:30s} type={m.get('type', '?'):12s} version={m.get('version', '?')}")


@cmd_models.command("delete")
@click.argument("name")
@click.option("--dir", "model_dir", default="models", show_default=True,
              type=click.Path(path_type=Path))
def models_delete(name: str, model_dir: Path) -> None:
    """Delete a saved model by name."""
    from lexicli.model_manager import ModelManager

    mgr = ModelManager(model_dir=model_dir)
    mgr.delete_model(name)
    click.echo(f"Model '{name}' deleted.")


# ---------------------------------------------------------------------------
# deploy
# ---------------------------------------------------------------------------

@cli.command("deploy")
@click.option("--model", "model_path",
              required=True, type=click.Path(exists=True, path_type=Path),
              help="Saved model file to serve.")
@click.option("--api-port", default=8080, show_default=True,
              help="Port for the FastAPI server.")
@click.option("--host", default="0.0.0.0", show_default=True,
              help="Host address to bind.")
@click.pass_context
def cmd_deploy(
    ctx: click.Context,
    model_path: Path,
    api_port: int,
    host: str,
) -> None:
    """Launch a FastAPI prediction server for a saved model."""
    from lexicli.api_server import APIServer

    logger.info(f"Starting API server on {host}:{api_port} with model '{model_path}'")
    server = APIServer(model_path=model_path, host=host, port=api_port)
    server.start()


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

class LexiCLI:
    """Programmatic wrapper around the Click CLI (for embedding / testing)."""

    def __init__(self, config_path: Optional[Path] = None, verbose: bool = False) -> None:
        self.config_path = config_path
        self.verbose = verbose

    def run(self, args: Optional[list] = None) -> None:
        """Invoke the CLI.  *args* defaults to ``sys.argv[1:]``."""
        cli(args=args, obj={})

    @staticmethod
    def parse_args(args: list) -> dict:
        """Parse raw arg list and return the Click context params as a dict."""
        with cli.make_context("lexicli", args, obj={}) as ctx:
            return ctx.params

    @staticmethod
    def dispatch(command: str, **kwargs: Any) -> None:  # type: ignore[name-defined]
        """Programmatically dispatch a named sub-command."""
        cmd = cli.commands.get(command)
        if cmd is None:
            raise ValueError(f"Unknown command: '{command}'")
        with cli.make_context("lexicli", [], obj={}) as parent_ctx:
            with cmd.make_context(command, [], parent=parent_ctx, **kwargs) as ctx:
                cmd.invoke(ctx)


def main() -> None:
    """Console-script entry point (``lexicli`` command)."""
    cli(obj={})


if __name__ == "__main__":
    main()
