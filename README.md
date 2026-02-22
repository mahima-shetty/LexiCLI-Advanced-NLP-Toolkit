# LexiCLI — Advanced NLP Toolkit

LexiCLI is a Python command-line toolkit for advanced NLP tasks. Run text preprocessing, vectorization, word embeddings, classical ML classification, deep learning (LSTM/BERT), model management, and FastAPI deployment — all from your terminal, no GUI required.

## Features

| Command | Description |
|---|---|
| `lexicli preprocess` | Clean, tokenize, stem, or lemmatize raw text |
| `lexicli vectorize` | Bag-of-Words or TF-IDF vectorization |
| `lexicli embed` | Train Word2Vec / load GloVe embeddings |
| `lexicli visualize` | t-SNE plot of word embeddings |
| `lexicli classify` | Train SVM / Naive Bayes / Logistic classifier |
| `lexicli summarize` | Extractive text summarization (TextRank) |
| `lexicli topics` | LDA topic modeling |
| `lexicli ner` | Named Entity Recognition (spaCy / NLTK) |
| `lexicli train` | Train LSTM or BERT models |
| `lexicli models` | List, load, delete saved models |
| `lexicli deploy` | Serve any model via a FastAPI HTTP server |

## Installation

```bash
# Clone the repo
git clone https://github.com/msshe/LexiCLI-Advanced-NLP-Toolkit.git
cd LexiCLI-Advanced-NLP-Toolkit

# Install (editable mode recommended for development)
pip install -e .

# Optional: deep-learning extras (PyTorch + Hugging Face)
pip install -e ".[dl]"

# Development tools
pip install -e ".[dev]"
```

## Quick Start

```bash
# Preprocess a CSV file
lexicli preprocess --input data.csv --output clean.csv --steps clean,tokenize,lemmatize

# Vectorize preprocessed text
lexicli vectorize --input clean.csv --output matrix.pkl --method tfidf

# Train a text classifier
lexicli classify --input data.csv --model-type logistic --save clf.pkl

# Run NER on input text
lexicli ner --input docs.txt --backend spacy

# Deploy a saved model as an API
lexicli deploy --model clf.pkl --api-port 8080
# → POST http://localhost:8080/predict  {"documents": ["Hello world"]}

# Train a BERT model (requires pip install lexicli[dl])
lexicli train --model bert --task classification --input train.csv --save bert_model/
```

## Project Structure

```
lexicli/
├── cli.py            # CLI entry point (Click)
├── preprocessing.py  # Preprocessor class
├── vectorization.py  # Vectorizer class
├── embeddings.py     # Embedder class
├── classical_nlp.py  # Classifier, Summarizer, TopicModeler, NER
├── deep_learning.py  # DLModel (LSTM / BERT)
├── model_manager.py  # ModelManager + NLPModelMetadata
├── api_server.py     # APIServer (FastAPI)
└── utils.py          # Logging, config, data I/O
notebooks/            # Jupyter demo notebooks
tests/                # Unit + integration tests
requirements.txt
pyproject.toml
```

## Configuration

LexiCLI looks for a `lexicli.yaml` config file in the current directory or `~/.lexicli.yaml`:

```yaml
log_level: INFO
model_dir: models
data_dir: data
output_dir: output
```

Override with the `--config` flag:

```bash
lexicli --config my_config.yaml preprocess ...
```

## Development

```bash
# Run tests
pytest

# Run tests with coverage
pytest --cov=lexicli --cov-report=term-missing

# Lint
ruff check lexicli/ tests/
```

## Build Phases

| Phase | Status | Description |
|---|---|---|
| 1 | ✅ | Project scaffolding, CLI core, logging, config, data I/O |
| 2 | Planned | Preprocessing MVP + Vectorization |
| 3 | Planned | Embeddings & visualization |
| 4 | Planned | Classical NLP tasks |
| 5 | Planned | Deep Learning (LSTM / BERT) |
| 6 | Planned | Model management |
| 7 | Planned | FastAPI deployment |
| 8 | Planned | Docs, notebooks & v1.0.0 release |

## License

MIT — see [LICENSE](LICENSE).
