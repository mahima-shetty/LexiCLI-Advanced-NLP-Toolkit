"""Shared utilities: logging, config loading, and data I/O."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml

try:
    from rich.logging import RichHandler
    _RICH_AVAILABLE = True
except ImportError:
    _RICH_AVAILABLE = False

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def get_logger(name: str, level: Union[int, str] = logging.INFO) -> logging.Logger:
    """Return a named logger configured for LexiCLI.

    Uses ``RichHandler`` when *rich* is installed for coloured terminal output,
    falling back to a plain ``StreamHandler`` otherwise.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    if _RICH_AVAILABLE:
        handler: logging.Handler = RichHandler(
            rich_tracebacks=True,
            show_path=False,
            markup=True,
        )
        fmt = "%(message)s"
    else:
        handler = logging.StreamHandler(sys.stderr)
        fmt = "[%(asctime)s] %(levelname)s %(name)s — %(message)s"

    handler.setFormatter(logging.Formatter(fmt, datefmt="%H:%M:%S"))
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def set_log_level(level: Union[int, str]) -> None:
    """Set the log level for all LexiCLI loggers."""
    root = logging.getLogger("lexicli")
    root.setLevel(level)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

_DEFAULT_CONFIG: Dict[str, Any] = {
    "log_level": "INFO",
    "model_dir": "models",
    "data_dir": "data",
    "output_dir": "output",
}


def load_config(path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load a YAML config file, merging over defaults.

    If *path* is ``None`` the function looks for ``lexicli.yaml`` in the
    current working directory, then in the user home directory
    (``~/.lexicli.yaml``).  Missing files are silently ignored — defaults
    are returned instead.
    """
    config = dict(_DEFAULT_CONFIG)

    search: List[Path] = []
    if path is not None:
        search.append(Path(path))
    else:
        search.extend([
            Path.cwd() / "lexicli.yaml",
            Path.home() / ".lexicli.yaml",
        ])

    for cfg_path in search:
        if cfg_path.exists():
            with cfg_path.open("r", encoding="utf-8") as fh:
                user_cfg = yaml.safe_load(fh) or {}
            config.update(user_cfg)
            break

    return config


def save_config(config: Dict[str, Any], path: Union[str, Path]) -> None:
    """Persist a config dict to a YAML file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(config, fh, default_flow_style=False)


# ---------------------------------------------------------------------------
# Data I/O
# ---------------------------------------------------------------------------

def load_texts(
    path: Union[str, Path],
    text_column: str = "text",
    label_column: Optional[str] = "label",
    encoding: str = "utf-8",
) -> tuple:
    """Load texts (and optional labels) from a CSV file or a plain text file.

    CSV files
    ---------
    Expects at minimum a column named *text_column* (default ``"text"``).
    If *label_column* is present in the file it is returned as the second
    element; otherwise the second element is ``None``.

    Plain text files
    ----------------
    Each non-empty line becomes one document.  Labels are always ``None``.

    Returns
    -------
    tuple[list[str], list | None]
        A 2-tuple ``(texts, labels)``.
    """
    import pandas as pd  # local import — optional heavy dep

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path, encoding=encoding)
        if text_column not in df.columns:
            raise ValueError(
                f"Column '{text_column}' not found in {path}. "
                f"Available columns: {list(df.columns)}"
            )
        texts: List[str] = df[text_column].fillna("").astype(str).tolist()
        labels = (
            df[label_column].tolist()
            if label_column and label_column in df.columns
            else None
        )
    elif suffix in {".txt", ".text"}:
        with path.open("r", encoding=encoding) as fh:
            texts = [line.rstrip("\n") for line in fh if line.strip()]
        labels = None
    else:
        raise ValueError(
            f"Unsupported file format '{suffix}'. Supported: .csv, .txt"
        )

    return texts, labels


def save_texts(
    texts: List[str],
    path: Union[str, Path],
    labels: Optional[List] = None,
    text_column: str = "text",
    label_column: str = "label",
    encoding: str = "utf-8",
) -> None:
    """Save texts (and optional labels) to a CSV or plain text file.

    The output format is inferred from the file extension.
    """
    import pandas as pd

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    suffix = path.suffix.lower()
    if suffix == ".csv":
        data: Dict[str, Any] = {text_column: texts}
        if labels is not None:
            data[label_column] = labels
        pd.DataFrame(data).to_csv(path, index=False, encoding=encoding)
    elif suffix in {".txt", ".text"}:
        with path.open("w", encoding=encoding) as fh:
            fh.write("\n".join(texts))
    else:
        raise ValueError(
            f"Unsupported output format '{suffix}'. Supported: .csv, .txt"
        )


def ensure_dir(path: Union[str, Path]) -> Path:
    """Create *path* and all parents if they do not exist; return the Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
