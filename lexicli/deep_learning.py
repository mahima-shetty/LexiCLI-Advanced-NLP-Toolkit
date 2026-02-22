"""Deep Learning module — LSTM and BERT wrappers.

Full implementation in Phase 5.  These stubs define the public interface
used by the CLI so that ``lexicli train --model lstm`` dispatches correctly
even before the training logic is in place.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from lexicli.utils import get_logger

logger = get_logger(__name__)


class DLModel:
    """Wrapper around LSTM (PyTorch / TF-Keras) and BERT (Hugging Face).

    Parameters
    ----------
    model_type:
        ``"lstm"`` or ``"bert"``.
    task:
        ``"classification"`` or ``"ner"``.
    epochs:
        Number of training epochs.
    batch_size:
        Mini-batch size.
    learning_rate:
        Optimizer learning rate.
    """

    _MODEL_TYPES = {"lstm", "bert"}
    _TASKS = {"classification", "ner"}

    def __init__(
        self,
        model_type: str = "lstm",
        task: str = "classification",
        epochs: int = 3,
        batch_size: int = 32,
        learning_rate: float = 2e-5,
        **kwargs,
    ) -> None:
        if model_type not in self._MODEL_TYPES:
            raise ValueError(f"model_type must be one of {self._MODEL_TYPES}")
        if task not in self._TASKS:
            raise ValueError(f"task must be one of {self._TASKS}")
        self.model_type = model_type
        self.task = task
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self._extra_kwargs = kwargs
        self._model = None
        self._tokenizer = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self, texts: List[str], labels: List) -> Dict[str, Any]:
        """Train the model on *texts* / *labels*.

        Phase 5 implementation; raises ``NotImplementedError`` in Phase 1.
        """
        raise NotImplementedError(
            f"DLModel.train() for '{self.model_type}' is implemented in Phase 5. "
            "Install the deep-learning extras: pip install lexicli[dl]"
        )

    def predict(self, texts: List[str]) -> List:
        """Run inference on *texts*.

        Phase 5 implementation; raises ``NotImplementedError`` in Phase 1.
        """
        raise NotImplementedError(
            "DLModel.predict() is implemented in Phase 5."
        )

    def save(self, path: Union[str, Path]) -> None:
        """Persist the model to *path*.

        Phase 5 implementation; raises ``NotImplementedError`` in Phase 1.
        """
        raise NotImplementedError(
            "DLModel.save() is implemented in Phase 5."
        )

    @classmethod
    def load(cls, path: Union[str, Path]) -> "DLModel":
        """Load a saved model from *path*.

        Phase 5 implementation; raises ``NotImplementedError`` in Phase 1.
        """
        raise NotImplementedError(
            "DLModel.load() is implemented in Phase 5."
        )

    def __repr__(self) -> str:
        return (
            f"DLModel(model_type={self.model_type!r}, task={self.task!r}, "
            f"epochs={self.epochs}, batch_size={self.batch_size})"
        )
