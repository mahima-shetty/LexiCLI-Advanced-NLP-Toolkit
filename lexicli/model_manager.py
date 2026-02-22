"""Model management — save, load, version, list, and delete NLP models.

Full versioning and metadata features implemented in Phase 6.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from lexicli.utils import get_logger

logger = get_logger(__name__)

_METADATA_FILENAME = "lexicli_model_metadata.json"


class NLPModelMetadata:
    """Lightweight metadata container attached to every saved model."""

    def __init__(
        self,
        name: str,
        model_type: str,
        task: Optional[str] = None,
        version: str = "1.0.0",
        params: Optional[Dict[str, Any]] = None,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.name = name
        self.model_type = model_type
        self.task = task
        self.version = version
        self.params = params or {}
        self.metrics = metrics or {}
        self.created_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "type": self.model_type,
            "task": self.task,
            "version": self.version,
            "params": self.params,
            "metrics": self.metrics,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "NLPModelMetadata":
        meta = cls(
            name=data["name"],
            model_type=data["type"],
            task=data.get("task"),
            version=data.get("version", "1.0.0"),
            params=data.get("params", {}),
            metrics=data.get("metrics", {}),
        )
        meta.created_at = data.get("created_at", meta.created_at)
        return meta


class ModelManager:
    """Save, load, list, and delete versioned NLP models.

    Parameters
    ----------
    model_dir:
        Root directory where models are stored.  Created automatically if
        it does not exist.
    """

    def __init__(self, model_dir: Union[str, Path] = "models") -> None:
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def save_model(
        self,
        model: Any,
        name: str,
        metadata: Optional[NLPModelMetadata] = None,
        *,
        overwrite: bool = True,
    ) -> Path:
        """Save *model* to ``<model_dir>/<name>.pkl`` with metadata.

        Uses ``joblib`` by default; torch models (``nn.Module`` subclasses)
        are saved with ``torch.save`` in Phase 6.
        """
        import joblib

        model_path = self.model_dir / f"{name}.pkl"
        if model_path.exists() and not overwrite:
            raise FileExistsError(
                f"Model '{name}' already exists at '{model_path}'. "
                "Pass overwrite=True to replace it."
            )

        joblib.dump(model, model_path)

        if metadata is None:
            metadata = NLPModelMetadata(name=name, model_type=type(model).__name__)
        self._save_metadata(name, metadata)

        logger.info(f"Model '{name}' saved to '{model_path}'")
        return model_path

    def load_model(self, name: str) -> Any:
        """Load and return the model saved under *name*."""
        import joblib

        model_path = self.model_dir / f"{name}.pkl"
        if not model_path.exists():
            raise FileNotFoundError(f"No model named '{name}' found in '{self.model_dir}'")

        model = joblib.load(model_path)
        logger.info(f"Model '{name}' loaded from '{model_path}'")
        return model

    def list_models(self) -> List[Dict[str, Any]]:
        """Return metadata dicts for all saved models in *model_dir*."""
        results = []
        for pkl_file in sorted(self.model_dir.glob("*.pkl")):
            name = pkl_file.stem
            meta_dict = self._load_metadata(name)
            if meta_dict is None:
                meta_dict = {"name": name, "type": "unknown", "version": "?"}
            results.append(meta_dict)
        return results

    def delete_model(self, name: str) -> None:
        """Remove the model file and its metadata."""
        model_path = self.model_dir / f"{name}.pkl"
        meta_path = self.model_dir / f"{name}.meta.json"

        if not model_path.exists():
            raise FileNotFoundError(f"No model named '{name}' in '{self.model_dir}'")

        model_path.unlink()
        if meta_path.exists():
            meta_path.unlink()
        logger.info(f"Model '{name}' deleted")

    # ------------------------------------------------------------------
    # Metadata helpers
    # ------------------------------------------------------------------

    def _metadata_path(self, name: str) -> Path:
        return self.model_dir / f"{name}.meta.json"

    def _save_metadata(self, name: str, metadata: NLPModelMetadata) -> None:
        path = self._metadata_path(name)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(metadata.to_dict(), fh, indent=2)

    def _load_metadata(self, name: str) -> Optional[Dict[str, Any]]:
        path = self._metadata_path(name)
        if not path.exists():
            return None
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
