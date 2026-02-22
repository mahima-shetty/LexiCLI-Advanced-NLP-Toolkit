"""FastAPI deployment server for serving NLP models.

Full implementation in Phase 7.  The stub here defines the interface
so that ``lexicli deploy`` dispatches correctly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional, Union

from lexicli.utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Pydantic request / response schemas
# ---------------------------------------------------------------------------

try:
    from pydantic import BaseModel

    class PredictionRequest(BaseModel):
        """Payload for the ``POST /predict`` endpoint."""
        documents: List[str]
        model_name: Optional[str] = None

    class PredictionResponse(BaseModel):
        """Response from the ``POST /predict`` endpoint."""
        predictions: List[Any]
        model_name: Optional[str] = None

except ImportError:
    # pydantic not installed — schemas unavailable (Phase 7 will require it)
    PredictionRequest = None  # type: ignore[assignment, misc]
    PredictionResponse = None  # type: ignore[assignment, misc]


# ---------------------------------------------------------------------------
# APIServer
# ---------------------------------------------------------------------------

class APIServer:
    """Wrap a saved model behind a FastAPI HTTP server.

    Parameters
    ----------
    model_path:
        Path to the model file to serve.
    host:
        Bind host (default ``"0.0.0.0"``).
    port:
        Bind port (default ``8080``).
    """

    def __init__(
        self,
        model_path: Union[str, Path],
        host: str = "0.0.0.0",
        port: int = 8080,
    ) -> None:
        self.model_path = Path(model_path)
        self.host = host
        self.port = port
        self._app = None
        self._model = None

    def _load_model(self) -> Any:
        if self._model is None:
            import joblib
            self._model = joblib.load(self.model_path)
            logger.info(f"Loaded model from '{self.model_path}'")
        return self._model

    def _build_app(self):
        """Construct and return the FastAPI application.

        Full endpoint implementation in Phase 7.
        """
        try:
            from fastapi import FastAPI, HTTPException
        except ImportError as exc:
            raise ImportError(
                "fastapi is required for deployment. "
                "Install with: pip install fastapi uvicorn"
            ) from exc

        model = self._load_model()
        app = FastAPI(
            title="LexiCLI Model Server",
            description="Serves NLP model predictions via REST API.",
            version="0.1.0",
        )

        @app.get("/health")
        async def health():
            return {"status": "ok", "model": str(self.model_path)}

        @app.post("/predict", response_model=PredictionResponse)
        async def predict(request: PredictionRequest):
            try:
                preds = model.predict(request.documents)
                return PredictionResponse(
                    predictions=preds,
                    model_name=request.model_name or self.model_path.stem,
                )
            except Exception as exc:
                raise HTTPException(status_code=500, detail=str(exc)) from exc

        return app

    def start(self) -> None:
        """Start the uvicorn server (blocking call).

        Phase 7 full implementation; the stub here launches the server so
        the CLI command works end-to-end once a model is saved.
        """
        try:
            import uvicorn
        except ImportError as exc:
            raise ImportError(
                "uvicorn is required to start the server. "
                "Install with: pip install 'uvicorn[standard]'"
            ) from exc

        self._app = self._build_app()
        logger.info(
            f"Starting LexiCLI API server at http://{self.host}:{self.port} "
            f"— model: '{self.model_path}'"
        )
        uvicorn.run(self._app, host=self.host, port=self.port)
