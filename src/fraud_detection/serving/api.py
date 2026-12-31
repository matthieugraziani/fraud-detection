"""API REST FastAPI pour la détection d'anomalies en temps réel."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from fraud_detection.config import settings
from fraud_detection.models.base import AnomalyDetector

logger = logging.getLogger(__name__)


class PredictRequest(BaseModel):
    """Corps de la requête de prédiction."""

    features: list[list[float]] = Field(
        ...,
        min_length=1,
        description="Matrice de features — shape (n_samples, n_features)",
        examples=[[[0.1, -1.2, 0.8, 0.3]]],
    )
    model_name: str = Field(default="isolation_forest", description="Modèle à utiliser")


class PredictResponse(BaseModel):
    """Réponse de l'API."""

    scores: list[float] = Field(..., description="Score d'anomalie ∈ [0, 1]")
    labels: list[int] = Field(..., description="1 = anomalie, 0 = normal")
    threshold: float = Field(..., description="Seuil appliqué")
    model: str


class HealthResponse(BaseModel):
    status: str
    models_loaded: list[str]


_model_cache: dict[str, AnomalyDetector] = {}
_thresholds: dict[str, float] = {}


def _load_model(name: str) -> AnomalyDetector:
    """Charge un modèle depuis le disque (lazy loading avec cache)."""
    if name not in _model_cache:
        path = Path("models") / f"{name}.pkl"
        if not path.exists():
            raise FileNotFoundError(f"Modèle introuvable : {path}")
        _model_cache[name] = AnomalyDetector.load(path)
        logger.info("Modèle '%s' chargé en cache", name)
    return _model_cache[name]


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Charge les modèles disponibles au démarrage."""
    for name in ("isolation_forest", "autoencoder", "lstm_ae"):
        try:
            model = _load_model(name)
            if model.threshold is not None:
                saved_threshold = model.threshold
            else:
                saved_threshold = settings.default_threshold
            _thresholds.setdefault(name, saved_threshold)
        except FileNotFoundError:
            logger.warning("Modèle '%s' non disponible (lancer le benchmark d'abord)", name)
    logger.info("API prête — modèles chargés : %s", list(_model_cache))
    yield


app = FastAPI(
    title="Fraud Detection API",
    description="Détection d'anomalies — Isolation Forest, Autoencoder, LSTM-AE",
    version="0.1.1",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["monitoring"])
def health() -> HealthResponse:
    return HealthResponse(status="ok", models_loaded=list(_model_cache))


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
def predict(req: PredictRequest) -> PredictResponse:
    """Prédit les anomalies pour un batch de samples."""
    try:
        model = _load_model(req.model_name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if model.feature_names is None:
        raise HTTPException(
            status_code=409,
            detail=(
                "Ce modèle ne contient pas le prétraitement sauvegardé. "
                "Relancez le benchmark pour générer un artefact compatible."
            ),
        )

    X = np.asarray(req.features, dtype=np.float32)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise HTTPException(status_code=422, detail="features doit être une matrice 2D non vide")
    if not np.isfinite(X).all():
        raise HTTPException(status_code=422, detail="features contient des valeurs non finies")

    saved_threshold = model.threshold if model.threshold is not None else settings.default_threshold
    threshold = _thresholds.get(req.model_name, saved_threshold)
    try:
        scores = model.score_samples(X).tolist()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    labels = [int(score >= threshold) for score in scores]

    return PredictResponse(
        scores=scores,
        labels=labels,
        threshold=threshold,
        model=req.model_name,
    )


@app.post("/threshold/{model_name}", tags=["configuration"])
def update_threshold(
    model_name: str,
    threshold: float = Query(..., ge=0.0, le=1.0),
) -> dict[str, str]:
    """Met à jour le seuil de classification d'un modèle."""
    if model_name not in _model_cache:
        raise HTTPException(status_code=404, detail=f"Modèle '{model_name}' non chargé")
    _thresholds[model_name] = threshold
    return {"message": f"Seuil de '{model_name}' mis à jour : {threshold}"}


def run() -> None:
    uvicorn.run(
        "fraud_detection.serving.api:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
    )


if __name__ == "__main__":
    run()
