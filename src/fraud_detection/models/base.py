"""Classe de base abstraite pour tous les détecteurs d'anomalies."""

from __future__ import annotations

import abc
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import joblib
import numpy as np
from numpy.typing import NDArray
from sklearn.preprocessing import RobustScaler

logger = logging.getLogger(__name__)


class AnomalyDetector(abc.ABC):
    """Interface commune à tous les modèles."""

    name: str = "base"

    @abc.abstractmethod
    def fit(self, X: NDArray[np.float32]) -> AnomalyDetector:
        """Entraîne le modèle sur des données normales."""

    @abc.abstractmethod
    def score_samples(self, X: NDArray[np.float32]) -> NDArray[np.float32]:
        """Retourne un score d'anomalie ∈ [0, 1] pour chaque sample."""

    def set_preprocessor(
        self,
        scaler: RobustScaler,
        feature_names: Sequence[str],
    ) -> None:
        """Associe au modèle le scaler et l'ordre des features utilisés à l'entraînement."""
        self._preprocessor = scaler
        self._feature_names = tuple(feature_names)

    def set_threshold(self, threshold: float) -> None:
        """Enregistre le seuil calibré pour l'inférence."""
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Le seuil doit être compris entre 0 et 1.")
        self._threshold = float(threshold)

    @property
    def threshold(self) -> float | None:
        """Retourne le seuil enregistré, si disponible."""
        value = getattr(self, "_threshold", None)
        return cast(float | None, value)

    @property
    def feature_names(self) -> tuple[str, ...] | None:
        """Retourne les noms des features enregistrées, si disponibles."""
        names = getattr(self, "_feature_names", None)
        return cast(tuple[str, ...] | None, names)

    def _prepare_input(self, X: NDArray[np.float32]) -> NDArray[np.float32]:
        """Applique le prétraitement sauvegardé avant l'inférence."""
        scaler = getattr(self, "_preprocessor", None)
        if scaler is None:
            return X

        expected_features = len(self.feature_names or ())
        if expected_features and X.shape[1] != expected_features:
            raise ValueError(
                f"Nombre de features invalide : {X.shape[1]} reçu, "
                f"{expected_features} attendu."
            )

        return np.asarray(scaler.transform(X), dtype=np.float32)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        logger.info("Modèle sauvegardé → %s", path)

    @classmethod
    def load(cls, path: Path) -> AnomalyDetector:
        model = joblib.load(path)
        return cast(AnomalyDetector, model)
