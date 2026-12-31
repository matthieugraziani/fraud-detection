"""Métriques d'évaluation pour la détection d'anomalies."""

from __future__ import annotations

import logging

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


def _validate_inputs(
    y_true: NDArray[np.int32],
    scores: NDArray[np.float32],
) -> None:
    """Valide les labels et scores avant tout calcul de métriques."""
    if y_true.ndim != 1 or scores.ndim != 1:
        raise ValueError("y_true et scores doivent être des tableaux 1D.")
    if len(y_true) != len(scores):
        raise ValueError("y_true et scores doivent avoir la même longueur.")
    if len(y_true) == 0:
        raise ValueError("Les données d'évaluation ne peuvent pas être vides.")
    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Les labels doivent être binaires (0 ou 1).")
    if set(np.unique(y_true).tolist()) != {0, 1}:
        raise ValueError("Les labels doivent contenir les deux classes 0 et 1.")
    if not np.isfinite(scores).all():
        raise ValueError("Les scores doivent être des valeurs finies.")
    if ((scores < 0.0) | (scores > 1.0)).any():
        raise ValueError("Les scores doivent être compris entre 0 et 1.")


def evaluate(
    y_true: NDArray[np.int32],
    scores: NDArray[np.float32],
    threshold: float,
) -> dict[str, float]:
    """Calcule les métriques principales et les indicateurs de robustesse.

    Args:
        y_true: labels binaires (1 = anomalie, 0 = normal)
        scores: scores d'anomalie compris entre 0 et 1
        threshold: seuil de classification compris entre 0 et 1

    Returns:
        Métriques de classification, matrice de confusion et indicateurs
        adaptés aux jeux de données déséquilibrés.
    """
    _validate_inputs(y_true, scores)
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold doit être une valeur finie comprise entre 0 et 1.")

    y_pred = (scores >= threshold).astype(np.int32)
    true_positives = int(np.sum((y_pred == 1) & (y_true == 1)))
    false_positives = int(np.sum((y_pred == 1) & (y_true == 0)))
    true_negatives = int(np.sum((y_pred == 0) & (y_true == 0)))
    false_negatives = int(np.sum((y_pred == 0) & (y_true == 1)))

    precision = true_positives / max(true_positives + false_positives, 1)
    recall = true_positives / max(true_positives + false_negatives, 1)
    specificity = true_negatives / max(true_negatives + false_positives, 1)
    false_positive_rate = false_positives / max(
        false_positives + true_negatives,
        1,
    )

    return {
        "auc_roc": float(roc_auc_score(y_true, scores)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "false_positive_rate": float(false_positive_rate),
        "balanced_accuracy": float((recall + specificity) / 2.0),
        "threshold": float(threshold),
        "true_positives": float(true_positives),
        "false_positives": float(false_positives),
        "true_negatives": float(true_negatives),
        "false_negatives": float(false_negatives),
        "n_anomalies_detected": float(y_pred.sum()),
        "n_anomalies_true": float(y_true.sum()),
    }


def find_best_threshold(
    y_true: NDArray[np.int32],
    scores: NDArray[np.float32],
    metric: str = "f1",
) -> float:
    """Cherche le seuil optimal sur la courbe precision-recall.

    Args:
        y_true: labels binaires
        scores: scores d'anomalie compris entre 0 et 1
        metric: 'f1' (défaut) ou 'f0.5' (favorise la précision)

    Returns:
        Seuil optimal
    """
    _validate_inputs(y_true, scores)
    if metric not in {"f1", "f0.5"}:
        raise ValueError("metric doit être 'f1' ou 'f0.5'.")

    precisions, recalls, thresholds = precision_recall_curve(y_true, scores)

    beta = 1.0 if metric == "f1" else 0.5
    beta2 = beta**2

    with np.errstate(divide="ignore", invalid="ignore"):
        f_scores = np.where(
            (precisions[:-1] + recalls[:-1]) > 0,
            (1 + beta2) * precisions[:-1] * recalls[:-1] / (beta2 * precisions[:-1] + recalls[:-1]),
            0.0,
        )

    best_idx = int(np.argmax(f_scores))
    best_threshold = float(thresholds[best_idx])

    logger.info(
        "Seuil optimal (max %s) : %.4f → précision=%.3f, rappel=%.3f, f1=%.3f",
        metric,
        best_threshold,
        precisions[best_idx],
        recalls[best_idx],
        f_scores[best_idx],
    )
    return best_threshold
