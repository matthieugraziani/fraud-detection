"""Historique MLflow et détection des régressions de performance."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import mlflow
import pandas as pd

MONITORED_METRICS = ("auc_roc", "average_precision", "f1")


@dataclass(frozen=True)
class ModelRunBaseline:
    """Dernière exécution connue d'un modèle dans une expérience MLflow."""

    run_id: str
    metrics: dict[str, float]


@dataclass(frozen=True)
class PerformanceComparison:
    """Résultat de comparaison avec l'exécution précédente."""

    status: str
    regression_detected: bool
    deltas: dict[str, float]


def get_latest_model_run(
    experiment_name: str,
    model_name: str,
    dataset_fingerprint: str,
) -> ModelRunBaseline | None:
    """Retourne la dernière exécution du modèle sur le même dataset."""
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        return None

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=(
            f"tags.model_name = '{model_name}' "
            f"AND tags.dataset_fingerprint = '{dataset_fingerprint}'"
        ),
        order_by=["start_time DESC"],
        max_results=1,
    )
    if runs.empty:
        return None

    # pandas-stubs typent Series avec des scalaires autorisés ; l'annotation
    # Series[object] est donc invalide. L'indexation iloc conserve le type inféré.
    row = runs.iloc[0]
    metrics: dict[str, float] = {}
    for metric_name in MONITORED_METRICS:
        value = row.get(f"metrics.{metric_name}")
        if value is not None and pd.notna(value):
            metrics[metric_name] = float(value)

    return ModelRunBaseline(run_id=str(row["run_id"]), metrics=metrics)


def compare_performance(
    current_metrics: Mapping[str, float],
    baseline: ModelRunBaseline | None,
    tolerance: float = 0.05,
) -> PerformanceComparison:
    """Détecte une baisse relative supérieure à tolerance sur les métriques clés.

    Une régression est signalée si au moins une métrique suivie baisse de plus
    que la tolérance relative. La première exécution sert de référence initiale.
    """
    if not 0.0 <= tolerance < 1.0:
        raise ValueError("tolerance doit être comprise entre 0 inclus et 1 exclu.")

    if baseline is None:
        return PerformanceComparison(status="baseline", regression_detected=False, deltas={})

    deltas: dict[str, float] = {}
    regression_detected = False
    for metric_name in MONITORED_METRICS:
        if metric_name not in current_metrics or metric_name not in baseline.metrics:
            continue
        current_value = float(current_metrics[metric_name])
        baseline_value = baseline.metrics[metric_name]
        deltas[metric_name] = current_value - baseline_value
        relative_drop = (baseline_value - current_value) / max(abs(baseline_value), 1e-12)
        if relative_drop > tolerance:
            regression_detected = True

    status = "regression" if regression_detected else "stable"
    return PerformanceComparison(
        status=status,
        regression_detected=regression_detected,
        deltas=deltas,
    )
