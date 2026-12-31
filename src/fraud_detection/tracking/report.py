"""Rapport CLI de l'historique des performances MLflow."""

from __future__ import annotations

import argparse
from pathlib import Path

import mlflow
import pandas as pd

from fraud_detection.config import settings

REPORT_COLUMNS = {
    "start_time": "date",
    "tags.model_name": "model",
    "tags.model_version": "version",
    "metrics.auc_roc": "auc_roc",
    "metrics.average_precision": "average_precision",
    "metrics.f1": "f1",
    "tags.performance_status": "status",
    "run_id": "run_id",
}


def load_performance_history(experiment_name: str) -> pd.DataFrame:
    """Charge l'historique des runs d'une expérience MLflow."""
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"Expérience MLflow introuvable : {experiment_name}")

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["start_time DESC"],
    )
    if runs.empty:
        empty_history: pd.DataFrame = pd.DataFrame(
            columns=list(REPORT_COLUMNS.values())
        )
        return empty_history

    available = [column for column in REPORT_COLUMNS if column in runs.columns]
    history: pd.DataFrame = runs[available].rename(columns=REPORT_COLUMNS)
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="Historique des performances MLflow")
    parser.add_argument("--experiment", default=settings.mlflow_experiment)
    parser.add_argument(
        "--output",
        type=Path,
        help="Chemin CSV facultatif pour exporter l'historique",
    )
    args = parser.parse_args()

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    history = load_performance_history(args.experiment)
    if history.empty:
        print(f"Aucune exécution trouvée pour l'expérience '{args.experiment}'.")
        return

    print(history.to_string(index=False))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        history.to_csv(args.output, index=False)
        print(f"Historique exporté : {args.output}")


if __name__ == "__main__":
    main()
