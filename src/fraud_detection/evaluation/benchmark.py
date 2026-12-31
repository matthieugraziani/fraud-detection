"""Benchmark multi-modèles avec tracking MLflow.

Usage :
    python -m fraud_detection.evaluation.benchmark \
        --data data/raw/creditcard.csv \
        --target Class
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.model_selection import train_test_split

from fraud_detection.config import settings
from fraud_detection.data.features import normalize
from fraud_detection.data.loader import load_csv
from fraud_detection.evaluation.metrics import (
    evaluate,
    find_best_threshold,
)
from fraud_detection.models import (
    AnomalyDetector,
    AutoencoderDetector,
    IsolationForestDetector,
    LSTMAEDetector,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def _split_dataset(
    X: NDArray[np.float32],
    y: NDArray[np.int32],
    test_size: float,
    validation_size: float,
    random_state: int,
) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.int32],
    NDArray[np.float32],
    NDArray[np.int32],
]:
    """Sépare les données en train, validation et test stratifiés.

    validation_size représente la proportion du jeu train+validation.
    Seules les observations normales du jeu train sont retournées pour
    l'apprentissage non supervisé.
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size doit être compris entre 0 et 1.")
    if not 0.0 < validation_size < 1.0:
        raise ValueError("validation_size doit être compris entre 0 et 1.")
    if set(np.unique(y).tolist()) != {0, 1}:
        raise ValueError("La cible doit contenir les deux classes 0 (normal) et 1 (anomalie).")

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_train_val,
        y_train_val,
        test_size=validation_size,
        random_state=random_state,
        stratify=y_train_val,
    )

    X_train_normal = X_train[y_train == 0]
    if len(X_train_normal) == 0:
        raise ValueError("Aucune observation normale disponible pour entraîner les modèles.")

    return X_train_normal, X_validation, y_validation, X_test, y_test


def run_benchmark(
    data_path: str | Path,
    target_col: str,
    experiment_name: str = settings.mlflow_experiment,
    test_size: float = 0.2,
    validation_size: float = 0.2,
) -> pd.DataFrame:
    """Entraîne sur train, calibre le seuil sur validation et évalue sur test.

    Returns:
        DataFrame de comparaison des résultats
    """
    df, y = load_csv(data_path, target_col)
    if y is None:
        raise ValueError(f"Colonne cible '{target_col}' introuvable")

    X = df.select_dtypes(include="number").values.astype(np.float32)
    y_np: NDArray[np.int32] = np.asarray(y.to_numpy(), dtype=np.int32)

    (
        X_train_normal,
        X_validation,
        y_validation,
        X_test,
        y_test,
    ) = _split_dataset(
        X,
        y_np,
        test_size=test_size,
        validation_size=validation_size,
        random_state=settings.seed,
    )

    # Le scaler est ajusté exclusivement sur les observations normales du train.
    X_train_scaled, X_validation_scaled, scaler = normalize(X_train_normal, X_validation)
    assert X_validation_scaled is not None
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    detectors: list[AnomalyDetector] = [
        IsolationForestDetector(),
        AutoencoderDetector(),
        LSTMAEDetector(),
    ]

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(experiment_name)

    results = []
    for detector in detectors:
        logger.info("=== %s ===", detector.name)
        with mlflow.start_run(run_name=detector.name):
            detector.fit(X_train_scaled)

            # Le seuil est calibré sur validation, jamais sur le jeu de test.
            validation_scores = detector.score_samples(X_validation_scaled)
            threshold = find_best_threshold(y_validation, validation_scores)

            # Le jeu de test intervient une seule fois pour l'évaluation finale.
            test_scores = detector.score_samples(X_test_scaled)
            metrics = evaluate(y_test, test_scores, threshold)

            mlflow.log_params(
                {
                    "model": detector.name,
                    "n_train": len(X_train_normal),
                    "n_validation": len(X_validation),
                    "n_test": len(X_test),
                    "threshold": threshold,
                }
            )
            mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, float)})

            model_path = Path("models") / f"{detector.name}.pkl"
            detector.save(model_path)
            mlflow.log_artifact(str(model_path))

            results.append({"model": detector.name, **metrics})
            logger.info(
                "AUC-ROC=%.4f, AP=%.4f, F1=%.4f",
                metrics["auc_roc"],
                metrics["average_precision"],
                metrics["f1"],
            )

    df_results: pd.DataFrame = pd.DataFrame(results)
    df_results = df_results.set_index("model")

    print("\n=== Résultats benchmark ===")
    print(df_results[["auc_roc", "average_precision", "f1", "precision", "recall"]].to_string())

    return df_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark de détection d'anomalies")
    parser.add_argument("--data", required=True, help="Chemin vers le CSV")
    parser.add_argument("--target", required=True, help="Nom de la colonne cible")
    parser.add_argument("--experiment", default=settings.mlflow_experiment)
    args = parser.parse_args()

    run_benchmark(args.data, args.target, args.experiment)


if __name__ == "__main__":
    main()
