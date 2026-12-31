"""Benchmark multi-modèles avec tracking MLflow.

Usage :
    python -m fraud_detection.evaluation.benchmark \
        --data data/raw/creditcard.csv \
        --target Class
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from importlib.metadata import PackageNotFoundError, version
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
from fraud_detection.tracking.performance import (
    compare_performance,
    get_latest_model_run,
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


def _resolve_model_version(model_version: str | None) -> str:
    """Utilise la version fournie ou celle du package installé."""
    if model_version:
        return model_version
    try:
        return version("fraud-detection")
    except PackageNotFoundError:
        return "unknown"


def _fingerprint_dataset(data_path: str | Path) -> str:
    """Calcule l'empreinte SHA-256 du CSV pour comparer des jeux identiques."""
    digest = hashlib.sha256()
    with Path(data_path).open("rb") as dataset_file:
        for chunk in iter(lambda: dataset_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_benchmark(
    data_path: str | Path,
    target_col: str,
    experiment_name: str = settings.mlflow_experiment,
    test_size: float = 0.2,
    validation_size: float = 0.2,
    model_version: str | None = None,
    regression_tolerance: float = 0.05,
    fail_on_regression: bool = False,
) -> pd.DataFrame:
    """Entraîne, évalue et compare les modèles à leur dernière exécution MLflow.

    Les seuils sont calibrés sur validation et les métriques finales sur test.
    La comparaison historique est limitée aux exécutions du même modèle et
    du même fichier de données (empreinte SHA-256 identique).
    """
    if not 0.0 <= regression_tolerance < 1.0:
        raise ValueError("regression_tolerance doit être comprise entre 0 inclus et 1 exclu.")

    resolved_version = _resolve_model_version(model_version)
    df, y = load_csv(data_path, target_col)
    if y is None:
        raise ValueError(f"Colonne cible '{target_col}' introuvable")

    dataset_fingerprint = _fingerprint_dataset(data_path)
    numeric_features = df.select_dtypes(include="number")
    feature_names = numeric_features.columns.tolist()
    X = numeric_features.values.astype(np.float32)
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
    X_train_scaled, _, scaler = normalize(X_train_normal)

    detectors: list[AnomalyDetector] = [
        IsolationForestDetector(),
        AutoencoderDetector(),
        LSTMAEDetector(),
    ]

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(experiment_name)

    results: list[dict[str, str | float]] = []
    regressed_models: list[str] = []
    for detector in detectors:
        logger.info("=== %s ===", detector.name)
        baseline = get_latest_model_run(
            experiment_name,
            detector.name,
            dataset_fingerprint,
        )

        with mlflow.start_run(run_name=detector.name):
            detector.fit(X_train_scaled)
            detector.set_preprocessor(scaler, feature_names)

            # Le modèle applique lui-même le scaler sauvegardé à toute entrée brute.
            # Le seuil est calibré sur validation, jamais sur le jeu de test.
            validation_scores = detector.score_samples(X_validation)
            threshold = find_best_threshold(y_validation, validation_scores)
            detector.set_threshold(threshold)

            # Le jeu de test intervient une seule fois pour l'évaluation finale.
            test_scores = detector.score_samples(X_test)
            metrics = evaluate(y_test, test_scores, threshold)
            comparison = compare_performance(
                metrics,
                baseline,
                tolerance=regression_tolerance,
            )

            mlflow.log_params(
                {
                    "model": detector.name,
                    "model_version": resolved_version,
                    "dataset_fingerprint": dataset_fingerprint,
                    "n_train": len(X_train_normal),
                    "n_validation": len(X_validation),
                    "n_test": len(X_test),
                    "threshold": threshold,
                    "regression_tolerance": regression_tolerance,
                }
            )
            mlflow.set_tags(
                {
                    "model_name": detector.name,
                    "model_version": resolved_version,
                    "dataset_fingerprint": dataset_fingerprint,
                    "performance_status": comparison.status,
                }
            )
            if baseline is not None:
                mlflow.set_tag("baseline_run_id", baseline.run_id)

            mlflow.log_metrics(metrics)
            mlflow.log_metrics({f"delta_{key}": value for key, value in comparison.deltas.items()})

            model_path = Path("models") / f"{detector.name}.pkl"
            detector.save(model_path)
            mlflow.log_artifact(str(model_path))

            result: dict[str, str | float] = {
                "model": detector.name,
                "model_version": resolved_version,
                "performance_status": comparison.status,
                "baseline_run_id": baseline.run_id if baseline is not None else "",
                **metrics,
            }
            result.update({f"delta_{key}": value for key, value in comparison.deltas.items()})
            results.append(result)

            if comparison.regression_detected:
                regressed_models.append(detector.name)

            logger.info(
                "%s — AUC-ROC=%.4f, AP=%.4f, F1=%.4f",
                comparison.status,
                metrics["auc_roc"],
                metrics["average_precision"],
                metrics["f1"],
            )

    df_results: pd.DataFrame = pd.DataFrame(results)
    df_results = df_results.set_index("model")

    print("\n=== Résultats benchmark ===")
    print(
        df_results[
            [
                "model_version",
                "performance_status",
                "auc_roc",
                "average_precision",
                "f1",
                "precision",
                "recall",
            ]
        ].to_string()
    )

    if fail_on_regression and regressed_models:
        names = ", ".join(regressed_models)
        raise RuntimeError(f"Régression de performance détectée pour : {names}")

    return df_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark de détection d'anomalies")
    parser.add_argument("--data", required=True, help="Chemin vers le CSV")
    parser.add_argument("--target", required=True, help="Nom de la colonne cible")
    parser.add_argument("--experiment", default=settings.mlflow_experiment)
    parser.add_argument("--model-version", default=None, help="Version à associer aux modèles")
    parser.add_argument(
        "--regression-tolerance",
        type=float,
        default=0.05,
        help="Baisse relative maximale tolérée avant alerte (défaut : 0.05)",
    )
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Retourne un code d'échec si une régression est détectée",
    )
    args = parser.parse_args()

    run_benchmark(
        args.data,
        args.target,
        args.experiment,
        model_version=args.model_version,
        regression_tolerance=args.regression_tolerance,
        fail_on_regression=args.fail_on_regression,
    )


if __name__ == "__main__":
    main()
