""""Tests de non-régression pour l'évaluation et le découpage du benchmark."""

from __future__ import annotations

import numpy as np
import pytest

from fraud_detection.evaluation.benchmark import _split_dataset
from fraud_detection.evaluation.metrics import evaluate, find_best_threshold


@pytest.fixture
def labeled_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    normal = rng.normal(0.0, 1.0, size=(160, 4))
    anomalies = rng.normal(5.0, 1.0, size=(40, 4))
    X = np.vstack((normal, anomalies)).astype(np.float32)
    y = np.concatenate((np.zeros(len(normal)), np.ones(len(anomalies)))).astype(np.int32)
    return X, y


def test_split_dataset_returns_disjoint_train_validation_and_test(
    labeled_data: tuple[np.ndarray, np.ndarray],
) -> None:
    X, y = labeled_data

    X_train, X_validation, y_validation, X_test, y_test = _split_dataset(
        X,
        y,
        test_size=0.2,
        validation_size=0.2,
        random_state=42,
    )

    train_ids = set(X_train[:, 0].tolist())
    validation_ids = set(X_validation[:, 0].tolist())
    test_ids = set(X_test[:, 0].tolist())

    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)
    assert len(X_train) > 0
    assert set(np.unique(y_validation)) == {0, 1}
    assert set(np.unique(y_test)) == {0, 1}


def test_split_dataset_trains_only_on_normal_observations(
    labeled_data: tuple[np.ndarray, np.ndarray],
) -> None:
    X, y = labeled_data

    X_train, _, _, _, _ = _split_dataset(
        X,
        y,
        test_size=0.2,
        validation_size=0.2,
        random_state=42,
    )

    normal_rows = {tuple(row) for row in X[y == 0]}
    assert all(tuple(row) in normal_rows for row in X_train)


@pytest.mark.parametrize(
    ("test_size", "validation_size"),
    [(0.0, 0.2), (1.0, 0.2), (0.2, 0.0), (0.2, 1.0)],
)
def test_split_dataset_rejects_invalid_split_sizes(
    labeled_data: tuple[np.ndarray, np.ndarray],
    test_size: float,
    validation_size: float,
) -> None:
    X, y = labeled_data

    with pytest.raises(ValueError):
        _split_dataset(X, y, test_size, validation_size, random_state=42)


def test_split_dataset_rejects_single_class_target() -> None:
    X = np.ones((20, 3), dtype=np.float32)
    y = np.zeros(20, dtype=np.int32)

    with pytest.raises(ValueError, match="deux classes"):
        _split_dataset(X, y, 0.2, 0.2, random_state=42)


def test_threshold_is_selected_from_validation_scores() -> None:
    y_validation = np.array([0, 0, 1, 1], dtype=np.int32)
    validation_scores = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float32)

    threshold = find_best_threshold(y_validation, validation_scores)

    assert 0.2 < threshold <= 0.9


def test_evaluate_reports_metrics_for_held_out_test_data() -> None:
    y_test = np.array([0, 0, 1, 1], dtype=np.int32)
    test_scores = np.array([0.1, 0.3, 0.7, 0.9], dtype=np.float32)

    metrics = evaluate(y_test, test_scores, threshold=0.5)

    assert metrics["auc_roc"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)
    assert metrics["n_anomalies_true"] == 2
    assert metrics["specificity"] == pytest.approx(1.0)
    assert metrics["balanced_accuracy"] == pytest.approx(1.0)
    assert metrics["false_positive_rate"] == pytest.approx(0.0)


def test_evaluate_reports_confusion_matrix_and_imbalance_metrics() -> None:
    y_true = np.array([0, 0, 0, 1, 1], dtype=np.int32)
    scores = np.array([0.1, 0.8, 0.2, 0.9, 0.4], dtype=np.float32)

    metrics = evaluate(y_true, scores, threshold=0.5)

    assert metrics["true_positives"] == 1
    assert metrics["false_positives"] == 1
    assert metrics["true_negatives"] == 2
    assert metrics["false_negatives"] == 1
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["specificity"] == pytest.approx(2 / 3)
    assert metrics["false_positive_rate"] == pytest.approx(1 / 3)
    assert metrics["balanced_accuracy"] == pytest.approx(7 / 12)


@pytest.mark.parametrize(
    ("y_true", "scores", "threshold", "message"),
    [
        (np.array([0, 1]), np.array([0.2]), 0.5, "même longueur"),
        (np.array([0, 2]), np.array([0.2, 0.8]), 0.5, "binaires"),
        (np.array([0, 1]), np.array([0.2, np.nan]), 0.5, "finies"),
        (np.array([0, 1]), np.array([-0.1, 0.8]), 0.5, "compris"),
        (np.array([0, 1]), np.array([0.2, 0.8]), np.inf, "valeur finie"),
    ],
)
def test_evaluate_rejects_invalid_inputs(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        evaluate(
            y_true.astype(np.int32),
            scores.astype(np.float32),
            threshold,
        )


def test_evaluate_rejects_single_class_labels() -> None:
    y_true = np.array([0, 0, 0], dtype=np.int32)
    scores = np.array([0.1, 0.2, 0.3], dtype=np.float32)

    with pytest.raises(ValueError, match="deux classes"):
        evaluate(y_true, scores, threshold=0.5)


def test_find_best_threshold_rejects_unknown_metric() -> None:
    y_true = np.array([0, 0, 1, 1], dtype=np.int32)
    scores = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float32)

    with pytest.raises(ValueError, match="f1"):
        find_best_threshold(y_true, scores, metric="accuracy")
"