"""Tests des comparaisons de performances entre exécutions MLflow."""

from __future__ import annotations

import pytest

from fraud_detection.tracking.performance import (
    ModelRunBaseline,
    compare_performance,
)


def test_first_model_run_is_used_as_baseline() -> None:
    comparison = compare_performance(
        {"auc_roc": 0.95, "average_precision": 0.8, "f1": 0.7},
        baseline=None,
    )

    assert comparison.status == "baseline"
    assert comparison.regression_detected is False
    assert comparison.deltas == {}


def test_stable_model_performance_does_not_trigger_regression() -> None:
    baseline = ModelRunBaseline(
        run_id="baseline-run",
        metrics={"auc_roc": 0.95, "average_precision": 0.8, "f1": 0.7},
    )

    comparison = compare_performance(
        {"auc_roc": 0.94, "average_precision": 0.79, "f1": 0.69},
        baseline,
        tolerance=0.05,
    )

    assert comparison.status == "stable"
    assert comparison.regression_detected is False
    assert comparison.deltas["auc_roc"] == pytest.approx(-0.01)


def test_significant_metric_drop_triggers_regression() -> None:
    baseline = ModelRunBaseline(
        run_id="baseline-run",
        metrics={"auc_roc": 0.95, "average_precision": 0.8, "f1": 0.7},
    )

    comparison = compare_performance(
        {"auc_roc": 0.8, "average_precision": 0.79, "f1": 0.69},
        baseline,
        tolerance=0.05,
    )

    assert comparison.status == "regression"
    assert comparison.regression_detected is True
    assert comparison.deltas["auc_roc"] == pytest.approx(-0.15)


def test_comparison_ignores_metrics_missing_from_one_run() -> None:
    baseline = ModelRunBaseline(run_id="baseline-run", metrics={"auc_roc": 0.9})

    comparison = compare_performance({"f1": 0.8}, baseline)

    assert comparison.status == "stable"
    assert comparison.deltas == {}


def test_comparison_rejects_invalid_tolerance() -> None:
    with pytest.raises(ValueError, match="tolerance"):
        compare_performance({"auc_roc": 0.9}, None, tolerance=1.0)
