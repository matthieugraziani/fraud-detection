"""Tests des modèles de détection d'anomalies."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.preprocessing import RobustScaler

from fraud_detection.models import (
    AutoencoderDetector,
    IsolationForestDetector,
    LSTMAEDetector,
)


@pytest.fixture
def normal_data() -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.standard_normal((300, 10)).astype(np.float32)


@pytest.fixture
def test_data() -> np.ndarray:
    rng = np.random.default_rng(0)
    normal = rng.standard_normal((90, 10))
    anomalies = rng.standard_normal((10, 10)) * 5 + 10
    return np.vstack([normal, anomalies]).astype(np.float32)


def _assert_score_contract(scores: np.ndarray, expected_size: int) -> None:
    assert scores.shape == (expected_size,)
    assert np.issubdtype(scores.dtype, np.floating)
    assert np.all(np.isfinite(scores))
    assert np.all(scores >= 0.0)
    assert np.all(scores <= 1.0)


class TestIsolationForest:
    def test_fit_returns_self(self, normal_data: np.ndarray) -> None:
        model = IsolationForestDetector(n_estimators=10)
        assert model.fit(normal_data) is model

    def test_scores_follow_contract(self, normal_data: np.ndarray, test_data: np.ndarray) -> None:
        model = IsolationForestDetector(n_estimators=10).fit(normal_data)
        _assert_score_contract(model.score_samples(test_data), len(test_data))

    def test_not_fitted_raises(self, test_data: np.ndarray) -> None:
        with pytest.raises(RuntimeError, match="fit"):
            IsolationForestDetector().score_samples(test_data)

    def test_anomalies_have_higher_mean_score(self, normal_data: np.ndarray) -> None:
        rng = np.random.default_rng(1)
        anomalies = (rng.standard_normal((20, 10)) * 5 + 10).astype(np.float32)
        model = IsolationForestDetector(n_estimators=50).fit(normal_data)

        score_normal = model.score_samples(normal_data[:50]).mean()
        score_anomaly = model.score_samples(anomalies).mean()
        assert score_anomaly > score_normal

    def test_save_and_load_preserves_scores(
        self, normal_data: np.ndarray, test_data: np.ndarray, tmp_path: Path
    ) -> None:
        model = IsolationForestDetector(n_estimators=10).fit(normal_data)
        expected = model.score_samples(test_data)
        path = tmp_path / "isolation_forest.joblib"

        model.save(path)
        loaded = IsolationForestDetector.load(path)

        np.testing.assert_allclose(loaded.score_samples(test_data), expected)


class TestAutoencoder:
    def test_fit_and_scores_follow_contract(
        self, normal_data: np.ndarray, test_data: np.ndarray
    ) -> None:
        model = AutoencoderDetector(epochs=2, batch_size=64).fit(normal_data)
        _assert_score_contract(model.score_samples(test_data), len(test_data))

    def test_not_fitted_raises(self, test_data: np.ndarray) -> None:
        with pytest.raises(RuntimeError, match="fit"):
            AutoencoderDetector().score_samples(test_data)

    def test_save_and_load_preserves_scores(
        self,
        normal_data: np.ndarray,
        test_data: np.ndarray,
        tmp_path: Path,
    ) -> None:
        model = AutoencoderDetector(epochs=2, batch_size=64).fit(normal_data)
        expected = model.score_samples(test_data)
        path = tmp_path / "autoencoder.joblib"

        model.save(path)
        loaded = AutoencoderDetector.load(path)

        np.testing.assert_allclose(loaded.score_samples(test_data), expected)


class TestLSTMAE:
    def test_fit_and_scores_follow_contract(self, normal_data: np.ndarray) -> None:
        model = LSTMAEDetector(seq_len=5, epochs=2, batch_size=32).fit(normal_data)
        _assert_score_contract(model.score_samples(normal_data), len(normal_data))

    def test_not_fitted_raises(self, normal_data: np.ndarray) -> None:
        with pytest.raises(RuntimeError, match="fit"):
            LSTMAEDetector(seq_len=5).score_samples(normal_data)

    def test_save_and_load_preserves_scores(self, normal_data: np.ndarray, tmp_path: Path) -> None:
        model = LSTMAEDetector(seq_len=5, epochs=2, batch_size=32).fit(normal_data)
        expected = model.score_samples(normal_data)
        path = tmp_path / "lstm_ae.joblib"

        model.save(path)
        loaded = LSTMAEDetector.load(path)

        np.testing.assert_allclose(loaded.score_samples(normal_data), expected)


def test_preprocessor_and_threshold_survive_model_reload(
    normal_data: np.ndarray,
    test_data: np.ndarray,
    tmp_path: Path,
) -> None:
    scaler = RobustScaler()
    scaled_normal = scaler.fit_transform(normal_data).astype(np.float32)
    feature_names = tuple(f"feature_{index}" for index in range(normal_data.shape[1]))

    model = IsolationForestDetector(n_estimators=10).fit(scaled_normal)
    model.set_preprocessor(scaler, feature_names)
    model.set_threshold(0.37)

    expected_scores = model.score_samples(test_data)
    with pytest.raises(ValueError, match="Nombre de features"):
        model.score_samples(test_data[:, :-1])

    path = tmp_path / "isolation_forest_with_preprocessing.pkl"
    model.save(path)

    loaded = IsolationForestDetector.load(path)

    np.testing.assert_allclose(loaded.score_samples(test_data), expected_scores)
    assert loaded.feature_names == feature_names
    assert loaded.threshold == pytest.approx(0.37)
