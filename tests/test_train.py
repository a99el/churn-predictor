"""Tests for src/models/train.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models.train import (
    MODEL_NAMES,
    apply_smote,
    build_model_configs,
    compute_metrics,
    select_best_model,
    tune_threshold,
)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic_data() -> tuple[np.ndarray, np.ndarray]:
    """400-sample synthetic binary dataset with ~27 % positive rate.

    Module-scoped so it is generated once and reused across all tests.
    """
    rng = np.random.default_rng(42)
    n = 400
    X = rng.standard_normal((n, 15)).astype(np.float32)
    # Add faint signal so models aren't completely random
    logit = X[:, 0] * 0.8 + X[:, 1] * 0.5 + rng.normal(0, 1.2, n)
    prob = 1 / (1 + np.exp(-logit))
    y = (rng.random(n) < prob * 0.4).astype(np.int32)  # keeps ~27 % rate
    return X, y


@pytest.fixture(scope="module")
def split_data(synthetic_data):
    """Four-way split: train / val / test (stratified)."""
    X, y = synthetic_data
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.2, stratify=y_temp, random_state=42
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


@pytest.fixture(scope="module")
def fitted_lr(split_data):
    """Logistic regression fitted on SMOTE-balanced training data."""
    X_train, _, _, y_train, _, _ = split_data
    X_bal, y_bal = apply_smote(X_train, y_train)
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=500, random_state=42)),
    ])
    model.fit(X_bal, y_bal)
    return model


# ---------------------------------------------------------------------------
# apply_smote
# ---------------------------------------------------------------------------


class TestApplySmote:
    def test_classes_balanced_after_smote(self, split_data):
        X_train, _, _, y_train, _, _ = split_data
        _, y_res = apply_smote(X_train, y_train)
        assert sum(y_res == 0) == sum(y_res == 1)

    def test_minority_count_increases(self, split_data):
        X_train, _, _, y_train, _, _ = split_data
        minority_before = int((y_train == 1).sum())
        _, y_res = apply_smote(X_train, y_train)
        assert int((y_res == 1).sum()) >= minority_before

    def test_feature_dimension_preserved(self, split_data):
        X_train, _, _, y_train, _, _ = split_data
        X_res, _ = apply_smote(X_train, y_train)
        assert X_res.shape[1] == X_train.shape[1]

    def test_test_data_not_touched(self, split_data):
        """SMOTE is called only on training data; test arrays must be unchanged."""
        X_train, _, X_test, y_train, _, y_test = split_data
        X_test_snap = X_test.copy()
        y_test_snap = y_test.copy()

        apply_smote(X_train, y_train)  # test data is never passed in

        np.testing.assert_array_equal(X_test, X_test_snap)
        np.testing.assert_array_equal(y_test, y_test_snap)

    def test_smote_returns_numpy_arrays(self, split_data):
        X_train, _, _, y_train, _, _ = split_data
        X_res, y_res = apply_smote(X_train, y_train)
        assert isinstance(X_res, np.ndarray)
        assert isinstance(y_res, np.ndarray)


# ---------------------------------------------------------------------------
# tune_threshold
# ---------------------------------------------------------------------------


class TestTuneThreshold:
    def test_returns_float_in_valid_range(self, fitted_lr, split_data):
        _, X_val, _, _, y_val, _ = split_data
        t = tune_threshold(fitted_lr, X_val, y_val)
        assert isinstance(t, float)
        assert 0.0 <= t <= 1.0

    def test_tuned_f1_beats_or_matches_default(self, fitted_lr, split_data):
        """The optimal threshold must not produce a lower F1 than 0.5."""
        _, X_val, _, _, y_val, _ = split_data
        t = tune_threshold(fitted_lr, X_val, y_val)
        probs = fitted_lr.predict_proba(X_val)[:, 1]
        f1_tuned = f1_score(y_val, (probs >= t).astype(int), zero_division=0)
        f1_default = f1_score(y_val, (probs >= 0.5).astype(int), zero_division=0)
        assert f1_tuned >= f1_default


# ---------------------------------------------------------------------------
# compute_metrics
# ---------------------------------------------------------------------------


class TestComputeMetrics:
    def test_returns_all_expected_keys(self, fitted_lr, split_data):
        _, _, X_test, _, _, y_test = split_data
        metrics = compute_metrics(fitted_lr, X_test, y_test)
        assert set(metrics.keys()) == {"accuracy", "f1", "roc_auc", "log_loss"}

    def test_accuracy_in_unit_interval(self, fitted_lr, split_data):
        _, _, X_test, _, _, y_test = split_data
        assert 0.0 <= compute_metrics(fitted_lr, X_test, y_test)["accuracy"] <= 1.0

    def test_f1_in_unit_interval(self, fitted_lr, split_data):
        _, _, X_test, _, _, y_test = split_data
        assert 0.0 <= compute_metrics(fitted_lr, X_test, y_test)["f1"] <= 1.0

    def test_roc_auc_in_unit_interval(self, fitted_lr, split_data):
        _, _, X_test, _, _, y_test = split_data
        assert 0.0 <= compute_metrics(fitted_lr, X_test, y_test)["roc_auc"] <= 1.0

    def test_log_loss_is_positive(self, fitted_lr, split_data):
        _, _, X_test, _, _, y_test = split_data
        assert compute_metrics(fitted_lr, X_test, y_test)["log_loss"] > 0

    def test_all_values_are_floats(self, fitted_lr, split_data):
        _, _, X_test, _, _, y_test = split_data
        for k, v in compute_metrics(fitted_lr, X_test, y_test).items():
            assert isinstance(v, float), f"{k} is not float"


# ---------------------------------------------------------------------------
# select_best_model
# ---------------------------------------------------------------------------


class TestSelectBestModel:
    def test_picks_highest_roc_auc(self):
        results = {
            "logistic_regression": {"metrics": {"roc_auc": 0.75}},
            "random_forest":       {"metrics": {"roc_auc": 0.84}},
            "xgboost":             {"metrics": {"roc_auc": 0.79}},
        }
        assert select_best_model(results) == "random_forest"

    def test_handles_single_model(self):
        results = {"logistic_regression": {"metrics": {"roc_auc": 0.72}}}
        assert select_best_model(results) == "logistic_regression"

    def test_returns_string(self):
        results = {
            "model_a": {"metrics": {"roc_auc": 0.90}},
            "model_b": {"metrics": {"roc_auc": 0.85}},
        }
        assert isinstance(select_best_model(results), str)

    def test_ties_return_a_name_in_registry(self):
        results = {
            "logistic_regression": {"metrics": {"roc_auc": 0.80}},
            "random_forest":       {"metrics": {"roc_auc": 0.80}},
        }
        winner = select_best_model(results)
        assert winner in results


# ---------------------------------------------------------------------------
# each model trains without error (parametrised)
# ---------------------------------------------------------------------------


class TestEachModelTrains:
    @pytest.mark.parametrize("name", MODEL_NAMES)
    def test_fits_without_error(self, name, split_data):
        X_train, _, _, y_train, _, _ = split_data
        X_bal, y_bal = apply_smote(X_train, y_train)
        model = build_model_configs()[name]
        model.fit(X_bal, y_bal)

    @pytest.mark.parametrize("name", MODEL_NAMES)
    def test_predict_proba_shape_and_range(self, name, split_data):
        X_train, _, X_test, y_train, _, _ = split_data
        X_bal, y_bal = apply_smote(X_train, y_train)
        model = build_model_configs()[name]
        model.fit(X_bal, y_bal)

        probs = model.predict_proba(X_test)
        assert probs.shape == (X_test.shape[0], 2)
        assert np.all(probs >= 0) and np.all(probs <= 1)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    @pytest.mark.parametrize("name", MODEL_NAMES)
    def test_threshold_tuning_succeeds(self, name, split_data):
        X_train, X_val, _, y_train, y_val, _ = split_data
        X_bal, y_bal = apply_smote(X_train, y_train)
        model = build_model_configs()[name]
        model.fit(X_bal, y_bal)
        t = tune_threshold(model, X_val, y_val)
        assert 0.0 <= t <= 1.0


# ---------------------------------------------------------------------------
# train_all integration tests
# ---------------------------------------------------------------------------


class TestTrainAllIntegration:
    """End-to-end tests that run the full train_all() with mocked I/O."""

    @pytest.fixture()
    def patched_train(self, split_data, tmp_path, monkeypatch):
        """Monkeypatch MODELS_PATH and load_splits, then run train_all."""
        import src.models.train as train_mod

        X_train, _, X_test, y_train, _, y_test = split_data
        monkeypatch.setattr(train_mod, "MODELS_PATH", tmp_path)
        monkeypatch.setattr(
            train_mod, "load_splits",
            lambda: (X_train, X_test, y_train, y_test),
        )
        results, best_name = train_mod.train_all()
        return results, best_name, tmp_path

    def test_all_model_pkl_files_written(self, patched_train):
        _, _, tmp_path = patched_train
        for name in MODEL_NAMES:
            assert (tmp_path / f"{name}.pkl").exists(), f"Missing {name}.pkl"

    def test_all_threshold_pkl_files_written(self, patched_train):
        _, _, tmp_path = patched_train
        for name in MODEL_NAMES:
            assert (tmp_path / f"{name}_threshold.pkl").exists()

    def test_best_model_pkl_written(self, patched_train):
        _, _, tmp_path = patched_train
        assert (tmp_path / "best_model.pkl").exists()

    def test_best_threshold_pkl_written(self, patched_train):
        _, _, tmp_path = patched_train
        assert (tmp_path / "best_threshold.pkl").exists()

    def test_best_model_has_highest_roc_auc(self, patched_train):
        results, best_name, _ = patched_train
        best_auc = results[best_name]["metrics"]["roc_auc"]
        for name, data in results.items():
            assert best_auc >= data["metrics"]["roc_auc"], (
                f"Best model ({best_name}, AUC={best_auc:.4f}) "
                f"scored lower than {name} (AUC={data['metrics']['roc_auc']:.4f})"
            )

    def test_all_thresholds_in_valid_range(self, patched_train):
        results, _, _ = patched_train
        for name, data in results.items():
            t = data["threshold"]
            assert 0.0 <= t <= 1.0, f"{name} threshold {t:.3f} out of range"

    def test_smote_not_applied_to_test_set(self, split_data, tmp_path, monkeypatch):
        """Verify the test set size matches the original split (not inflated by SMOTE)."""
        import src.models.train as train_mod

        X_train, _, X_test, y_train, _, y_test = split_data
        original_test_size = X_test.shape[0]

        monkeypatch.setattr(train_mod, "MODELS_PATH", tmp_path)

        captured_test_sizes: list[int] = []

        original_compute = train_mod.compute_metrics
        def capturing_compute_metrics(model, X, y, threshold=0.5):
            captured_test_sizes.append(X.shape[0])
            return original_compute(model, X, y, threshold)

        monkeypatch.setattr(train_mod, "compute_metrics", capturing_compute_metrics)
        monkeypatch.setattr(
            train_mod, "load_splits",
            lambda: (X_train, X_test, y_train, y_test),
        )

        train_mod.train_all()

        # compute_metrics is called once per model with the test set
        assert all(s == original_test_size for s in captured_test_sizes), (
            f"Test set size changed during training: {captured_test_sizes} "
            f"(expected all to be {original_test_size})"
        )
