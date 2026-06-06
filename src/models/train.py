"""
Model training pipeline for telecom churn prediction.

Workflow:
    load_splits
    → validation split (real distribution, no SMOTE)
    → SMOTE on training subset
    → fit each model
    → tune decision threshold on validation set (maximise F1)
    → evaluate on held-out test set
    → save models, thresholds, best model
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Paths & model registry
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).parents[2]
MODELS_PATH = _PROJECT_ROOT / "models"

MODEL_NAMES: list[str] = ["logistic_regression", "random_forest", "xgboost"]


def build_model_configs() -> dict[str, Any]:
    """Return fresh model instances for a training run.

    Called as a function (not a module-level dict) so each run gets clean
    objects with no state from previous fits.

    LogisticRegression is wrapped in a StandardScaler Pipeline because it is
    sensitive to feature scale; tree models are not.
    """
    return {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
            verbosity=0,
        ),
    }


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_splits() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load preprocessed train/test arrays from models/.

    These are written by src/data/preprocessing.py → split_and_save().
    """
    X_train = np.load(MODELS_PATH / "X_train.npy")
    X_test = np.load(MODELS_PATH / "X_test.npy")
    y_train = np.load(MODELS_PATH / "y_train.npy")
    y_test = np.load(MODELS_PATH / "y_test.npy")
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Core training utilities
# ---------------------------------------------------------------------------


def apply_smote(
    X: np.ndarray,
    y: np.ndarray,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Oversample the minority class with SMOTE to produce a balanced set.

    Must only be applied to training data — never to validation or test data.
    """
    smote = SMOTE(random_state=random_state)
    return smote.fit_resample(X, y)


def tune_threshold(
    model: Any,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_thresholds: int = 81,
) -> float:
    """Find the probability threshold that maximises F1 on the validation set.

    Searches linearly from 0.1 to 0.9.  Falls back to 0.5 if the model
    produces no useful predictions (degenerate edge case on tiny datasets).

    Returns a float in [0.1, 0.9].
    """
    probs = model.predict_proba(X_val)[:, 1]
    thresholds = np.linspace(0.1, 0.9, n_thresholds)
    best_thresh, best_f1 = 0.5, -1.0
    for t in thresholds:
        preds = (probs >= t).astype(int)
        score = f1_score(y_val, preds, zero_division=0)
        if score > best_f1:
            best_f1, best_thresh = score, float(t)
    return best_thresh


def compute_metrics(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Return accuracy, F1, ROC-AUC, and log loss at the given threshold."""
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y, preds)),
        "f1": float(f1_score(y, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probs)),
        "log_loss": float(log_loss(y, probs)),
    }


def select_best_model(results: dict[str, dict]) -> str:
    """Return the name of the model with the highest test-set ROC-AUC."""
    return max(results, key=lambda name: results[name]["metrics"]["roc_auc"])


# ---------------------------------------------------------------------------
# End-to-end pipeline
# ---------------------------------------------------------------------------


def train_all() -> tuple[dict, str]:
    """Run the full training pipeline and save all artefacts to models/.

    Steps
    -----
    1. Load preprocessed splits from disk.
    2. Reserve 20 % of X_train as a validation set (real class distribution).
       This set is used *only* for threshold tuning, never for model fitting.
    3. Apply SMOTE to the remaining 80 % training subset.
    4. Train each model on the SMOTE-balanced subset.
    5. Tune each model's decision threshold on the validation set (max F1).
    6. Evaluate each model on the untouched test set.
    7. Persist every model + threshold; select best by ROC-AUC.

    Returns
    -------
    results : dict  — model name → {"model", "threshold", "metrics"}
    best_name : str — name of the best-performing model
    """
    X_train, X_test, y_train, y_test = load_splits()

    # Validation split drawn from training data (real distribution, no SMOTE)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train,
        test_size=0.2,
        stratify=y_train,
        random_state=42,
    )

    # SMOTE applied to training subset only — test/val are never resampled
    X_tr_bal, y_tr_bal = apply_smote(X_tr, y_tr)
    print(
        f"Training subset: {X_tr.shape[0]} -> {X_tr_bal.shape[0]} samples after SMOTE "
        f"(churn rate {y_tr.mean():.1%} -> {y_tr_bal.mean():.1%})"
    )

    MODELS_PATH.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}

    for name, model in build_model_configs().items():
        print(f"\nFitting {name}...")
        model.fit(X_tr_bal, y_tr_bal)

        threshold = tune_threshold(model, X_val, y_val)
        metrics = compute_metrics(model, X_test, y_test, threshold)

        joblib.dump(model, MODELS_PATH / f"{name}.pkl")
        joblib.dump(threshold, MODELS_PATH / f"{name}_threshold.pkl")

        results[name] = {"model": model, "threshold": threshold, "metrics": metrics}
        print(
            f"  ROC-AUC={metrics['roc_auc']:.4f}  "
            f"F1={metrics['f1']:.4f}  "
            f"Acc={metrics['accuracy']:.4f}  "
            f"threshold={threshold:.2f}"
        )

    best_name = select_best_model(results)
    joblib.dump(results[best_name]["model"], MODELS_PATH / "best_model.pkl")
    joblib.dump(results[best_name]["threshold"], MODELS_PATH / "best_threshold.pkl")

    print(f"\nBest model: {best_name} "
          f"(ROC-AUC={results[best_name]['metrics']['roc_auc']:.4f})")
    return results, best_name


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    results, best = train_all()
    print("\n--- Final metrics ---")
    for name, data in results.items():
        m = data["metrics"]
        print(
            f"  {name:<25} "
            f"acc={m['accuracy']:.4f}  f1={m['f1']:.4f}  "
            f"auc={m['roc_auc']:.4f}  ll={m['log_loss']:.4f}  "
            f"thresh={data['threshold']:.2f}"
        )
