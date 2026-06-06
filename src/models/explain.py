"""
SHAP explainability for the best trained churn model.

Handles Pipeline models (extracts the underlying estimator for LinearExplainer)
and plain tree models (uses TreeExplainer directly).

Outputs
-------
models/shap_explainer.pkl   — fitted SHAP explainer (for app inference)
reports/shap_summary.png    — beeswarm summary (global feature importance)
reports/shap_bar.png        — mean |SHAP| bar chart
reports/shap_waterfall.png  — single-row waterfall for the first churner
"""

from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

_PROJECT_ROOT = Path(__file__).parents[2]
MODELS_PATH = _PROJECT_ROOT / "models"
REPORTS_PATH = _PROJECT_ROOT / "reports"

N_BACKGROUND = 500


def _load_feature_names(n_features: int) -> list[str]:
    """Return saved feature names or fall back to generic labels."""
    path = MODELS_PATH / "feature_names.pkl"
    if path.exists():
        names = joblib.load(path)
        if len(names) == n_features:
            return list(names)
    return [f"f{i}" for i in range(n_features)]


def _build_explainer(
    model: object,
    X_background: np.ndarray,
) -> tuple[object, np.ndarray]:
    """Instantiate the right SHAP explainer for the given model type.

    For a Pipeline containing LogisticRegression, use LinearExplainer on the
    scaled background data (the scaler step is applied first).  For tree
    models, use TreeExplainer directly.

    Returns
    -------
    explainer    : fitted SHAP explainer
    X_for_shap   : background/test data in the coordinate system the explainer
                   expects (scaled for LinearExplainer, raw for Tree)
    """
    if isinstance(model, Pipeline):
        scaler = model.named_steps.get("scaler")
        clf = model.named_steps.get("clf")
        X_scaled = scaler.transform(X_background) if scaler is not None else X_background
        if isinstance(clf, LogisticRegression):
            explainer = shap.LinearExplainer(clf, X_scaled)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                explainer = shap.TreeExplainer(clf)
        return explainer, X_scaled

    # Plain RandomForest or XGBoost
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        explainer = shap.TreeExplainer(model)
    return explainer, X_background


def _savefig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(REPORTS_PATH / name, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"  Saved {name}")


def run_explanation(n_background: int = N_BACKGROUND) -> None:
    """Compute SHAP values on a sample of test rows, save plots and explainer."""
    REPORTS_PATH.mkdir(parents=True, exist_ok=True)

    model = joblib.load(MODELS_PATH / "best_model.pkl")
    X_test = np.load(MODELS_PATH / "X_test.npy")
    y_test = np.load(MODELS_PATH / "y_test.npy")

    n = min(n_background, len(X_test))
    X_sample = X_test[:n].astype(np.float64)   # SHAP LinearExplainer prefers float64
    y_sample = y_test[:n]

    feature_names = _load_feature_names(X_sample.shape[1])
    explainer, X_for_shap = _build_explainer(model, X_sample)

    print(f"Computing SHAP values on {n} samples...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        explanation = explainer(X_for_shap)

    explanation.feature_names = feature_names

    # -- Beeswarm summary --
    shap.plots.beeswarm(explanation, show=False, max_display=15)
    _savefig("shap_summary.png")

    # -- Bar (mean |SHAP|) --
    shap.plots.bar(explanation, show=False, max_display=15)
    _savefig("shap_bar.png")

    # -- Waterfall for the first confirmed churner --
    churner_idxs = np.where(y_sample == 1)[0]
    wf_idx = int(churner_idxs[0]) if len(churner_idxs) > 0 else 0
    # Replace scaled data values with raw values so the waterfall axis labels
    # are on the original scale (SHAP contributions stay correct).
    raw_row = X_sample[wf_idx]
    wf_exp = shap.Explanation(
        values=explanation[wf_idx].values,
        base_values=float(explanation[wf_idx].base_values)
            if hasattr(explanation[wf_idx].base_values, "__float__")
            else explanation[wf_idx].base_values,
        data=raw_row,
        feature_names=feature_names,
    )
    shap.plots.waterfall(wf_exp, show=False)
    _savefig("shap_waterfall.png")

    # -- Persist explainer --
    joblib.dump(explainer, MODELS_PATH / "shap_explainer.pkl")
    print("  Saved shap_explainer.pkl")


if __name__ == "__main__":
    run_explanation()
