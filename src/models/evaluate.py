"""
Model evaluation and reporting for telecom churn prediction.

Outputs
-------
reports/model_comparison.csv        — ranked metrics table for all models
reports/confusion_matrix_<name>.png — per-model confusion matrix
reports/roc_curves.png              — overlaid ROC curves for all models
"""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # non-interactive backend — must be set before pyplot import
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, auc, confusion_matrix, roc_curve

from src.models.train import (
    MODEL_NAMES,
    MODELS_PATH,
    compute_metrics,
    load_splits,
)

_PROJECT_ROOT = Path(__file__).parents[2]
REPORTS_PATH = _PROJECT_ROOT / "reports"

_ROC_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def load_model_and_threshold(name: str) -> tuple[object, float]:
    """Load a trained model and its tuned decision threshold from disk."""
    model = joblib.load(MODELS_PATH / f"{name}.pkl")
    threshold = joblib.load(MODELS_PATH / f"{name}_threshold.pkl")
    return model, threshold


# ---------------------------------------------------------------------------
# Report builders
# ---------------------------------------------------------------------------


def build_comparison_table(results: dict[str, dict]) -> pd.DataFrame:
    """Build a metrics DataFrame ranked by ROC-AUC descending."""
    rows = []
    for name, data in results.items():
        row = {
            "model": name.replace("_", " ").title(),
            "threshold": round(data["threshold"], 3),
        }
        row.update({k: round(v, 4) for k, v in data["metrics"].items()})
        rows.append(row)
    df = (
        pd.DataFrame(rows)
        .sort_values("roc_auc", ascending=False)
        .reset_index(drop=True)
    )
    df.index += 1  # rank starts at 1
    df.index.name = "rank"
    return df


def save_confusion_matrix(
    model: object,
    X_test: np.ndarray,
    y_test: np.ndarray,
    name: str,
    threshold: float,
) -> None:
    """Save a labelled confusion matrix PNG for a single model."""
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_test, preds)

    disp = ConfusionMatrixDisplay(cm, display_labels=["No Churn", "Churn"])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix — {name.replace('_', ' ').title()}")
    fig.tight_layout()
    fig.savefig(REPORTS_PATH / f"confusion_matrix_{name}.png", dpi=150)
    plt.close(fig)


def save_roc_curves(
    results: dict[str, dict],
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> None:
    """Save an overlaid ROC curve comparison PNG."""
    fig, ax = plt.subplots(figsize=(8, 6))

    for (name, data), color in zip(results.items(), _ROC_COLORS):
        probs = data["model"].predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, probs)
        score = auc(fpr, tpr)
        ax.plot(
            fpr, tpr,
            color=color,
            linewidth=2,
            label=f"{name.replace('_', ' ').title()} (AUC = {score:.3f})",
        )

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS_PATH / "roc_curves.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Full evaluation pipeline
# ---------------------------------------------------------------------------


def run_evaluation() -> pd.DataFrame:
    """Load all trained models from disk, compute metrics, write reports.

    Returns the model comparison DataFrame (also written to CSV).
    """
    REPORTS_PATH.mkdir(parents=True, exist_ok=True)
    _, X_test, _, y_test = load_splits()

    results: dict[str, dict] = {}
    for name in MODEL_NAMES:
        model, threshold = load_model_and_threshold(name)
        metrics = compute_metrics(model, X_test, y_test, threshold)
        results[name] = {"model": model, "threshold": threshold, "metrics": metrics}
        save_confusion_matrix(model, X_test, y_test, name, threshold)

    save_roc_curves(results, X_test, y_test)

    comparison = build_comparison_table(results)
    comparison.to_csv(REPORTS_PATH / "model_comparison.csv")

    return comparison


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    df = run_evaluation()
    print(df.to_string())
