"""
Preprocessing pipeline for the IBM Telco Customer Churn dataset.

Pipeline order:
    load_raw → build_features → split_and_save
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).parents[2]
DATA_PATH = _PROJECT_ROOT / "data" / "telco_churn.csv"
MODELS_PATH = _PROJECT_ROOT / "models"

# ---------------------------------------------------------------------------
# Column taxonomy
# ---------------------------------------------------------------------------

TARGET_COL = "Churn"
DROP_COLS = ["customerID"]

# Yes/No binary columns (gender is Male/Female — handled separately)
BINARY_YES_NO_COLS = [
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
]

# Ordinal: meaningful ordering exists
CONTRACT_ORDER = ["Month-to-month", "One year", "Two year"]

# Nominal: no natural ordering — one-hot encoded
NOMINAL_COLS = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "PaymentMethod",
]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV and fix the TotalCharges whitespace issue.

    New customers (tenure == 0) have a single space in TotalCharges instead
    of an empty cell.  pd.to_numeric with errors='coerce' converts those
    spaces to NaN, which we then fill with 0.
    """
    df = pd.read_csv(path)
    df["TotalCharges"] = (
        pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    )
    return df


# ---------------------------------------------------------------------------
# Encoding helpers
# ---------------------------------------------------------------------------


def encode_binary(df: pd.DataFrame) -> pd.DataFrame:
    """Encode binary categorical columns to integer 0/1.

    - Yes/No columns → 1/0
    - gender: Male → 1, Female → 0
    - Churn (target): Yes → 1, No → 0
    """
    df = df.copy()
    for col in BINARY_YES_NO_COLS:
        df[col] = (df[col] == "Yes").astype(np.int8)
    df["gender"] = (df["gender"] == "Male").astype(np.int8)
    df[TARGET_COL] = (df[TARGET_COL] == "Yes").astype(np.int8)
    return df


def encode_ordinal(df: pd.DataFrame) -> pd.DataFrame:
    """Ordinal-encode the Contract column.

    Encoding: Month-to-month=0, One year=1, Two year=2.
    A dict map is used rather than sklearn OrdinalEncoder so the ordering is
    explicit and the result is a plain integer column (no fitted state needed
    for inference — all possible categories are known up-front).
    """
    df = df.copy()
    contract_map = {label: rank for rank, label in enumerate(CONTRACT_ORDER)}
    df["Contract"] = df["Contract"].map(contract_map).astype(np.int8)
    return df


def encode_nominal(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode nominal categorical columns.

    drop_first=True removes one dummy per group to avoid perfect
    multicollinearity (important for Logistic Regression baseline).
    """
    return pd.get_dummies(df, columns=NOMINAL_COLS, drop_first=True)


# ---------------------------------------------------------------------------
# Full feature pipeline
# ---------------------------------------------------------------------------


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all encoding steps and return a fully numeric DataFrame.

    Expects a DataFrame produced by load_raw (TotalCharges already numeric).
    Drops the customerID identifier column before encoding.
    """
    df = df.drop(columns=DROP_COLS, errors="ignore")
    df = encode_binary(df)
    df = encode_ordinal(df)
    df = encode_nominal(df)
    return df


# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------


def split_and_save(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    save: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split encoded DataFrame into stratified train/test arrays.

    Parameters
    ----------
    df:           Fully encoded DataFrame (output of build_features).
    test_size:    Fraction of data held out for testing.
    random_state: Reproducibility seed.
    save:         When True, write arrays to MODELS_PATH as .npy files.

    Returns
    -------
    X_train, X_test, y_train, y_test as NumPy arrays.
    """
    X = df.drop(columns=[TARGET_COL]).values.astype(np.float32)
    y = df[TARGET_COL].values.astype(np.int32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    if save:
        MODELS_PATH.mkdir(parents=True, exist_ok=True)
        np.save(MODELS_PATH / "X_train.npy", X_train)
        np.save(MODELS_PATH / "X_test.npy", X_test)
        np.save(MODELS_PATH / "y_train.npy", y_train)
        np.save(MODELS_PATH / "y_test.npy", y_test)
        feature_names = [c for c in df.columns if c != TARGET_COL]
        joblib.dump(feature_names, MODELS_PATH / "feature_names.pkl")

    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def get_feature_names(df: pd.DataFrame) -> list[str]:
    """Return the list of feature column names after encoding (excludes target)."""
    return [c for c in df.columns if c != TARGET_COL]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run_preprocessing(data_path: Path = DATA_PATH) -> tuple:
    """End-to-end convenience wrapper: load → encode → split → save.

    Returns
    -------
    (X_train, X_test, y_train, y_test, feature_names)
    """
    df = load_raw(data_path)
    df = build_features(df)
    X_train, X_test, y_train, y_test = split_and_save(df)
    feature_names = get_feature_names(df)
    return X_train, X_test, y_train, y_test, feature_names


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, features = run_preprocessing()
    print(f"Train shape : {X_train.shape}")
    print(f"Test shape  : {X_test.shape}")
    print(f"Churn rate  — train: {y_train.mean():.2%}  test: {y_test.mean():.2%}")
    print(f"Features ({len(features)}): {features}")
