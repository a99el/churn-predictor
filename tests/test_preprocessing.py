"""Tests for src/data/preprocessing.py.

All tests use synthetic data that mirrors the real Telco schema so the
test suite runs without the actual CSV being present.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing import (
    TARGET_COL,
    build_features,
    encode_binary,
    encode_nominal,
    encode_ordinal,
    get_feature_names,
    load_raw,
    split_and_save,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def raw_df() -> pd.DataFrame:
    """Minimal synthetic Telco DataFrame with the full column schema.

    TotalCharges is intentionally a string column (as it arrives from CSV),
    with one row containing a whitespace-only value to mimic new customers.
    """
    return pd.DataFrame(
        {
            "customerID": ["A001", "A002", "A003", "A004", "A005", "A006",
                           "A007", "A008", "A009", "A010"],
            "gender": ["Male", "Female", "Male", "Female", "Male",
                       "Female", "Male", "Female", "Male", "Female"],
            "SeniorCitizen": [0, 1, 0, 0, 1, 0, 0, 1, 0, 0],
            "Partner": ["Yes", "No", "Yes", "No", "Yes",
                        "No", "Yes", "No", "Yes", "No"],
            "Dependents": ["No", "Yes", "No", "No", "Yes",
                           "No", "No", "Yes", "No", "No"],
            "tenure": [0, 34, 2, 45, 2, 8, 12, 22, 5, 60],
            "PhoneService": ["No", "Yes", "Yes", "No", "Yes",
                             "Yes", "Yes", "Yes", "No", "Yes"],
            "MultipleLines": [
                "No phone service", "No", "No", "No phone service", "Yes",
                "Yes", "No", "Yes", "No phone service", "No",
            ],
            "InternetService": [
                "DSL", "DSL", "DSL", "DSL", "Fiber optic",
                "Fiber optic", "DSL", "No", "Fiber optic", "DSL",
            ],
            "OnlineSecurity": [
                "No", "Yes", "Yes", "No", "No internet service",
                "No", "Yes", "No internet service", "No", "Yes",
            ],
            "OnlineBackup": [
                "Yes", "No", "Yes", "No", "No internet service",
                "No", "No", "No internet service", "Yes", "No",
            ],
            "DeviceProtection": [
                "No", "Yes", "No", "Yes", "No internet service",
                "Yes", "No", "No internet service", "No", "Yes",
            ],
            "TechSupport": [
                "No", "No", "No", "Yes", "No internet service",
                "No", "Yes", "No internet service", "No", "No",
            ],
            "StreamingTV": [
                "No", "No", "No", "No", "No internet service",
                "Yes", "No", "No internet service", "Yes", "No",
            ],
            "StreamingMovies": [
                "No", "No", "No", "No", "No internet service",
                "No", "No", "No internet service", "No", "Yes",
            ],
            "Contract": [
                "Month-to-month", "One year", "Month-to-month", "Two year",
                "Month-to-month", "Month-to-month", "One year", "Two year",
                "Month-to-month", "One year",
            ],
            "PaperlessBilling": ["Yes", "No", "Yes", "No", "Yes",
                                 "Yes", "No", "Yes", "Yes", "No"],
            "PaymentMethod": [
                "Electronic check", "Mailed check", "Mailed check",
                "Bank transfer (automatic)", "Electronic check",
                "Credit card (automatic)", "Mailed check", "Electronic check",
                "Bank transfer (automatic)", "Credit card (automatic)",
            ],
            "MonthlyCharges": [29.85, 56.95, 53.85, 42.30, 70.70,
                               99.65, 45.20, 20.05, 79.50, 55.90],
            # Row 0 has a whitespace value — the known data quality issue
            "TotalCharges": [" ", "1889.50", "108.15", "1840.75", "151.65",
                             "820.50", "542.40", "440.10", "397.50", "3354.00"],
            "Churn": ["No", "No", "Yes", "No", "Yes",
                      "Yes", "No", "No", "Yes", "No"],
        }
    )


@pytest.fixture()
def cleaned_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """raw_df with TotalCharges fixed — simulates output of load_raw()."""
    df = raw_df.copy()
    df["TotalCharges"] = (
        pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    )
    return df


@pytest.fixture()
def encoded_df(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Fully encoded DataFrame — simulates output of build_features()."""
    return build_features(cleaned_df)


# ---------------------------------------------------------------------------
# load_raw
# ---------------------------------------------------------------------------


class TestLoadRaw:
    def test_whitespace_total_charges_becomes_zero(self, raw_df, tmp_path):
        """The whitespace TotalCharges value (new customer) must map to 0.0."""
        csv = tmp_path / "telco.csv"
        raw_df.to_csv(csv, index=False)
        df = load_raw(csv)
        assert df.loc[0, "TotalCharges"] == 0.0

    def test_total_charges_is_float(self, raw_df, tmp_path):
        csv = tmp_path / "telco.csv"
        raw_df.to_csv(csv, index=False)
        df = load_raw(csv)
        assert pd.api.types.is_float_dtype(df["TotalCharges"])

    def test_no_nulls_in_total_charges(self, raw_df, tmp_path):
        csv = tmp_path / "telco.csv"
        raw_df.to_csv(csv, index=False)
        df = load_raw(csv)
        assert df["TotalCharges"].isna().sum() == 0

    def test_normal_charges_are_preserved(self, raw_df, tmp_path):
        csv = tmp_path / "telco.csv"
        raw_df.to_csv(csv, index=False)
        df = load_raw(csv)
        assert df.loc[1, "TotalCharges"] == pytest.approx(1889.50)


# ---------------------------------------------------------------------------
# encode_binary
# ---------------------------------------------------------------------------


class TestEncodeBinary:
    def test_yes_no_columns_are_zero_or_one(self, cleaned_df):
        encoded = encode_binary(cleaned_df)
        for col in ("Partner", "Dependents", "PhoneService", "PaperlessBilling"):
            assert set(encoded[col].unique()).issubset({0, 1}), col

    def test_churn_yes_maps_to_one(self, cleaned_df):
        encoded = encode_binary(cleaned_df)
        churn_yes_idx = cleaned_df.index[cleaned_df["Churn"] == "Yes"].tolist()
        assert all(encoded.loc[i, "Churn"] == 1 for i in churn_yes_idx)

    def test_churn_no_maps_to_zero(self, cleaned_df):
        encoded = encode_binary(cleaned_df)
        churn_no_idx = cleaned_df.index[cleaned_df["Churn"] == "No"].tolist()
        assert all(encoded.loc[i, "Churn"] == 0 for i in churn_no_idx)

    def test_gender_male_maps_to_one(self, cleaned_df):
        encoded = encode_binary(cleaned_df)
        male_idx = cleaned_df.index[cleaned_df["gender"] == "Male"].tolist()
        assert all(encoded.loc[i, "gender"] == 1 for i in male_idx)

    def test_gender_female_maps_to_zero(self, cleaned_df):
        encoded = encode_binary(cleaned_df)
        female_idx = cleaned_df.index[cleaned_df["gender"] == "Female"].tolist()
        assert all(encoded.loc[i, "gender"] == 0 for i in female_idx)

    def test_original_df_not_mutated(self, cleaned_df):
        original_partner = cleaned_df["Partner"].tolist()
        encode_binary(cleaned_df)
        assert cleaned_df["Partner"].tolist() == original_partner


# ---------------------------------------------------------------------------
# encode_ordinal
# ---------------------------------------------------------------------------


class TestEncodeOrdinal:
    def test_month_to_month_is_zero(self, cleaned_df):
        df = encode_binary(cleaned_df)
        df = encode_ordinal(df)
        mtm_idx = cleaned_df.index[cleaned_df["Contract"] == "Month-to-month"]
        assert all(df.loc[i, "Contract"] == 0 for i in mtm_idx)

    def test_one_year_is_one(self, cleaned_df):
        df = encode_binary(cleaned_df)
        df = encode_ordinal(df)
        oy_idx = cleaned_df.index[cleaned_df["Contract"] == "One year"]
        assert all(df.loc[i, "Contract"] == 1 for i in oy_idx)

    def test_two_year_is_two(self, cleaned_df):
        df = encode_binary(cleaned_df)
        df = encode_ordinal(df)
        ty_idx = cleaned_df.index[cleaned_df["Contract"] == "Two year"]
        assert all(df.loc[i, "Contract"] == 2 for i in ty_idx)

    def test_ordering_is_monotonic(self, cleaned_df):
        df = encode_binary(cleaned_df)
        df = encode_ordinal(df)
        assert df["Contract"].min() == 0
        assert df["Contract"].max() == 2


# ---------------------------------------------------------------------------
# build_features
# ---------------------------------------------------------------------------


class TestBuildFeatures:
    def test_customer_id_dropped(self, cleaned_df):
        df = build_features(cleaned_df)
        assert "customerID" not in df.columns

    def test_no_object_columns_remain(self, cleaned_df):
        df = build_features(cleaned_df)
        object_cols = df.select_dtypes(include="object").columns.tolist()
        assert object_cols == [], f"Unexpected object columns: {object_cols}"

    def test_target_column_present(self, cleaned_df):
        df = build_features(cleaned_df)
        assert TARGET_COL in df.columns

    def test_row_count_unchanged(self, cleaned_df):
        df = build_features(cleaned_df)
        assert len(df) == len(cleaned_df)

    def test_one_hot_expands_column_count(self, cleaned_df):
        df = build_features(cleaned_df)
        # After one-hot + binary encoding we must have more columns than raw
        assert df.shape[1] > cleaned_df.shape[1]

    def test_idempotent_on_copy(self, cleaned_df):
        """build_features must not mutate its input."""
        original_cols = cleaned_df.columns.tolist()
        build_features(cleaned_df)
        assert cleaned_df.columns.tolist() == original_cols


# ---------------------------------------------------------------------------
# split_and_save
# ---------------------------------------------------------------------------


class TestSplitAndSave:
    def test_total_row_count_preserved(self, encoded_df):
        X_train, X_test, y_train, y_test = split_and_save(
            encoded_df, test_size=0.3, save=False
        )
        assert X_train.shape[0] + X_test.shape[0] == len(encoded_df)

    def test_feature_dimensions_match(self, encoded_df):
        X_train, X_test, _, _ = split_and_save(encoded_df, test_size=0.3, save=False)
        assert X_train.shape[1] == X_test.shape[1]

    def test_label_lengths_match_features(self, encoded_df):
        X_train, X_test, y_train, y_test = split_and_save(
            encoded_df, test_size=0.3, save=False
        )
        assert len(y_train) == X_train.shape[0]
        assert len(y_test) == X_test.shape[0]

    def test_x_dtype_is_float32(self, encoded_df):
        X_train, X_test, _, _ = split_and_save(encoded_df, test_size=0.3, save=False)
        assert X_train.dtype == np.float32
        assert X_test.dtype == np.float32

    def test_y_dtype_is_int32(self, encoded_df):
        _, _, y_train, y_test = split_and_save(encoded_df, test_size=0.3, save=False)
        assert y_train.dtype == np.int32
        assert y_test.dtype == np.int32

    def test_stratification_preserves_churn_rate(self):
        """Churn rate in train and test should match to within 5 pp."""
        # Use a larger synthetic dataset so stratification has effect
        rng = np.random.default_rng(42)
        n = 200
        rows = []
        for i in range(n):
            rows.append(
                {
                    "customerID": f"C{i:04d}",
                    "gender": rng.choice(["Male", "Female"]),
                    "SeniorCitizen": int(rng.integers(0, 2)),
                    "Partner": rng.choice(["Yes", "No"]),
                    "Dependents": rng.choice(["Yes", "No"]),
                    "tenure": int(rng.integers(0, 72)),
                    "PhoneService": rng.choice(["Yes", "No"]),
                    "MultipleLines": rng.choice(["No phone service", "No", "Yes"]),
                    "InternetService": rng.choice(["DSL", "Fiber optic", "No"]),
                    "OnlineSecurity": rng.choice(["No internet service", "No", "Yes"]),
                    "OnlineBackup": rng.choice(["No internet service", "No", "Yes"]),
                    "DeviceProtection": rng.choice(["No internet service", "No", "Yes"]),
                    "TechSupport": rng.choice(["No internet service", "No", "Yes"]),
                    "StreamingTV": rng.choice(["No internet service", "No", "Yes"]),
                    "StreamingMovies": rng.choice(["No internet service", "No", "Yes"]),
                    "Contract": rng.choice(["Month-to-month", "One year", "Two year"]),
                    "PaperlessBilling": rng.choice(["Yes", "No"]),
                    "PaymentMethod": rng.choice([
                        "Electronic check", "Mailed check",
                        "Bank transfer (automatic)", "Credit card (automatic)",
                    ]),
                    "MonthlyCharges": float(rng.uniform(20, 100)),
                    "TotalCharges": str(float(rng.uniform(0, 8000))),
                    "Churn": rng.choice(["Yes", "No"], p=[0.27, 0.73]),
                }
            )
        df = pd.DataFrame(rows)
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
        df = build_features(df)
        X_train, X_test, y_train, y_test = split_and_save(df, save=False)
        assert abs(y_train.mean() - y_test.mean()) < 0.05

    def test_npy_files_written(self, encoded_df, tmp_path, monkeypatch):
        import src.data.preprocessing as pp
        monkeypatch.setattr(pp, "MODELS_PATH", tmp_path)
        split_and_save(encoded_df, test_size=0.3, save=True)
        for fname in ("X_train.npy", "X_test.npy", "y_train.npy", "y_test.npy"):
            assert (tmp_path / fname).exists(), f"{fname} was not written"

    def test_npy_files_reload_correctly(self, encoded_df, tmp_path, monkeypatch):
        import src.data.preprocessing as pp
        monkeypatch.setattr(pp, "MODELS_PATH", tmp_path)
        X_train, _, y_train, _ = split_and_save(encoded_df, test_size=0.3, save=True)
        X_reload = np.load(tmp_path / "X_train.npy")
        y_reload = np.load(tmp_path / "y_train.npy")
        np.testing.assert_array_equal(X_train, X_reload)
        np.testing.assert_array_equal(y_train, y_reload)


# ---------------------------------------------------------------------------
# get_feature_names
# ---------------------------------------------------------------------------


class TestGetFeatureNames:
    def test_target_not_in_features(self, encoded_df):
        names = get_feature_names(encoded_df)
        assert TARGET_COL not in names

    def test_length_matches_non_target_columns(self, encoded_df):
        names = get_feature_names(encoded_df)
        assert len(names) == encoded_df.shape[1] - 1

    def test_returns_list_of_strings(self, encoded_df):
        names = get_feature_names(encoded_df)
        assert isinstance(names, list)
        assert all(isinstance(n, str) for n in names)
