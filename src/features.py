"""Feature engineering transformers for clinical diabetes prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAW_FEATURES: list[str] = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

ZERO_AS_MISSING_COLS: list[str] = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]


class ZeroToNaNAndFlagTransformer(BaseEstimator, TransformerMixin):
    """Replace biologically impossible zeros with NaN and add missingness flags."""

    def __init__(self, zero_cols: list[str] | None = None) -> None:
        self.zero_cols = zero_cols if zero_cols is not None else ZERO_AS_MISSING_COLS

    def fit(self, X: pd.DataFrame | np.ndarray, y: np.ndarray | None = None):
        self.feature_names_in_ = np.asarray(RAW_FEATURES)
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        df = self._to_dataframe(X).copy()
        insulin_missing = (df["Insulin"] == 0).astype(float).to_numpy()
        skin_missing = (df["SkinThickness"] == 0).astype(float).to_numpy()

        for col in self.zero_cols:
            df[col] = df[col].replace(0, np.nan)

        base = df[RAW_FEATURES].to_numpy(dtype=float)
        return np.column_stack([base, insulin_missing, skin_missing])

    @staticmethod
    def _to_dataframe(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X[RAW_FEATURES]
        return pd.DataFrame(X, columns=RAW_FEATURES)


class ClinicalInteractionTransformer(BaseEstimator, TransformerMixin):
    """Build clinical interaction features after missing-value imputation."""

    ENGINEERED_FEATURES: list[str] = [
        *RAW_FEATURES,
        "Insulin_Missing",
        "SkinThickness_Missing",
        "Glucose_BMI",
        "Glucose_Age",
        "Insulin_Glucose_Ratio",
        "BMI_Age",
    ]

    def fit(self, X: np.ndarray, y: np.ndarray | None = None):
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        # Column indices correspond to RAW_FEATURES (0..7) + flags (8..9)
        glucose = arr[:, 1]
        insulin = arr[:, 4]
        bmi = arr[:, 5]
        age = arr[:, 7]

        glucose_bmi = (glucose * bmi) / 100.0
        glucose_age = (glucose * age) / 100.0
        insulin_glucose_ratio = insulin / np.maximum(glucose, 1.0)
        bmi_age = (bmi * age) / 100.0

        return np.column_stack(
            [arr, glucose_bmi, glucose_age, insulin_glucose_ratio, bmi_age]
        )

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(self.ENGINEERED_FEATURES)
