"""Inference and clinical risk factor explanation service."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.features import RAW_FEATURES

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "artifacts" / "diabetes_model.joblib"
)

# Clinical reference ranges used solely for human-readable factor callouts.
CLINICAL_NOTES: dict[str, dict[str, Any]] = {
    "Glucose": {
        "label": "Plasma Glucose (2h OGTT / Fasting)",
        "unit": "mg/dL",
        "elevated": 140.0,
        "borderline": 110.0,
    },
    "BMI": {
        "label": "Body Mass Index",
        "unit": "kg/m²",
        "elevated": 30.0,
        "borderline": 25.0,
    },
    "Age": {
        "label": "Age",
        "unit": "years",
        "elevated": 45.0,
        "borderline": 35.0,
    },
    "DiabetesPedigreeFunction": {
        "label": "Diabetes Pedigree Function",
        "unit": "score",
        "elevated": 0.60,
        "borderline": 0.40,
    },
    "BloodPressure": {
        "label": "Diastolic Blood Pressure",
        "unit": "mmHg",
        "elevated": 90.0,
        "borderline": 80.0,
    },
    "Insulin": {
        "label": "2-Hour Serum Insulin",
        "unit": "µU/mL",
        "elevated": 166.0,
        "borderline": 120.0,
    },
    "Pregnancies": {
        "label": "Pregnancies",
        "unit": "count",
        "elevated": 5.0,
        "borderline": 3.0,
    },
    "SkinThickness": {
        "label": "Triceps Skinfold Thickness",
        "unit": "mm",
        "elevated": 35.0,
        "borderline": 28.0,
    },
}


def classify_risk_tier(probability: float) -> str:
    """Map predicted probability into an interpretable risk tier."""
    if probability < 0.30:
        return "Low"
    if probability < 0.60:
        return "Moderate"
    return "High"


def summarize_clinical_factors(
    record: dict[str, float], medians: dict[str, float]
) -> list[dict[str, Any]]:
    """Compare patient inputs against reference thresholds and dataset medians."""
    factors: list[dict[str, Any]] = []
    for feat in RAW_FEATURES:
        val = float(record[feat])
        spec = CLINICAL_NOTES[feat]
        median = medians.get(feat)
        if val == 0 and feat in {"Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"}:
            status = "imputed"
            note = f"Not provided (0); model imputes cohort median ({median} {spec['unit']})."
        elif val >= spec["elevated"]:
            status = "elevated"
            note = f"Above elevated reference (>= {spec['elevated']} {spec['unit']})."
        elif val >= spec["borderline"]:
            status = "borderline"
            note = f"Borderline range (>= {spec['borderline']} {spec['unit']})."
        else:
            status = "normal"
            note = f"Within standard reference (< {spec['borderline']} {spec['unit']})."

        factors.append(
            {
                "feature": feat,
                "label": spec["label"],
                "value": round(val, 3),
                "unit": spec["unit"],
                "cohort_median": median,
                "status": status,
                "note": note,
            }
        )
    return factors


class DiabetesPredictor:
    """Loads trained scikit-learn bundle and serves predictions."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {model_path}. Run `python -m src.train` first."
            )
        bundle = joblib.load(model_path)
        self.pipeline = bundle["pipeline"]
        self.model_id: str = bundle["model_id"]
        self.model_name: str = bundle["model_name"]
        self.decision_threshold: float = float(bundle.get("decision_threshold", 0.50))
        self.feature_medians: dict[str, float] = bundle.get("feature_medians", {})
        self.metrics: dict[str, Any] = bundle.get("metrics", {})

    def predict_one(self, payload: dict[str, float]) -> dict[str, Any]:
        """Predict diabetes probability and risk tier for a single patient."""
        results = self.predict_batch([payload])
        return results[0]

    def predict_batch(self, payloads: list[dict[str, float]]) -> list[dict[str, Any]]:
        """Predict diabetes probability and risk tier for a batch of patients."""
        if not payloads:
            return []
        df = pd.DataFrame([{feat: float(p[feat]) for feat in RAW_FEATURES} for p in payloads])
        probs = self.pipeline.predict_proba(df)[:, 1]

        outputs: list[dict[str, Any]] = []
        for record, prob in zip(payloads, probs):
            p = float(prob)
            outputs.append(
                {
                    "predicted_outcome": int(p >= self.decision_threshold),
                    "prediction_label": (
                        "Positive (Diabetes Risk)"
                        if p >= self.decision_threshold
                        else "Negative (Low Diabetes Likelihood)"
                    ),
                    "probability": round(p, 4),
                    "probability_percent": round(p * 100.0, 1),
                    "risk_tier": classify_risk_tier(p),
                    "decision_threshold": self.decision_threshold,
                    "model_id": self.model_id,
                    "model_name": self.model_name,
                    "clinical_factors": summarize_clinical_factors(
                        record, self.feature_medians
                    ),
                }
            )
        return outputs
