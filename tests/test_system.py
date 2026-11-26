"""Unit and integration tests for the Diabetes Prediction System."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from src.features import RAW_FEATURES, ZeroToNaNAndFlagTransformer
from src.predictor import DiabetesPredictor


class TestFeatureEngineering(unittest.TestCase):
    def test_zero_to_nan_preserves_pregnancies_and_flags_missing(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "Pregnancies": 0,
                    "Glucose": 120,
                    "BloodPressure": 70,
                    "SkinThickness": 0,
                    "Insulin": 0,
                    "BMI": 28.0,
                    "DiabetesPedigreeFunction": 0.35,
                    "Age": 30,
                }
            ]
        )
        transformer = ZeroToNaNAndFlagTransformer()
        transformed = transformer.fit_transform(df[RAW_FEATURES])

        # Pregnancies (index 0) remains 0, SkinThickness (3) & Insulin (4) become NaN
        self.assertEqual(transformed[0, 0], 0.0)
        self.assertTrue(np.isnan(transformed[0, 3]))
        self.assertTrue(np.isnan(transformed[0, 4]))
        # Missingness flags (indices 8 and 9) are 1.0
        self.assertEqual(transformed[0, 8], 1.0)
        self.assertEqual(transformed[0, 9], 1.0)


class TestPredictorAndAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.predictor = DiabetesPredictor()
        cls.client = TestClient(app)

    def test_low_vs_high_risk_ordering(self) -> None:
        low_profile = {
            "Pregnancies": 0,
            "Glucose": 85,
            "BloodPressure": 66,
            "SkinThickness": 22,
            "Insulin": 85,
            "BMI": 22.5,
            "DiabetesPedigreeFunction": 0.18,
            "Age": 23,
        }
        high_profile = {
            "Pregnancies": 7,
            "Glucose": 175,
            "BloodPressure": 88,
            "SkinThickness": 36,
            "Insulin": 220,
            "BMI": 37.5,
            "DiabetesPedigreeFunction": 0.85,
            "Age": 54,
        }

        low_res = self.predictor.predict_one(low_profile)
        high_res = self.predictor.predict_one(high_profile)

        self.assertLess(low_res["probability"], 0.30)
        self.assertEqual(low_res["risk_tier"], "Low")
        self.assertGreater(high_res["probability"], 0.60)
        self.assertEqual(high_res["risk_tier"], "High")

    def test_api_root_and_health_and_model_info(self) -> None:
        root = self.client.get("/")
        self.assertEqual(root.status_code, 200)
        self.assertIn("Diabetes Risk Prediction System", root.text)

        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        health_json = health.json()
        self.assertEqual(health_json["status"], "ok")
        self.assertTrue(health_json["model_name"])

        info = self.client.get("/api/model-info")
        self.assertEqual(info.status_code, 200)
        info_json = info.json()
        self.assertEqual(info_json["selected_model_id"], health_json["model_id"])
        self.assertGreaterEqual(len(info_json["cv_comparison"]), 5)
        self.assertIn("roc_auc", info_json["test_metrics"])

    def test_api_predict_with_imputed_zeros(self) -> None:
        payload = {
            "Pregnancies": 2,
            "Glucose": 135,
            "BloodPressure": 74,
            "SkinThickness": 0,
            "Insulin": 0,
            "BMI": 31.2,
            "DiabetesPedigreeFunction": 0.45,
            "Age": 39,
        }
        res = self.client.post("/api/predict", json=payload)
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertIn("probability", body)
        self.assertIn("risk_tier", body)
        statuses = {f["feature"]: f["status"] for f in body["clinical_factors"]}
        self.assertEqual(statuses["Insulin"], "imputed")
        self.assertEqual(statuses["SkinThickness"], "imputed")

    def test_api_predict_validation_error(self) -> None:
        bad_payload = {
            "Pregnancies": 1,
            "Glucose": -10,
            "BloodPressure": 70,
            "SkinThickness": 20,
            "Insulin": 80,
            "BMI": 25.0,
            "DiabetesPedigreeFunction": 0.3,
            "Age": 0,
        }
        res = self.client.post("/api/predict", json=bad_payload)
        self.assertEqual(res.status_code, 422)

    def test_api_batch_predict(self) -> None:
        batch_payload = {
            "patients": [
                {
                    "Pregnancies": 1,
                    "Glucose": 90,
                    "BloodPressure": 68,
                    "SkinThickness": 20,
                    "Insulin": 85,
                    "BMI": 23.0,
                    "DiabetesPedigreeFunction": 0.2,
                    "Age": 25,
                },
                {
                    "Pregnancies": 6,
                    "Glucose": 165,
                    "BloodPressure": 84,
                    "SkinThickness": 34,
                    "Insulin": 200,
                    "BMI": 35.0,
                    "DiabetesPedigreeFunction": 0.72,
                    "Age": 50,
                },
            ]
        }
        res = self.client.post("/api/predict/batch", json=batch_payload)
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["count"], 2)
        self.assertLess(
            body["predictions"][0]["probability"],
            body["predictions"][1]["probability"],
        )


if __name__ == "__main__":
    unittest.main()
