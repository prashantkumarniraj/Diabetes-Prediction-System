"""FastAPI backend for the Diabetes Prediction System."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.predictor import DiabetesPredictor

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"

app = FastAPI(
    title="Diabetes Prediction System",
    description=(
        "Clinical diabetes risk screening API powered by a benchmarked "
        "scikit-learn Stacking Ensemble trained on the Pima Indians Diabetes dataset."
    ),
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_predictor: DiabetesPredictor | None = None


def get_predictor() -> DiabetesPredictor:
    """Lazily load and cache the trained model predictor."""
    global _predictor
    if _predictor is None:
        _predictor = DiabetesPredictor()
    return _predictor


class PatientFeatures(BaseModel):
    """Input clinical measurements for a single patient."""

    Pregnancies: int = Field(..., ge=0, le=25, description="Number of pregnancies")
    Glucose: float = Field(
        ..., ge=0, le=400, description="Plasma glucose concentration (mg/dL, 0 if unknown)"
    )
    BloodPressure: float = Field(
        ..., ge=0, le=220, description="Diastolic blood pressure (mmHg, 0 if unknown)"
    )
    SkinThickness: float = Field(
        ..., ge=0, le=120, description="Triceps skinfold thickness (mm, 0 if unknown)"
    )
    Insulin: float = Field(
        ..., ge=0, le=1200, description="2-hour serum insulin (µU/mL, 0 if unknown)"
    )
    BMI: float = Field(
        ..., ge=0, le=90, description="Body mass index (kg/m², 0 if unknown)"
    )
    DiabetesPedigreeFunction: float = Field(
        ..., ge=0.0, le=4.0, description="Diabetes pedigree genetic risk score"
    )
    Age: int = Field(..., ge=1, le=120, description="Patient age in years")


class BatchPredictionRequest(BaseModel):
    """Batch request containing 1 to 100 patient feature records."""

    patients: list[PatientFeatures] = Field(..., min_length=1, max_length=100)


@app.get("/", include_in_schema=False)
def read_root() -> FileResponse:
    """Serve the interactive clinical screening frontend."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Verify service and model readiness."""
    predictor = get_predictor()
    return {
        "status": "ok",
        "model_id": predictor.model_id,
        "model_name": predictor.model_name,
        "decision_threshold": predictor.decision_threshold,
    }


@app.get("/api/model-info")
def model_info() -> dict[str, Any]:
    """Return model architecture, CV benchmark table, test metrics, and feature importances."""
    predictor = get_predictor()
    if not predictor.metrics:
        raise HTTPException(status_code=404, detail="Model metrics metadata unavailable.")
    return predictor.metrics


@app.post("/api/predict")
def predict_single(patient: PatientFeatures) -> dict[str, Any]:
    """Run diabetes risk prediction for a single patient."""
    predictor = get_predictor()
    return predictor.predict_one(patient.model_dump())


@app.post("/api/predict/batch")
def predict_batch(request: BatchPredictionRequest) -> dict[str, Any]:
    """Run diabetes risk prediction for a batch of patients."""
    predictor = get_predictor()
    records = [p.model_dump() for p in request.patients]
    predictions = predictor.predict_batch(records)
    return {"count": len(predictions), "predictions": predictions}
