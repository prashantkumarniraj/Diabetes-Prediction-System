# Diabetes Risk Prediction System

Full-stack machine learning application for clinical diabetes risk screening trained on the **Pima Indians Diabetes Dataset** (768 records, 8 clinical features).

## Tech Stack
- **ML & Data:** Python, scikit-learn (`1.3.1`), pandas, numpy, joblib
- **Backend API:** FastAPI + Pydantic + Uvicorn
- **Frontend UI:** Vanilla HTML5 / CSS3 / JavaScript served by FastAPI

## ML Model Used
Six candidate models were benchmarked using 5-fold Stratified Cross-Validation on the 80% training split (614 samples):
1. **Stacking Ensemble (`LR + RF + GB -> LR`)** — **Selected Model** (highest 5-fold CV ROC-AUC: **0.8435 ± 0.0204**, CV Accuracy: **77.85%**, Held-out Test ROC-AUC: **0.8202**)
2. Logistic Regression (L2)
3. Soft-Voting Ensemble (LR + RF + GB)
4. Random Forest Classifier
5. Gradient Boosting Classifier
6. HistGradientBoosting Classifier

The preprocessing pipeline converts biologically impossible `0` readings in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` into `NaN`, adds missingness indicators (`Insulin_Missing`, `SkinThickness_Missing`), applies fold-safe median imputation (`SimpleImputer`), computes 4 clinical interaction features (`Glucose_BMI`, `Glucose_Age`, `Insulin_Glucose_Ratio`, `BMI_Age`), and scales features with `StandardScaler`.

## Project Structure
- `data/diabetes.csv` — Pima Indians Diabetes dataset
- `src/features.py` — scikit-learn preprocessing & clinical interaction transformers
- `src/train.py` — 5-fold CV benchmark, test-set evaluation, and artifact export
- `src/predictor.py` — Inference wrapper & clinical factor breakdown
- `app/main.py` — FastAPI server (`/`, `/api/health`, `/api/model-info`, `/api/predict`, `/api/predict/batch`)
- `app/static/` — Interactive web dashboard
- `artifacts/` — Saved `diabetes_model.joblib` and `metrics.json`
- `tests/test_system.py` — Unit and API integration tests

## Run Locally
```bash
# 1. Train & benchmark models (already generated in artifacts/)
.venv/bin/python3 -m src.train

# 2. Run tests
.venv/bin/python3 -m unittest discover -s tests -v

# 3. Start the web app
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Then open `http://127.0.0.1:8000` in your browser.
