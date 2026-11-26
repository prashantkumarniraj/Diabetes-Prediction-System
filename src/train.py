"""Model training, cross-validation benchmarking, and artifact export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import (
    RAW_FEATURES,
    ZERO_AS_MISSING_COLS,
    ClinicalInteractionTransformer,
    ZeroToNaNAndFlagTransformer,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "diabetes.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "diabetes_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"


def build_preprocessor() -> Pipeline:
    """Create leak-free preprocessing pipeline."""
    return Pipeline(
        steps=[
            ("zero_to_nan", ZeroToNaNAndFlagTransformer()),
            ("imputer", SimpleImputer(strategy="median")),
            ("interactions", ClinicalInteractionTransformer()),
            ("scaler", StandardScaler()),
        ]
    )


def build_candidate_models(random_state: int = 42) -> dict[str, tuple[str, Any]]:
    """Return candidate classifiers keyed by short identifier."""
    lr = LogisticRegression(C=0.5, max_iter=1000, random_state=random_state)
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        min_samples_leaf=5,
        random_state=random_state,
    )
    gb = GradientBoostingClassifier(
        n_estimators=140,
        learning_rate=0.04,
        max_depth=3,
        subsample=0.85,
        random_state=random_state,
    )
    hgb = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.04,
        max_depth=3,
        min_samples_leaf=15,
        random_state=random_state,
    )
    voting = VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(C=0.5, max_iter=1000, random_state=random_state)),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=6,
                    min_samples_leaf=5,
                    random_state=random_state,
                ),
            ),
            (
                "gb",
                GradientBoostingClassifier(
                    n_estimators=140,
                    learning_rate=0.04,
                    max_depth=3,
                    subsample=0.85,
                    random_state=random_state,
                ),
            ),
        ],
        voting="soft",
        weights=[1, 1, 2],
    )
    stacking = StackingClassifier(
        estimators=[
            ("lr", LogisticRegression(C=0.5, max_iter=1000, random_state=random_state)),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=6,
                    min_samples_leaf=5,
                    random_state=random_state,
                ),
            ),
            (
                "gb",
                GradientBoostingClassifier(
                    n_estimators=140,
                    learning_rate=0.04,
                    max_depth=3,
                    subsample=0.85,
                    random_state=random_state,
                ),
            ),
        ],
        final_estimator=LogisticRegression(C=1.0, max_iter=1000, random_state=random_state),
        cv=5,
    )

    return {
        "logistic_regression": ("Logistic Regression (L2)", lr),
        "random_forest": ("Random Forest Classifier", rf),
        "gradient_boosting": ("Gradient Boosting Classifier", gb),
        "hist_gradient_boosting": ("HistGradientBoosting Classifier", hgb),
        "soft_voting_ensemble": ("Soft-Voting Ensemble (LR + RF + GB)", voting),
        "stacking_ensemble": ("Stacking Ensemble (LR + RF + GB -> LR)", stacking),
    }


def compute_dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute reference medians (ignoring impossible zeros) and class balance."""
    medians: dict[str, float] = {}
    for col in RAW_FEATURES:
        series = df[col].replace(0, np.nan) if col in ZERO_AS_MISSING_COLS else df[col]
        medians[col] = round(float(series.median()), 3)

    positives = int(df["Outcome"].sum())
    total = int(len(df))
    return {
        "dataset_name": "Pima Indians Diabetes Dataset",
        "total_samples": total,
        "positive_samples": positives,
        "negative_samples": total - positives,
        "positive_rate": round(positives / total, 4),
        "feature_medians": medians,
    }


def train_and_evaluate(
    data_path: Path = DATA_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train candidate pipelines, select best by 5-fold CV ROC-AUC, and export artifacts."""
    df = pd.read_csv(data_path)
    X = df[RAW_FEATURES]
    y = df["Outcome"].to_numpy(dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=random_state,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scoring = {
        "roc_auc": "roc_auc",
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "neg_brier": "neg_brier_score",
    }

    candidates = build_candidate_models(random_state=random_state)
    cv_results: list[dict[str, Any]] = []
    pipelines: dict[str, Pipeline] = {}

    for key, (display_name, estimator) in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
        )
        result = {
            "id": key,
            "name": display_name,
            "cv_roc_auc": round(float(np.mean(scores["test_roc_auc"])), 4),
            "cv_roc_auc_std": round(float(np.std(scores["test_roc_auc"])), 4),
            "cv_accuracy": round(float(np.mean(scores["test_accuracy"])), 4),
            "cv_precision": round(float(np.mean(scores["test_precision"])), 4),
            "cv_recall": round(float(np.mean(scores["test_recall"])), 4),
            "cv_f1": round(float(np.mean(scores["test_f1"])), 4),
            "cv_brier_score": round(float(-np.mean(scores["test_neg_brier"])), 4),
        }
        cv_results.append(result)
        pipelines[key] = pipe

    # Sort descending by CV ROC-AUC, then F1, then lower Brier score
    cv_results.sort(
        key=lambda r: (r["cv_roc_auc"], r["cv_f1"], -r["cv_brier_score"]),
        reverse=True,
    )

    best_summary = cv_results[0]
    best_id = best_summary["id"]
    best_name = best_summary["name"]
    best_pipeline = pipelines[best_id]
    best_pipeline.fit(X_train, y_train)

    y_prob = best_pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.50).astype(int)
    cm = confusion_matrix(y_test, y_pred)

    test_metrics = {
        "test_samples": int(len(y_test)),
        "train_samples": int(len(y_train)),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1": round(float(f1_score(y_test, y_pred)), 4),
        "brier_score": round(float(brier_score_loss(y_test, y_prob)), 4),
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
    }

    perm = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        n_repeats=20,
        scoring="roc_auc",
        random_state=random_state,
        n_jobs=-1,
    )
    feature_importances = [
        {
            "feature": feat,
            "importance": round(float(imp), 4),
            "std": round(float(std), 4),
        }
        for feat, imp, std in sorted(
            zip(RAW_FEATURES, perm.importances_mean, perm.importances_std),
            key=lambda x: x[1],
            reverse=True,
        )
    ]

    dataset_summary = compute_dataset_summary(df)
    metrics_payload = {
        "selected_model_id": best_id,
        "selected_model_name": best_name,
        "selection_criterion": "Highest 5-fold Stratified Cross-Validation ROC-AUC",
        "decision_threshold": 0.50,
        "dataset": dataset_summary,
        "cv_comparison": cv_results,
        "test_metrics": test_metrics,
        "feature_importances": feature_importances,
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": best_pipeline,
        "model_id": best_id,
        "model_name": best_name,
        "raw_features": RAW_FEATURES,
        "decision_threshold": 0.50,
        "feature_medians": dataset_summary["feature_medians"],
        "metrics": metrics_payload,
    }
    joblib.dump(bundle, artifacts_dir / "diabetes_model.joblib")
    (artifacts_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    return metrics_payload


if __name__ == "__main__":
    summary = train_and_evaluate()
    print(f"Selected Model: {summary['selected_model_name']} ({summary['selected_model_id']})")
    print("5-Fold CV Comparison:")
    for row in summary["cv_comparison"]:
        print(
            f"  - {row['name']}: ROC-AUC={row['cv_roc_auc']:.4f} (+/-{row['cv_roc_auc_std']:.4f}), "
            f"Acc={row['cv_accuracy']:.4f}, F1={row['cv_f1']:.4f}, Brier={row['cv_brier_score']:.4f}"
        )
    print("Held-out Test Metrics:", summary["test_metrics"])
