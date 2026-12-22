"""Model training and evaluation script for Student Performance Prediction System.

Workflow:
1. Loads ``dataset.csv`` (generates it automatically if missing).
2. Builds leakage-free Scikit-learn preprocessing pipelines (StandardScaler + OneHotEncoder).
3. Trains and compares multiple Regression models (predicting ``Final_Score``) and
   Classification models (predicting ``Performance_Tier``).
4. Evaluates each model on a held-out test set and via 5-fold cross-validation.
5. Saves the best models, metrics, feature importances, and metadata into ``model.pkl``
   and writes a summary JSON file (``training_metrics.json``).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from generate_dataset import generate_student_dataset

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset.csv"
MODEL_PATH = BASE_DIR / "model.pkl"
METRICS_JSON_PATH = BASE_DIR / "training_metrics.json"

NUMERIC_FEATURES = [
    "Age",
    "Study_Hours_Per_Week",
    "Attendance_Rate",
    "Previous_Score",
    "Sleep_Hours_Per_Night",
    "Assignment_Completion_Rate",
    "Tutoring_Sessions_Per_Month",
    "Screen_Time_Hours_Per_Day",
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Parental_Education",
    "Internet_Access",
    "Extracurricular_Activities",
    "School_Type",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_REGRESSION = "Final_Score"
TARGET_CLASSIFICATION = "Performance_Tier"
CLASS_ORDER = ["At Risk", "Average", "Good", "Excellent"]
RANDOM_STATE = 42


def load_or_create_dataset(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load dataset from CSV, generating it first if it does not exist."""
    if not data_path.exists():
        print(f"Dataset not found at {data_path}. Generating synthetic dataset...")
        return generate_student_dataset(output_path=data_path)

    df = pd.read_csv(data_path)
    missing_cols = set(FEATURE_COLUMNS + [TARGET_REGRESSION, TARGET_CLASSIFICATION]) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_cols)}")

    return df


def build_preprocessor() -> ColumnTransformer:
    """Create a ColumnTransformer that scales numeric features and one-hot encodes categoricals."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def extract_feature_importances(
    pipeline: Pipeline,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
    scoring: str,
) -> list[dict[str, Any]]:
    """Compute unbiased normalized permutation importances over original input features."""
    result = permutation_importance(
        pipeline,
        X_eval,
        y_eval,
        n_repeats=15,
        random_state=RANDOM_STATE,
        scoring=scoring,
        n_jobs=-1,
    )
    raw_means = np.maximum(np.asarray(result.importances_mean, dtype=float), 0.0)
    total = raw_means.sum()
    if total > 0:
        normalized = raw_means / total
    else:
        normalized = raw_means

    ranked = sorted(zip(FEATURE_COLUMNS, normalized), key=lambda item: item[1], reverse=True)
    return [
        {"feature": feat, "importance": round(float(imp), 4)}
        for feat, imp in ranked
    ]


def train_and_evaluate_regressors(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[str, Pipeline, dict[str, float], list[dict[str, Any]], dict[str, list[float]]]:
    """Train, cross-validate, and compare regression models for Final_Score."""
    candidates = {
        "Ridge Regression": Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=250,
            max_depth=14,
            min_samples_split=4,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=220,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.9,
            random_state=RANDOM_STATE,
        ),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    comparison: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    predictions_map: dict[str, np.ndarray] = {}

    for name, estimator in candidates.items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", estimator)])
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1)
        pipe.fit(X_train, y_train)
        preds = np.clip(pipe.predict(X_test), 0.0, 100.0)

        r2 = float(r2_score(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae = float(mean_absolute_error(y_test, preds))

        comparison.append(
            {
                "Model": name,
                "R2": round(r2, 4),
                "RMSE": round(rmse, 4),
                "MAE": round(mae, 4),
                "CV_R2_Mean": round(float(cv_scores.mean()), 4),
                "CV_R2_Std": round(float(cv_scores.std()), 4),
            }
        )
        fitted_pipelines[name] = pipe
        predictions_map[name] = preds

    comparison.sort(key=lambda row: row["R2"], reverse=True)
    best_name = comparison[0]["Model"]
    best_metrics = {
        "r2": comparison[0]["R2"],
        "rmse": comparison[0]["RMSE"],
        "mae": comparison[0]["MAE"],
        "cv_r2_mean": comparison[0]["CV_R2_Mean"],
        "cv_r2_std": comparison[0]["CV_R2_Std"],
    }
    test_preds = {
        "y_true": [round(float(v), 2) for v in y_test.to_numpy()],
        "y_pred": [round(float(v), 2) for v in predictions_map[best_name]],
    }
    return best_name, fitted_pipelines[best_name], best_metrics, comparison, test_preds


def train_and_evaluate_classifiers(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[str, Pipeline, dict[str, float], list[dict[str, Any]], np.ndarray, dict[str, Any]]:
    """Train, cross-validate, and compare classification models for Performance_Tier."""
    candidates = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            C=2.0,
            random_state=RANDOM_STATE,
        ),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=250,
            max_depth=14,
            min_samples_split=4,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting Classifier": GradientBoostingClassifier(
            n_estimators=180,
            learning_rate=0.06,
            max_depth=3,
            subsample=0.9,
            random_state=RANDOM_STATE,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    comparison: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    predictions_map: dict[str, np.ndarray] = {}

    for name, estimator in candidates.items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", estimator)])
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        acc = float(accuracy_score(y_test, preds))
        prec = float(precision_score(y_test, preds, average="weighted", zero_division=0))
        rec = float(recall_score(y_test, preds, average="weighted", zero_division=0))
        f1 = float(f1_score(y_test, preds, average="weighted", zero_division=0))

        comparison.append(
            {
                "Model": name,
                "Accuracy": round(acc, 4),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "F1_Score": round(f1, 4),
                "CV_Accuracy_Mean": round(float(cv_scores.mean()), 4),
                "CV_Accuracy_Std": round(float(cv_scores.std()), 4),
            }
        )
        fitted_pipelines[name] = pipe
        predictions_map[name] = preds

    comparison.sort(key=lambda row: (row["Accuracy"], row["F1_Score"]), reverse=True)
    best_name = comparison[0]["Model"]
    best_preds = predictions_map[best_name]
    best_metrics = {
        "accuracy": comparison[0]["Accuracy"],
        "precision": comparison[0]["Precision"],
        "recall": comparison[0]["Recall"],
        "f1_score": comparison[0]["F1_Score"],
        "cv_accuracy_mean": comparison[0]["CV_Accuracy_Mean"],
        "cv_accuracy_std": comparison[0]["CV_Accuracy_Std"],
    }

    cm = confusion_matrix(y_test, best_preds, labels=CLASS_ORDER)
    cls_report = classification_report(
        y_test,
        best_preds,
        labels=CLASS_ORDER,
        output_dict=True,
        zero_division=0,
    )
    return best_name, fitted_pipelines[best_name], best_metrics, comparison, cm, cls_report


def compute_dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Capture baseline dataset statistics for comparisons inside the Streamlit UI."""
    numeric_means = {col: round(float(df[col].mean()), 2) for col in NUMERIC_FEATURES}
    numeric_ranges = {
        col: {"min": round(float(df[col].min()), 2), "max": round(float(df[col].max()), 2)}
        for col in NUMERIC_FEATURES
    }
    categorical_options = {
        col: sorted(df[col].dropna().unique().tolist())
        for col in CATEGORICAL_FEATURES
    }
    tier_counts = {
        tier: int((df[TARGET_CLASSIFICATION] == tier).sum())
        for tier in CLASS_ORDER
    }
    return {
        "n_rows": int(len(df)),
        "n_features": int(len(FEATURE_COLUMNS)),
        "avg_final_score": round(float(df[TARGET_REGRESSION].mean()), 2),
        "std_final_score": round(float(df[TARGET_REGRESSION].std()), 2),
        "pass_rate": round(float((df[TARGET_REGRESSION] >= 50.0).mean() * 100.0), 2),
        "tier_counts": tier_counts,
        "numeric_means": numeric_means,
        "numeric_ranges": numeric_ranges,
        "categorical_options": categorical_options,
    }


def main() -> None:
    """Run full training, evaluation, and artifact export pipeline."""
    print("=" * 68)
    print("  Student Performance Prediction System — Training Pipeline")
    print("=" * 68)

    df = load_or_create_dataset(DATA_PATH)
    print(f"\nLoaded dataset: {DATA_PATH.name} ({len(df)} rows, {df.shape[1]} columns)")

    X = df[FEATURE_COLUMNS].copy()
    y_reg = df[TARGET_REGRESSION].astype(float)
    y_cls = df[TARGET_CLASSIFICATION].astype(str)

    # Single stratified split so both tasks evaluate on identical unseen student records
    X_train, X_test, y_reg_train, y_reg_test, y_cls_train, y_cls_test = train_test_split(
        X,
        y_reg,
        y_cls,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y_cls,
    )
    print(f"Train/Test split: {len(X_train)} train rows / {len(X_test)} test rows (80/20 stratified)")

    # 1. Regression
    print("\n[1/2] Training Regression models (target: Final_Score)...")
    best_reg_name, best_reg_pipe, reg_metrics, reg_comparison, test_preds = (
        train_and_evaluate_regressors(X_train, X_test, y_reg_train, y_reg_test)
    )
    print(pd.DataFrame(reg_comparison).to_string(index=False))
    print(f"--> Best Regressor: {best_reg_name} (R² = {reg_metrics['r2']:.4f}, RMSE = {reg_metrics['rmse']:.4f})")

    # 2. Classification
    print("\n[2/2] Training Classification models (target: Performance_Tier)...")
    best_cls_name, best_cls_pipe, cls_metrics, cls_comparison, cm, cls_report = (
        train_and_evaluate_classifiers(X_train, X_test, y_cls_train, y_cls_test)
    )
    print(pd.DataFrame(cls_comparison).to_string(index=False))
    print(
        f"--> Best Classifier: {best_cls_name} "
        f"(Accuracy = {cls_metrics['accuracy'] * 100:.2f}%, F1 = {cls_metrics['f1_score']:.4f})"
    )

    # Unbiased permutation feature importances computed on the held-out test set
    reg_importances = extract_feature_importances(best_reg_pipe, X_test, y_reg_test, scoring="r2")
    cls_importances = extract_feature_importances(best_cls_pipe, X_test, y_cls_test, scoring="accuracy")
    dataset_summary = compute_dataset_summary(df)
    trained_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    artifact = {
        "best_regressor": best_reg_pipe,
        "best_regressor_name": best_reg_name,
        "regression_metrics": reg_metrics,
        "regression_comparison": reg_comparison,
        "best_classifier": best_cls_pipe,
        "best_classifier_name": best_cls_name,
        "classification_metrics": cls_metrics,
        "classification_comparison": cls_comparison,
        "confusion_matrix": cm.tolist(),
        "classification_report": cls_report,
        "feature_importances": reg_importances,
        "classifier_feature_importances": cls_importances,
        "test_predictions": test_preds,
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "class_names": CLASS_ORDER,
        "dataset_summary": dataset_summary,
        "trained_at": trained_at,
        "random_state": RANDOM_STATE,
    }

    joblib.dump(artifact, MODEL_PATH)
    print(f"\nSaved trained model bundle to: {MODEL_PATH}")

    metrics_summary = {
        "trained_at": trained_at,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "dataset_summary": dataset_summary,
        "best_regressor_name": best_reg_name,
        "regression_metrics": reg_metrics,
        "regression_comparison": reg_comparison,
        "best_classifier_name": best_cls_name,
        "classification_metrics": cls_metrics,
        "classification_comparison": cls_comparison,
        "confusion_matrix": cm.tolist(),
        "class_names": CLASS_ORDER,
        "feature_importances": reg_importances,
    }
    METRICS_JSON_PATH.write_text(json.dumps(metrics_summary, indent=2), encoding="utf-8")
    print(f"Saved metrics summary to:      {METRICS_JSON_PATH}")
    print("=" * 68)


if __name__ == "__main__":
    main()
