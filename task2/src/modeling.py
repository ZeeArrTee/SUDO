from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CATEGORICAL_COLUMNS, KEYS, RANDOM_STATE, TARGET_COLUMN


def _one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def split_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    excluded = set(KEYS + ["final_result", TARGET_COLUMN])
    feature_columns = [column for column in df.columns if column not in excluded]
    categorical = [column for column in CATEGORICAL_COLUMNS if column in feature_columns]
    numeric = [column for column in feature_columns if column not in categorical]
    return df[feature_columns], df[TARGET_COLUMN].astype(int), numeric, categorical


def make_preprocessor(numeric: list[str], categorical: list[str], scale_numeric: bool) -> ColumnTransformer:
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(numeric_steps), numeric),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", _one_hot_encoder()),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_candidate_models(numeric: list[str], categorical: list[str]) -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            [
                ("preprocess", make_preprocessor(numeric, categorical, scale_numeric=True)),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=2_000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("preprocess", make_preprocessor(numeric, categorical, scale_numeric=False)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=350,
                        min_samples_leaf=10,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                ("preprocess", make_preprocessor(numeric, categorical, scale_numeric=False)),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        learning_rate=0.06,
                        max_iter=250,
                        l2_regularization=0.1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def build_calibrator(model: Pipeline) -> CalibratedClassifierCV:
    try:
        return CalibratedClassifierCV(estimator=model, method="sigmoid", cv=3)
    except TypeError:
        return CalibratedClassifierCV(base_estimator=model, method="sigmoid", cv=3)


def choose_recall_threshold(
    y_true: pd.Series,
    probabilities: np.ndarray,
    min_precision: float = 0.45,
    min_recall: float = 0.80,
    max_alert_rate: float = 0.60,
) -> tuple[float, pd.DataFrame]:
    rows = []
    for threshold in np.round(np.arange(0.05, 0.96, 0.01), 2):
        pred = (probabilities >= threshold).astype(int)
        rows.append(
            {
                "threshold": threshold,
                "precision": precision_score(y_true, pred, zero_division=0),
                "recall": recall_score(y_true, pred, zero_division=0),
                "f1": f1_score(y_true, pred, zero_division=0),
                "alert_rate": float(pred.mean()),
            }
        )
    table = pd.DataFrame(rows)
    eligible = table[
        table["precision"].ge(min_precision)
        & table["recall"].ge(min_recall)
        & table["alert_rate"].le(max_alert_rate)
    ]
    if eligible.empty:
        eligible = table[table["precision"].ge(min_precision) & table["recall"].ge(min_recall)]
    if eligible.empty:
        eligible = table[table["precision"].ge(min_precision)]
    if eligible.empty:
        best = table.sort_values(["recall", "f1", "precision"], ascending=False).iloc[0]
    else:
        best = eligible.sort_values(["f1", "recall", "precision"], ascending=False).iloc[0]
    return float(best["threshold"]), table


def evaluate_at_threshold(y_true: pd.Series, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (probabilities >= threshold).astype(int)
    return {
        "threshold": threshold,
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "alert_rate": float(pred.mean()),
    }


def train_and_evaluate(df: pd.DataFrame) -> dict[str, object]:
    X, y, numeric, categorical = split_features(df)
    stratify_key = df["code_module"].astype(str) + "_" + y.astype(str)
    if stratify_key.value_counts().min() < 2:
        stratify_key = y

    X_train, X_test, y_train, y_test, train_index, test_index = train_test_split(
        X,
        y,
        df.index,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=stratify_key,
    )

    model_rows = []
    fitted_models = {}
    for name, model in build_candidate_models(numeric, categorical).items():
        model.fit(X_train, y_train)
        probabilities = model.predict_proba(X_test)[:, 1]
        threshold, _ = choose_recall_threshold(y_test, probabilities)
        metrics = evaluate_at_threshold(y_test, probabilities, threshold)
        model_rows.append({"model": name, **metrics})
        fitted_models[name] = model

    comparison = pd.DataFrame(model_rows).sort_values(["recall", "f1", "roc_auc"], ascending=False)
    best_name = str(comparison.iloc[0]["model"])
    base_model = build_candidate_models(numeric, categorical)[best_name]

    calibrator = build_calibrator(base_model)
    calibrator.fit(X_train, y_train)
    calibrated_probabilities = calibrator.predict_proba(X_test)[:, 1]
    threshold, threshold_table = choose_recall_threshold(y_test, calibrated_probabilities)
    metrics = evaluate_at_threshold(y_test, calibrated_probabilities, threshold)
    metrics["model"] = f"calibrated_{best_name}"

    predictions = df.loc[test_index, KEYS + ["final_result", TARGET_COLUMN]].copy()
    predictions["predicted_risk"] = calibrated_probabilities
    predictions["threshold"] = threshold
    predictions["predicted_alert"] = (calibrated_probabilities >= threshold).astype(int)

    cm = confusion_matrix(y_test, predictions["predicted_alert"], labels=[0, 1])
    confusion = pd.DataFrame(
        cm,
        index=["actual_pass_or_distinction", "actual_withdraw_or_fail"],
        columns=["predicted_no_alert", "predicted_alert"],
    )

    return {
        "model": calibrator,
        "base_model_name": best_name,
        "metrics": pd.DataFrame([metrics]),
        "model_comparison": comparison,
        "confusion_matrix": confusion,
        "predictions": predictions,
        "thresholds": threshold_table,
        "X_test": X_test,
        "y_test": y_test,
        "numeric_columns": numeric,
        "categorical_columns": categorical,
    }


def build_permutation_importance(model, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="recall",
        n_repeats=8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return (
        pd.DataFrame(
            {
                "feature": X_test.columns,
                "recall_importance_mean": result.importances_mean,
                "recall_importance_std": result.importances_std,
            }
        )
        .sort_values("recall_importance_mean", ascending=False)
        .reset_index(drop=True)
    )
