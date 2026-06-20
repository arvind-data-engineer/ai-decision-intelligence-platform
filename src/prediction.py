from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import warnings

import pandas as pd


@dataclass
class PredictionResult:
    model: object
    model_name: str
    task_type: str
    metrics: dict[str, float]
    feature_columns: list[str]
    target_column: str
    feature_importance: pd.DataFrame
    test_predictions: pd.DataFrame


def _load_sklearn() -> dict[str, Any]:
    try:
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import (
            ExtraTreesClassifier,
            ExtraTreesRegressor,
            GradientBoostingRegressor,
            RandomForestClassifier,
            RandomForestRegressor,
        )
        from sklearn.impute import SimpleImputer
        from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
        from sklearn.linear_model import LogisticRegression, Ridge
        from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder
    except ImportError as exc:
        raise ImportError(
            "scikit-learn is required for prediction. Install it with: pip install scikit-learn"
        ) from exc

    return {
        "ColumnTransformer": ColumnTransformer,
        "ExtraTreesClassifier": ExtraTreesClassifier,
        "ExtraTreesRegressor": ExtraTreesRegressor,
        "GradientBoostingRegressor": GradientBoostingRegressor,
        "LogisticRegression": LogisticRegression,
        "Ridge": Ridge,
        "RandomForestClassifier": RandomForestClassifier,
        "RandomForestRegressor": RandomForestRegressor,
        "SimpleImputer": SimpleImputer,
        "accuracy_score": accuracy_score,
        "mean_absolute_error": mean_absolute_error,
        "r2_score": r2_score,
        "KFold": KFold,
        "StratifiedKFold": StratifiedKFold,
        "cross_val_score": cross_val_score,
        "train_test_split": train_test_split,
        "Pipeline": Pipeline,
        "OneHotEncoder": OneHotEncoder,
    }


def detect_task_type(target: pd.Series) -> str:
    """Detect whether the target should be treated as classification or regression."""
    if pd.api.types.is_numeric_dtype(target) and target.nunique(dropna=True) > 10:
        return "regression"
    return "classification"


def parse_datetime_safely(series: pd.Series) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return pd.to_datetime(series, errors="coerce")


def prepare_model_features(features: pd.DataFrame) -> pd.DataFrame:
    """Convert date-like columns into stable numeric parts before modeling."""
    prepared = features.copy()

    for column in features.columns:
        series = features[column]
        parsed = None
        if pd.api.types.is_datetime64_any_dtype(series):
            parsed = parse_datetime_safely(series)
        elif pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            non_missing = series.notna().sum()
            if non_missing:
                parsed_candidate = parse_datetime_safely(series)
                if parsed_candidate.notna().sum() / non_missing >= 0.8:
                    parsed = parsed_candidate

        if parsed is None:
            continue

        prepared[f"{column}_year"] = parsed.dt.year
        prepared[f"{column}_month"] = parsed.dt.month
        prepared[f"{column}_day"] = parsed.dt.day
        prepared[f"{column}_dayofweek"] = parsed.dt.dayofweek
        prepared = prepared.drop(columns=[column])

    return prepared


def build_preprocessor(features: pd.DataFrame) -> Any:
    """Build preprocessing for numeric and categorical columns."""
    sklearn = _load_sklearn()
    ColumnTransformer = sklearn["ColumnTransformer"]
    OneHotEncoder = sklearn["OneHotEncoder"]
    Pipeline = sklearn["Pipeline"]
    SimpleImputer = sklearn["SimpleImputer"]

    numeric_columns = features.select_dtypes(include="number").columns.tolist()
    categorical_columns = features.select_dtypes(exclude="number").columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ]
    )


def build_candidate_models(task_type: str, random_state: int) -> list[tuple[str, object]]:
    """Return a compact set of reliable sklearn estimators for tabular data."""
    sklearn = _load_sklearn()

    if task_type == "regression":
        return [
            ("Ridge Regression", sklearn["Ridge"]()),
            (
                "Random Forest Regressor",
                sklearn["RandomForestRegressor"](
                    n_estimators=400,
                    min_samples_leaf=2,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
            (
                "Extra Trees Regressor",
                sklearn["ExtraTreesRegressor"](
                    n_estimators=500,
                    min_samples_leaf=1,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
            (
                "Gradient Boosting Regressor",
                sklearn["GradientBoostingRegressor"](random_state=random_state),
            ),
        ]

    return [
        (
            "Logistic Regression",
            sklearn["LogisticRegression"](
                class_weight="balanced",
                max_iter=1000,
                random_state=random_state,
            ),
        ),
        (
            "Random Forest Classifier",
            sklearn["RandomForestClassifier"](
                n_estimators=400,
                class_weight="balanced",
                min_samples_leaf=2,
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        (
            "Extra Trees Classifier",
            sklearn["ExtraTreesClassifier"](
                n_estimators=500,
                class_weight="balanced",
                min_samples_leaf=1,
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
    ]


def choose_cv_strategy(y: pd.Series, task_type: str, random_state: int) -> Any | None:
    """Choose a cross-validation strategy only when the data can support it."""
    sklearn = _load_sklearn()
    if len(y) < 4:
        return None

    if task_type == "classification":
        class_counts = y.value_counts()
        if class_counts.empty or class_counts.min() < 2:
            return None
        n_splits = min(5, int(class_counts.min()))
        return sklearn["StratifiedKFold"](n_splits=n_splits, shuffle=True, random_state=random_state)

    n_splits = min(5, len(y))
    return sklearn["KFold"](n_splits=n_splits, shuffle=True, random_state=random_state)


def select_best_model(
    X: pd.DataFrame,
    y: pd.Series,
    task_type: str,
    random_state: int,
) -> tuple[str, object, float | None]:
    """Use cross-validation to choose the strongest candidate for this dataset."""
    sklearn = _load_sklearn()
    Pipeline = sklearn["Pipeline"]
    cross_val_score = sklearn["cross_val_score"]
    scoring = "neg_mean_absolute_error" if task_type == "regression" else "accuracy"
    cv = choose_cv_strategy(y, task_type, random_state)
    candidates = build_candidate_models(task_type, random_state)

    if cv is None:
        name, estimator = candidates[0]
        return name, estimator, None

    scored_candidates: list[tuple[float, str, object]] = []
    for name, estimator in candidates:
        model = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(X)),
                ("model", estimator),
            ]
        )
        try:
            scores = cross_val_score(model, X, y, scoring=scoring, cv=cv, error_score="raise")
        except ValueError:
            continue
        scored_candidates.append((float(scores.mean()), name, estimator))

    if not scored_candidates:
        name, estimator = candidates[0]
        return name, estimator, None

    best_score, best_name, best_estimator = max(scored_candidates, key=lambda item: item[0])
    return best_name, best_estimator, best_score


def train_model(
    df: pd.DataFrame,
    target_column: str,
    test_size: float = 0.2,
    random_state: int = 42,
    max_explain_rows: int = 500,
) -> PredictionResult:
    """Train a basic prediction model for a selected target column."""
    sklearn = _load_sklearn()
    Pipeline = sklearn["Pipeline"]
    accuracy_score = sklearn["accuracy_score"]
    mean_absolute_error = sklearn["mean_absolute_error"]
    r2_score = sklearn["r2_score"]
    train_test_split = sklearn["train_test_split"]

    if target_column not in df.columns:
        raise KeyError(f"Target column not found: {target_column}")

    model_df = df.dropna(subset=[target_column]).copy()
    if model_df.empty:
        raise ValueError("No rows remain after removing missing target values.")

    X = prepare_model_features(model_df.drop(columns=[target_column]))
    if X.shape[1] == 0:
        raise ValueError("At least one feature column is required to train a model.")

    y = model_df[target_column]
    task_type = detect_task_type(y)
    if len(y) < 3:
        raise ValueError("At least three rows with a target value are required to train and test a model.")
    if task_type == "regression" and len(y) < 4:
        raise ValueError("At least four rows with a target value are required for regression metrics.")

    test_rows = max(2 if task_type == "regression" else 1, math.ceil(len(y) * test_size))
    if test_rows >= len(y):
        test_rows = len(y) - 1
    stratify = None
    if task_type == "classification":
        class_counts = y.value_counts()
        class_count = len(class_counts)
        if (
            not class_counts.empty
            and class_counts.min() >= 2
            and test_rows >= class_count
            and len(y) - test_rows >= class_count
        ):
            stratify = y

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_rows, random_state=random_state, stratify=stratify
    )

    model_name, estimator, cv_score = select_best_model(X_train, y_train, task_type, random_state)

    model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(X)),
            ("model", estimator),
        ]
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    if task_type == "regression":
        metrics = {
            "mean_absolute_error": float(mean_absolute_error(y_test, predictions)),
            "r2_score": float(r2_score(y_test, predictions)),
        }
        if cv_score is not None:
            metrics["cv_mean_absolute_error"] = float(abs(cv_score))
    else:
        metrics = {"accuracy": float(accuracy_score(y_test, predictions))}
        if cv_score is not None:
            metrics["cv_accuracy"] = float(cv_score)

    feature_importance = explain_model(
        model=model,
        X_test=X_test,
        y_test=y_test,
        feature_columns=X.columns.tolist(),
        task_type=task_type,
        random_state=random_state,
        max_rows=max_explain_rows,
    )
    test_predictions = pd.DataFrame(
        {
            "actual": y_test.reset_index(drop=True),
            "predicted": pd.Series(predictions).reset_index(drop=True),
        }
    )

    return PredictionResult(
        model=model,
        model_name=model_name,
        task_type=task_type,
        metrics=metrics,
        feature_columns=X.columns.tolist(),
        target_column=target_column,
        feature_importance=feature_importance,
        test_predictions=test_predictions,
    )


def explain_model(
    model: object,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_columns: list[str],
    task_type: str,
    random_state: int = 42,
    max_rows: int = 500,
) -> pd.DataFrame:
    """Explain a fitted model with permutation importance on original input columns."""
    sklearn = _load_sklearn()
    try:
        from sklearn.inspection import permutation_importance
    except ImportError as exc:
        raise ImportError(
            "scikit-learn inspection tools are required for model explainability."
        ) from exc

    if X_test.empty:
        return pd.DataFrame(columns=["feature", "importance", "stddev"])

    scoring = "r2" if task_type == "regression" else "accuracy"
    explanation_X = X_test.head(max_rows)
    explanation_y = y_test.head(max_rows)
    result = permutation_importance(
        model,
        explanation_X,
        explanation_y,
        n_repeats=5,
        random_state=random_state,
        scoring=scoring,
    )

    importance = pd.DataFrame(
        {
            "feature": feature_columns,
            "importance": result.importances_mean,
            "stddev": result.importances_std,
        }
    )
    return importance.sort_values("importance", ascending=False).reset_index(drop=True)


def predict(result: PredictionResult, new_data: pd.DataFrame) -> pd.Series:
    """Make predictions with a trained PredictionResult."""
    prepared = prepare_model_features(new_data)
    missing_columns = set(result.feature_columns) - set(prepared.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    predictions = result.model.predict(prepared[result.feature_columns])
    return pd.Series(predictions, name="prediction")
