from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass
class PredictionResult:
    model: object
    task_type: str
    metrics: dict[str, float]
    feature_columns: list[str]
    target_column: str
    feature_importance: pd.DataFrame
    test_predictions: pd.DataFrame


def _load_sklearn() -> dict[str, Any]:
    try:
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.impute import SimpleImputer
        from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder
    except ImportError as exc:
        raise ImportError(
            "scikit-learn is required for prediction. Install it with: pip install scikit-learn"
        ) from exc

    return {
        "ColumnTransformer": ColumnTransformer,
        "RandomForestClassifier": RandomForestClassifier,
        "RandomForestRegressor": RandomForestRegressor,
        "SimpleImputer": SimpleImputer,
        "accuracy_score": accuracy_score,
        "mean_absolute_error": mean_absolute_error,
        "r2_score": r2_score,
        "train_test_split": train_test_split,
        "Pipeline": Pipeline,
        "OneHotEncoder": OneHotEncoder,
    }


def detect_task_type(target: pd.Series) -> str:
    """Detect whether the target should be treated as classification or regression."""
    if pd.api.types.is_numeric_dtype(target) and target.nunique(dropna=True) > 10:
        return "regression"
    return "classification"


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


def train_model(
    df: pd.DataFrame,
    target_column: str,
    test_size: float = 0.2,
    random_state: int = 42,
    max_explain_rows: int = 500,
) -> PredictionResult:
    """Train a basic prediction model for a selected target column."""
    sklearn = _load_sklearn()
    RandomForestClassifier = sklearn["RandomForestClassifier"]
    RandomForestRegressor = sklearn["RandomForestRegressor"]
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

    X = model_df.drop(columns=[target_column])
    if X.shape[1] == 0:
        raise ValueError("At least one feature column is required to train a model.")

    y = model_df[target_column]
    task_type = detect_task_type(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    estimator = (
        RandomForestRegressor(random_state=random_state)
        if task_type == "regression"
        else RandomForestClassifier(random_state=random_state)
    )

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
    else:
        metrics = {"accuracy": float(accuracy_score(y_test, predictions))}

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
    missing_columns = set(result.feature_columns) - set(new_data.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    predictions = result.model.predict(new_data[result.feature_columns])
    return pd.Series(predictions, name="prediction")
