from __future__ import annotations

import pandas as pd


def recommend_data_quality_actions(df: pd.DataFrame) -> list[str]:
    """Recommend actions based on missing values, duplicates, and column types."""
    recommendations = []

    missing_rate = df.isna().mean().sort_values(ascending=False)
    high_missing = missing_rate[missing_rate > 0.2]
    duplicate_count = int(df.duplicated().sum())
    numeric_count = len(df.select_dtypes(include="number").columns)

    if duplicate_count:
        recommendations.append(
            f"Remove or review {duplicate_count:,} duplicate rows before reporting results."
        )

    if not high_missing.empty:
        columns = ", ".join(high_missing.index[:5])
        recommendations.append(
            f"Investigate high missing values in these columns: {columns}."
        )

    if numeric_count == 0:
        recommendations.append(
            "Add or create numeric measures if you want forecasting, scoring, or trend analysis."
        )

    if not recommendations:
        recommendations.append("The dataset looks clean enough for basic analysis.")

    return recommendations


def recommend_business_actions(df: pd.DataFrame, focus_column: str | None = None) -> list[str]:
    """Generate simple decision recommendations for a chosen numeric column."""
    numeric_columns = df.select_dtypes(include="number").columns.tolist()
    if not numeric_columns:
        return ["No numeric columns found. Start by selecting measurable business KPIs."]

    if focus_column is None:
        focus_column = numeric_columns[0]

    if focus_column not in df.columns:
        raise KeyError(f"Focus column not found: {focus_column}")

    series = df[focus_column].dropna()
    if series.empty:
        return [f"Column '{focus_column}' has no usable values."]

    mean_value = series.mean()
    median_value = series.median()
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    high_outliers = int((series > q3 + 1.5 * (q3 - q1)).sum())

    recommendations = [
        f"Track '{focus_column}' as a decision KPI because it has usable numeric values.",
    ]

    if mean_value > median_value * 1.2:
        recommendations.append(
            "Review top-performing or unusually high records; they may reveal growth opportunities."
        )
    elif median_value > mean_value * 1.2:
        recommendations.append(
            "Investigate low-value records because they are pulling down average performance."
        )
    else:
        recommendations.append(
            "Use segmentation by category or date to find smaller performance differences."
        )

    if high_outliers:
        recommendations.append(
            f"Validate {high_outliers:,} high outliers before using this data for predictions."
        )

    return recommendations


def generate_recommendations(df: pd.DataFrame, focus_column: str | None = None) -> list[str]:
    """Combine data-quality and business recommendations."""
    return recommend_data_quality_actions(df) + recommend_business_actions(df, focus_column)
