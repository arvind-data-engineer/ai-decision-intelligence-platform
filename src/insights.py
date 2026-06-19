from __future__ import annotations

import pandas as pd


def basic_summary(df: pd.DataFrame) -> dict[str, int]:
    """Return basic dataset counts."""
    return {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_cells": int(df.isna().sum().sum()),
    }


def missing_values_report(df: pd.DataFrame) -> pd.DataFrame:
    """Return missing-value counts and percentages by column."""
    report = pd.DataFrame(
        {
            "column": df.columns,
            "missing_count": df.isna().sum().values,
            "missing_percent": (df.isna().mean().values * 100).round(2),
        }
    )
    return report.sort_values("missing_percent", ascending=False).reset_index(drop=True)


def numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return summary statistics for numeric columns."""
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.empty:
        return pd.DataFrame()
    return numeric_df.describe().T


def correlation_report(df: pd.DataFrame) -> pd.DataFrame:
    """Return a numeric correlation matrix."""
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.shape[1] < 2:
        return pd.DataFrame()
    return numeric_df.corr()


def top_categories(df: pd.DataFrame, column: str, limit: int = 10) -> pd.DataFrame:
    """Return the most common values in a categorical column."""
    if column not in df.columns:
        raise KeyError(f"Column not found: {column}")

    counts = df[column].value_counts(dropna=False).head(limit)
    return counts.rename_axis("value").reset_index(name="count")


def generate_text_insights(df: pd.DataFrame) -> list[str]:
    """Generate simple human-readable insights from a dataset."""
    summary = basic_summary(df)
    missing_report = missing_values_report(df)
    numeric_df = df.select_dtypes(include="number")

    insights = [
        f"The dataset has {summary['rows']:,} rows and {summary['columns']:,} columns.",
        f"There are {summary['duplicate_rows']:,} duplicate rows.",
        f"There are {summary['missing_cells']:,} missing cells.",
    ]

    if not missing_report.empty and missing_report.iloc[0]["missing_percent"] > 0:
        top_missing = missing_report.iloc[0]
        insights.append(
            f"Column '{top_missing['column']}' has the most missing data "
            f"({top_missing['missing_percent']}%)."
        )

    if not numeric_df.empty:
        highest_variance = numeric_df.var(numeric_only=True).sort_values(ascending=False).index[0]
        insights.append(f"Numeric column '{highest_variance}' shows the highest variance.")

    return insights
