from __future__ import annotations

import re

import pandas as pd


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names to lowercase snake_case."""
    cleaned = df.copy()
    cleaned.columns = [
        re.sub(r"_+", "_", re.sub(r"[^0-9a-zA-Z]+", "_", column.strip().lower())).strip("_")
        for column in cleaned.columns
    ]
    return cleaned


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate rows."""
    return df.drop_duplicates().reset_index(drop=True)


def fill_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values with median for numeric columns and mode for text columns."""
    cleaned = df.copy()

    for column in cleaned.columns:
        if cleaned[column].isna().sum() == 0:
            continue

        if pd.api.types.is_numeric_dtype(cleaned[column]):
            cleaned[column] = cleaned[column].fillna(cleaned[column].median())
        else:
            mode = cleaned[column].mode(dropna=True)
            fallback = mode.iloc[0] if not mode.empty else "Unknown"
            cleaned[column] = cleaned[column].fillna(fallback)

    return cleaned


def drop_high_missing_columns(df: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """Drop columns where the missing-value rate is greater than the threshold."""
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")

    missing_rate = df.isna().mean()
    columns_to_keep = missing_rate[missing_rate <= threshold].index
    return df[columns_to_keep].copy()


def clean_dataset(df: pd.DataFrame, missing_threshold: float = 0.5) -> pd.DataFrame:
    """Run a simple cleaning pipeline."""
    cleaned = clean_column_names(df)
    cleaned = drop_high_missing_columns(cleaned, threshold=missing_threshold)
    cleaned = fill_missing_values(cleaned)
    cleaned = remove_duplicates(cleaned)
    return cleaned
