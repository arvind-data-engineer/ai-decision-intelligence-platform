from __future__ import annotations

import re
import warnings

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


def convert_numeric_text(df: pd.DataFrame) -> pd.DataFrame:
    """Convert object columns to numeric when most values look numeric."""
    cleaned = df.copy()

    for column in cleaned.select_dtypes(include=["object", "string"]).columns:
        original_non_missing = cleaned[column].notna().sum()
        if original_non_missing == 0:
            continue

        normalized = (
            cleaned[column]
            .astype(str)
            .str.replace(",", "", regex=False)
            .str.replace("$", "", regex=False)
            .str.replace("%", "", regex=False)
            .str.strip()
        )
        converted = pd.to_numeric(normalized, errors="coerce")
        conversion_rate = converted.notna().sum() / original_non_missing
        if conversion_rate >= 0.8:
            cleaned[column] = converted

    return cleaned


def normalize_text_values(df: pd.DataFrame) -> pd.DataFrame:
    """Trim repeated spaces and normalize text casing for categorical columns."""
    cleaned = df.copy()

    for column in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[column] = (
            cleaned[column]
            .astype("string")
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

        unique_ratio = cleaned[column].nunique(dropna=True) / max(len(cleaned), 1)
        average_length = cleaned[column].dropna().str.len().mean()
        if unique_ratio <= 0.7 and average_length <= 40:
            cleaned[column] = cleaned[column].str.title()

    return cleaned


def parse_date_columns(df: pd.DataFrame, threshold: float = 0.7) -> pd.DataFrame:
    """Convert object columns to datetime when most values look date-like."""
    cleaned = df.copy()

    for column in cleaned.select_dtypes(include=["object", "string"]).columns:
        original_non_missing = cleaned[column].notna().sum()
        if original_non_missing == 0:
            continue

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            parsed = pd.to_datetime(cleaned[column], errors="coerce")
        parse_rate = parsed.notna().sum() / original_non_missing
        if parse_rate >= threshold:
            cleaned[column] = parsed

    return cleaned


def cap_numeric_outliers(df: pd.DataFrame, multiplier: float = 1.5) -> pd.DataFrame:
    """Cap numeric outliers using the IQR method."""
    cleaned = df.copy()

    for column in cleaned.select_dtypes(include="number").columns:
        q1 = cleaned[column].quantile(0.25)
        q3 = cleaned[column].quantile(0.75)
        iqr = q3 - q1
        if pd.isna(iqr) or iqr == 0:
            continue

        lower_bound = q1 - multiplier * iqr
        upper_bound = q3 + multiplier * iqr
        cleaned[column] = cleaned[column].clip(lower=lower_bound, upper=upper_bound)

    return cleaned


def drop_constant_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop columns that contain only one useful value."""
    useful_columns = [column for column in df.columns if df[column].nunique(dropna=True) > 1]
    return df[useful_columns].copy()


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


def advanced_clean_dataset(df: pd.DataFrame, missing_threshold: float = 0.5) -> pd.DataFrame:
    """Run a stronger cleaning pipeline for analysis and prediction."""
    cleaned = clean_column_names(df)
    cleaned = drop_high_missing_columns(cleaned, threshold=missing_threshold)
    cleaned = normalize_text_values(cleaned)
    cleaned = parse_date_columns(cleaned)
    cleaned = convert_numeric_text(cleaned)
    cleaned = fill_missing_values(cleaned)
    cleaned = cap_numeric_outliers(cleaned)
    cleaned = drop_constant_columns(cleaned)
    cleaned = remove_duplicates(cleaned)
    return cleaned
