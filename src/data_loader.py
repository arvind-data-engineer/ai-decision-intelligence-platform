from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import pandas as pd


def load_csv(file: str | Path | BinaryIO) -> pd.DataFrame:
    """Load a CSV file into a pandas DataFrame."""
    return pd.read_csv(file)


def load_excel(file: str | Path | BinaryIO, sheet_name: str | int = 0) -> pd.DataFrame:
    """Load an Excel sheet into a pandas DataFrame."""
    return pd.read_excel(file, sheet_name=sheet_name)


def load_json(file: str | Path | BinaryIO) -> pd.DataFrame:
    """Load a JSON file into a pandas DataFrame."""
    return pd.read_json(file)


def save_csv(df: pd.DataFrame, output_path: str | Path, include_index: bool = False) -> None:
    """Save a DataFrame as a CSV file."""
    df.to_csv(output_path, index=include_index)


def get_preview(df: pd.DataFrame, rows: int = 5) -> pd.DataFrame:
    """Return the first few rows of a DataFrame."""
    return df.head(rows)


def get_dataset_shape(df: pd.DataFrame) -> dict[str, int]:
    """Return row and column counts for a DataFrame."""
    rows, columns = df.shape
    return {"rows": rows, "columns": columns}
