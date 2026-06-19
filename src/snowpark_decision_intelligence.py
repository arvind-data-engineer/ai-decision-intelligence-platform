from __future__ import annotations

import re
from typing import Any


_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]*$")


def quote_identifier(identifier: str) -> str:
    """Safely quote a Snowflake identifier."""
    if not _IDENTIFIER_PATTERN.match(identifier):
        raise ValueError(f"Invalid Snowflake identifier: {identifier}")
    return f'"{identifier.upper()}"'


def qualify_table_name(table_name: str) -> str:
    """Validate and quote a one-, two-, or three-part Snowflake table name."""
    parts = [part.strip() for part in table_name.split(".")]
    if not 1 <= len(parts) <= 3 or any(not part for part in parts):
        raise ValueError("table_name must be a one-, two-, or three-part Snowflake name")
    return ".".join(quote_identifier(part) for part in parts)


def describe_table(session: Any, table_name: str) -> list[dict[str, Any]]:
    """Return Snowflake DESCRIBE TABLE metadata."""
    qualified_name = qualify_table_name(table_name)
    rows = session.sql(f"DESCRIBE TABLE {qualified_name}").collect()
    return [row.as_dict() for row in rows]


def get_table_profile(session: Any, table_name: str) -> dict[str, Any]:
    """Return basic row, column, and duplicate counts for a Snowflake table."""
    qualified_name = qualify_table_name(table_name)
    metadata = describe_table(session, table_name)
    row_count = session.sql(f"SELECT COUNT(*) AS ROW_COUNT FROM {qualified_name}").collect()[0][
        "ROW_COUNT"
    ]
    duplicate_count = session.sql(
        f"""
        SELECT
            (SELECT COUNT(*) FROM {qualified_name})
            - (SELECT COUNT(*) FROM (SELECT DISTINCT * FROM {qualified_name}))
            AS DUPLICATE_ROWS
        """
    ).collect()[0]["DUPLICATE_ROWS"]

    return {
        "table_name": table_name,
        "row_count": int(row_count),
        "column_count": len(metadata),
        "duplicate_rows": int(duplicate_count),
    }


def missing_values_report(session: Any, table_name: str) -> list[dict[str, Any]]:
    """Return missing-value counts and percentages for every table column."""
    qualified_name = qualify_table_name(table_name)
    columns = [row["name"] for row in describe_table(session, table_name)]
    total_rows = session.sql(f"SELECT COUNT(*) AS ROW_COUNT FROM {qualified_name}").collect()[0][
        "ROW_COUNT"
    ]

    if total_rows == 0:
        return [
            {"column": column, "missing_count": 0, "missing_percent": 0.0}
            for column in columns
        ]

    selects = []
    for column in columns:
        quoted_column = quote_identifier(column)
        selects.append(
            f"""
            SELECT
                '{column}' AS COLUMN_NAME,
                COUNT_IF({quoted_column} IS NULL) AS MISSING_COUNT,
                ROUND(100 * COUNT_IF({quoted_column} IS NULL) / COUNT(*), 2) AS MISSING_PERCENT
            FROM {qualified_name}
            """
        )

    rows = session.sql(" UNION ALL ".join(selects)).collect()
    return [
        {
            "column": row["COLUMN_NAME"],
            "missing_count": int(row["MISSING_COUNT"]),
            "missing_percent": float(row["MISSING_PERCENT"]),
        }
        for row in rows
    ]


def numeric_summary(session: Any, table_name: str) -> list[dict[str, Any]]:
    """Return min, max, average, and standard deviation for numeric columns."""
    qualified_name = qualify_table_name(table_name)
    numeric_types = ("NUMBER", "DECIMAL", "NUMERIC", "INT", "INTEGER", "FLOAT", "DOUBLE", "REAL")
    numeric_columns = [
        row["name"]
        for row in describe_table(session, table_name)
        if str(row["type"]).upper().startswith(numeric_types)
    ]

    summaries = []
    for column in numeric_columns:
        quoted_column = quote_identifier(column)
        row = session.sql(
            f"""
            SELECT
                MIN({quoted_column}) AS MIN_VALUE,
                MAX({quoted_column}) AS MAX_VALUE,
                AVG({quoted_column}) AS AVG_VALUE,
                STDDEV({quoted_column}) AS STDDEV_VALUE
            FROM {qualified_name}
            """
        ).collect()[0]
        summaries.append(
            {
                "column": column,
                "min": row["MIN_VALUE"],
                "max": row["MAX_VALUE"],
                "average": row["AVG_VALUE"],
                "stddev": row["STDDEV_VALUE"],
            }
        )

    return summaries
