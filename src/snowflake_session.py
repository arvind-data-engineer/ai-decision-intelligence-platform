from __future__ import annotations

import os
from typing import Any


def get_connection_parameters() -> dict[str, str]:
    """Read Snowflake connection settings from environment variables."""
    required_keys = {
        "account": "SNOWFLAKE_ACCOUNT",
        "user": "SNOWFLAKE_USER",
        "password": "SNOWFLAKE_PASSWORD",
        "role": "SNOWFLAKE_ROLE",
        "warehouse": "SNOWFLAKE_WAREHOUSE",
        "database": "SNOWFLAKE_DATABASE",
        "schema": "SNOWFLAKE_SCHEMA",
    }

    parameters = {
        key: os.environ[env_key]
        for key, env_key in required_keys.items()
        if os.environ.get(env_key)
    }
    missing = [env_key for env_key in required_keys.values() if not os.environ.get(env_key)]

    if missing:
        raise EnvironmentError(
            "Missing Snowflake environment variables: " + ", ".join(missing)
        )

    return parameters


def create_session(connection_parameters: dict[str, str] | None = None) -> Any:
    """Create a Snowpark Session."""
    try:
        from snowflake.snowpark import Session
    except ImportError as exc:
        raise ImportError(
            "snowflake-snowpark-python is required. Install it with: "
            "pip install snowflake-snowpark-python"
        ) from exc

    return Session.builder.configs(connection_parameters or get_connection_parameters()).create()


def close_session(session: Any) -> None:
    """Close a Snowpark session if it supports close()."""
    close = getattr(session, "close", None)
    if callable(close):
        close()
