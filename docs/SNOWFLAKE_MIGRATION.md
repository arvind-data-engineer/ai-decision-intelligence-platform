# Snowflake Migration Guide

This project can move from a local Streamlit prototype to a Snowflake-centered architecture.

## Target Architecture

- Snowflake stores the source data.
- Snowpark Python performs profiling, cleaning, feature preparation, and model workflows.
- Cortex AI generates decision recommendations from table profiles and business goals.
- Snowflake Native App packages the app for installation and sharing.
- Snowflake CLI manages package creation, deployment, and release workflows.

## Local Environment Variables

Set these before using `src/snowflake_session.py` locally:

```powershell
$env:SNOWFLAKE_ACCOUNT="your_account"
$env:SNOWFLAKE_USER="your_user"
$env:SNOWFLAKE_PASSWORD="your_password"
$env:SNOWFLAKE_ROLE="your_role"
$env:SNOWFLAKE_WAREHOUSE="your_warehouse"
$env:SNOWFLAKE_DATABASE="your_database"
$env:SNOWFLAKE_SCHEMA="your_schema"
```

## Example Local Python Usage

```python
from src.cortex_ai import generate_cortex_recommendations
from src.snowflake_session import create_session, close_session

session = create_session()

try:
    response = generate_cortex_recommendations(
        session=session,
        table_name="MY_DATABASE.MY_SCHEMA.MY_TABLE",
        business_goal="Find operational risks and recommend next decisions.",
        model="claude-3-5-sonnet",
    )
    print(response)
finally:
    close_session(session)
```

## Native App Skeleton

The `snowflake_app/` folder contains:

- `manifest.yml`: Native App metadata and privileges.
- `setup.sql`: App roles, schema, and a basic Cortex recommendation procedure.
- `readme.md`: Package description.

The `snowflake.yml` file is a starter project definition for Snowflake CLI. Adjust account,
role, warehouse, database, and Native App packaging settings to match your Snowflake environment.

## Important Note

This does not delete `app.py`. Keep it as a quick local prototype while building the Snowflake
version. Once the Snowflake app is working, `app.py` can be removed or turned into a small local
admin/test client.
