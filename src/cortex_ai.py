from __future__ import annotations

import json
from typing import Any

from src.snowpark_decision_intelligence import (
    get_table_profile,
    missing_values_report,
    numeric_summary,
)


def ai_complete(session: Any, prompt: str, model: str = "claude-3-5-sonnet") -> str:
    """Call Snowflake Cortex AI_COMPLETE with a text prompt."""
    row = session.sql("SELECT AI_COMPLETE(?, ?) AS RESPONSE", params=[model, prompt]).collect()[0]
    return row["RESPONSE"]


def generate_cortex_recommendations(
    session: Any,
    table_name: str,
    business_goal: str,
    model: str = "claude-3-5-sonnet",
) -> str:
    """Generate decision recommendations from Snowflake table profiling results."""
    profile = get_table_profile(session, table_name)
    missing_report = missing_values_report(session, table_name)
    numeric_report = numeric_summary(session, table_name)

    prompt = f"""
You are an AI decision intelligence analyst.

Business goal:
{business_goal}

Dataset profile:
{json.dumps(profile, default=str, indent=2)}

Missing-value report:
{json.dumps(missing_report[:20], default=str, indent=2)}

Numeric summary:
{json.dumps(numeric_report[:20], default=str, indent=2)}

Return:
1. Key risks in the data
2. Most important business insights
3. Recommended next actions
4. Suggested prediction target, if one is obvious
"""
    return ai_complete(session, prompt, model=model)
