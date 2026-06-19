from __future__ import annotations

from io import StringIO

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="AI Decision Intelligence Platform",
    page_icon=":bar_chart:",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_csv(file_content: bytes) -> pd.DataFrame:
    return pd.read_csv(StringIO(file_content.decode("utf-8-sig")))


def get_column_groups(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    numeric_columns = df.select_dtypes(include="number").columns.tolist()
    date_columns = []

    for column in df.columns:
        if column in numeric_columns:
            continue

        parsed = pd.to_datetime(df[column], errors="coerce")
        if parsed.notna().mean() >= 0.8:
            date_columns.append(column)

    categorical_columns = [
        column
        for column in df.columns
        if column not in numeric_columns and column not in date_columns
    ]

    return numeric_columns, categorical_columns, date_columns


def build_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    report = pd.DataFrame(
        {
            "Column": df.columns,
            "Type": [str(dtype) for dtype in df.dtypes],
            "Missing": df.isna().sum().values,
            "Missing %": (df.isna().mean().values * 100).round(2),
            "Unique": df.nunique(dropna=True).values,
        }
    )
    return report.sort_values(["Missing %", "Unique"], ascending=[False, False])


def summarize_numeric_signal(series: pd.Series) -> list[str]:
    cleaned = series.dropna()
    if cleaned.empty:
        return ["No non-empty values are available for this metric."]

    mean_value = cleaned.mean()
    median_value = cleaned.median()
    q1 = cleaned.quantile(0.25)
    q3 = cleaned.quantile(0.75)
    outlier_limit = q3 + 1.5 * (q3 - q1)
    outlier_count = int((cleaned > outlier_limit).sum())

    insights = [
        f"Average value is {mean_value:,.2f}; median is {median_value:,.2f}.",
    ]

    if mean_value > median_value * 1.2:
        insights.append("The distribution is pulled upward by high-value records.")
    elif median_value > mean_value * 1.2:
        insights.append("Most records are higher than the average, suggesting low-end drag.")
    else:
        insights.append("The mean and median are close, so the metric is fairly balanced.")

    if outlier_count:
        insights.append(
            f"{outlier_count:,} records sit above the usual high range and may deserve review."
        )

    return insights


def render_overview(df: pd.DataFrame, quality_report: pd.DataFrame) -> None:
    rows, columns = df.shape
    duplicate_rows = int(df.duplicated().sum())
    missing_cells = int(df.isna().sum().sum())

    metric_columns = st.columns(4)
    metric_columns[0].metric("Rows", f"{rows:,}")
    metric_columns[1].metric("Columns", f"{columns:,}")
    metric_columns[2].metric("Missing cells", f"{missing_cells:,}")
    metric_columns[3].metric("Duplicate rows", f"{duplicate_rows:,}")

    st.subheader("Data Preview")
    st.dataframe(df.head(100), use_container_width=True)

    st.subheader("Data Quality")
    st.dataframe(quality_report, use_container_width=True, hide_index=True)


def render_profile(df: pd.DataFrame, numeric_columns: list[str]) -> None:
    if not numeric_columns:
        st.info("No numeric columns were found for statistical profiling.")
        return

    st.subheader("Numeric Summary")
    st.dataframe(df[numeric_columns].describe().T, use_container_width=True)

    st.subheader("Correlation Snapshot")
    if len(numeric_columns) < 2:
        st.info("Add at least two numeric columns to calculate correlations.")
        return

    corr = df[numeric_columns].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    image = ax.imshow(corr, cmap="Blues", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr.index)), corr.index)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Numeric Correlation")
    st.pyplot(fig, clear_figure=True)


def render_explorer(
    df: pd.DataFrame,
    numeric_columns: list[str],
    categorical_columns: list[str],
    date_columns: list[str],
) -> None:
    if not numeric_columns:
        st.info("Upload data with numeric columns to unlock visual exploration.")
        return

    left, right = st.columns([1, 2])
    selected_metric = left.selectbox("Metric", numeric_columns)
    chart_type = left.radio("View", ["Distribution", "Top categories", "Trend"], horizontal=True)

    with right:
        if chart_type == "Distribution":
            fig, ax = plt.subplots(figsize=(8, 4))
            df[selected_metric].dropna().hist(ax=ax, bins=30)
            ax.set_title(f"Distribution of {selected_metric}")
            ax.set_xlabel(selected_metric)
            ax.set_ylabel("Records")
            st.pyplot(fig, clear_figure=True)

        elif chart_type == "Top categories":
            if not categorical_columns:
                st.info("No categorical columns were found for grouped analysis.")
                return

            category = left.selectbox("Group by", categorical_columns)
            grouped = (
                df.groupby(category, dropna=False)[selected_metric]
                .mean()
                .sort_values(ascending=False)
                .head(10)
            )
            st.bar_chart(grouped)

        else:
            if not date_columns:
                st.info("No date-like columns were found for trend analysis.")
                return

            date_column = left.selectbox("Date column", date_columns)
            trend_df = df[[date_column, selected_metric]].copy()
            trend_df[date_column] = pd.to_datetime(trend_df[date_column], errors="coerce")
            trend_df = (
                trend_df.dropna()
                .set_index(date_column)
                .sort_index()
                .resample("ME")[selected_metric]
                .mean()
            )
            st.line_chart(trend_df)


def render_decision_insights(df: pd.DataFrame, numeric_columns: list[str]) -> None:
    if not numeric_columns:
        st.info("Decision insights need at least one numeric column.")
        return

    selected_metric = st.selectbox("Focus metric", numeric_columns)
    insights = summarize_numeric_signal(df[selected_metric])

    st.subheader("Recommended Decision Focus")
    for insight in insights:
        st.write(f"- {insight}")

    missing_rate = df.isna().mean().sort_values(ascending=False)
    high_missing = missing_rate[missing_rate > 0.2]
    if not high_missing.empty:
        st.warning(
            "Several fields have more than 20% missing values. Treat downstream predictions "
            "from this dataset as directional until the data is cleaned."
        )

    st.subheader("Next Best Actions")
    st.write(
        "- Validate columns with high missing values before building a prediction model.\n"
        "- Review high-value outliers to decide whether they are opportunities, errors, or risks.\n"
        "- Choose a target outcome column, then connect this screen to a supervised model."
    )


def main() -> None:
    st.title("AI-Powered Decision Intelligence Platform")
    st.caption("Upload structured data, profile quality, explore patterns, and turn them into decisions.")

    with st.sidebar:
        st.header("Dataset")
        uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
        st.divider()
        st.write("Supported now: CSV profiling, quality checks, numeric insights, and quick visuals.")

    if uploaded_file is None:
        st.info("Upload a CSV file to start the analysis.")
        return

    try:
        df = load_csv(uploaded_file.getvalue())
    except UnicodeDecodeError:
        st.error("This file could not be decoded as UTF-8. Please export it as a UTF-8 CSV and try again.")
        return
    except pd.errors.EmptyDataError:
        st.error("The uploaded CSV is empty.")
        return
    except pd.errors.ParserError as exc:
        st.error(f"The uploaded CSV could not be parsed: {exc}")
        return

    if df.empty:
        st.warning("The uploaded CSV has headers but no rows to analyze.")
        return

    numeric_columns, categorical_columns, date_columns = get_column_groups(df)
    quality_report = build_quality_report(df)

    tabs = st.tabs(["Overview", "Profile", "Explore", "Decision Insights"])
    with tabs[0]:
        render_overview(df, quality_report)
    with tabs[1]:
        render_profile(df, numeric_columns)
    with tabs[2]:
        render_explorer(df, numeric_columns, categorical_columns, date_columns)
    with tabs[3]:
        render_decision_insights(df, numeric_columns)


if __name__ == "__main__":
    main()
