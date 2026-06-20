from __future__ import annotations

import base64
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from io import BytesIO
from io import StringIO
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from src.ai_recommendation import generate_recommendations
from src.data_cleaning import advanced_clean_dataset, clean_dataset
from src.insights import (
    basic_summary,
    correlation_report,
    generate_text_insights,
    missing_values_report,
    numeric_summary,
)
from src.prediction import train_model


APP_TITLE = "AI Decision Intelligence Platform"
APP_URL = "http://localhost:8501"
APP_PORT = "8501"
SAMPLE_DATA_PATH = Path("data/sample_sales.csv")
HERO_IMAGE_PATH = Path("assets/decision-hero.png")


def streamlit_server_is_running() -> bool:
    try:
        with urllib.request.urlopen(f"{APP_URL}/_stcore/health", timeout=1) as response:
            return response.status == 200
    except (OSError, urllib.error.URLError):
        return False


def launch_streamlit() -> None:
    """Allow VS Code's normal Python run button to launch the browser app."""
    if streamlit_server_is_running():
        webbrowser.open(APP_URL)
        print(f"App is already running: {APP_URL}")
        return

    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        __file__,
        "--server.port",
        APP_PORT,
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]
    process = subprocess.Popen(command)
    time.sleep(2)
    webbrowser.open(APP_URL)
    process.wait()


def running_inside_streamlit() -> bool:
    return get_script_run_ctx() is not None


def load_csv_bytes(file_content: bytes) -> pd.DataFrame:
    return pd.read_csv(StringIO(file_content.decode("utf-8-sig")))


def load_json_bytes(file_content: bytes) -> pd.DataFrame:
    text = file_content.decode("utf-8-sig")
    try:
        return pd.read_json(StringIO(text))
    except ValueError:
        data = json.loads(text)
        if isinstance(data, dict):
            for value in data.values():
                if isinstance(value, list):
                    return pd.json_normalize(value)
        return pd.json_normalize(data)


def load_uploaded_file(uploaded_file) -> pd.DataFrame:
    file_name = uploaded_file.name.lower()
    file_content = uploaded_file.getvalue()

    if file_name.endswith(".csv"):
        return load_csv_bytes(file_content)
    if file_name.endswith((".xlsx", ".xls")):
        return pd.read_excel(BytesIO(file_content))
    if file_name.endswith(".json"):
        return load_json_bytes(file_content)

    raise ValueError("Unsupported file type. Upload a CSV, Excel, or JSON file.")


def load_sample_data() -> pd.DataFrame:
    if not SAMPLE_DATA_PATH.exists():
        raise FileNotFoundError(f"Sample file not found: {SAMPLE_DATA_PATH}")
    return pd.read_csv(SAMPLE_DATA_PATH)


def dataframe_to_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def image_data_uri(image_path: Path) -> str:
    if not image_path.exists():
        return ""
    encoded = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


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
    report = missing_values_report(df).rename(
        columns={
            "column": "Column",
            "missing_count": "Missing",
            "missing_percent": "Missing %",
        }
    )
    report.insert(1, "Type", [str(df[column].dtype) for column in report["Column"]])
    report["Unique"] = [df[column].nunique(dropna=True) for column in report["Column"]]
    return report.sort_values(["Missing %", "Unique"], ascending=[False, False])


def render_theme() -> None:
    css = """
        <style>
            :root {
                --ink: #10242b;
                --muted: #53666f;
                --page: #eef5f5;
                --panel: #ffffff;
                --soft-panel: #f7fbfb;
                --border: #d9e6e7;
                --teal: #007d83;
                --cyan: #13a8ba;
                --gold: #b98421;
                --blue: #245f7d;
            }

            .stApp {
                background:
                    linear-gradient(180deg, #f7fbfb 0%, var(--page) 44%, #f7fbfb 100%),
                    radial-gradient(circle at 84% 80px, rgba(19, 168, 186, 0.16), transparent 32%),
                    radial-gradient(circle at 20% 120px, rgba(185, 132, 33, 0.12), transparent 28%);
                color: var(--ink);
            }

            .block-container {
                max-width: 1240px;
                padding-top: 1.2rem;
                padding-bottom: 3rem;
            }

            [data-testid="stSidebar"] {
                background: #ffffff;
                border-right: 1px solid var(--border);
            }

            [data-testid="stSidebar"] * {
                color: var(--ink);
            }

            [data-testid="stSidebar"] p,
            [data-testid="stSidebar"] label {
                color: var(--muted);
            }

            .hero {
                min-height: auto;
                display: block;
                padding: 1rem 0 1.25rem;
                color: var(--ink);
            }

            .hero-chip {
                width: fit-content;
                padding: 0.5rem 0.8rem;
                border: 1px solid #b8dddf;
                border-radius: 999px;
                background: #e8f7f8;
                color: var(--teal);
                font-size: 0.9rem;
                font-weight: 850;
                letter-spacing: 0;
                text-transform: uppercase;
            }

            .hero-chip span {
                color: var(--blue);
            }

            .hero h1 {
                max-width: 920px;
                margin: 0.95rem 0 0.75rem;
                color: var(--ink);
                font-size: 2.35rem;
                line-height: 1.12;
                letter-spacing: 0;
            }

            .hero p {
                max-width: 760px;
                color: var(--muted);
                font-size: 1.02rem;
                line-height: 1.6;
            }

            .hero-row {
                display: grid;
                grid-template-columns: repeat(4, minmax(0, 1fr));
                gap: 0.75rem;
                margin-top: 1rem;
            }

            .hero-pill {
                padding: 0.8rem;
                border: 1px solid var(--border);
                border-radius: 8px;
                background: #ffffff;
                box-shadow: 0 10px 24px rgba(12, 47, 56, 0.06);
            }

            .hero-pill strong {
                display: block;
                color: var(--ink);
                font-size: 0.98rem;
            }

            .hero-pill span {
                display: block;
                color: var(--muted);
                font-size: 0.78rem;
                margin-top: 0.2rem;
            }

            .hero-cta-row {
                display: flex;
                flex-wrap: wrap;
                gap: 0.7rem;
                margin-top: 1.4rem;
            }

            .hero-cta {
                display: inline-block;
                padding: 0.72rem 0.95rem;
                border-radius: 8px;
                color: #ffffff;
                font-weight: 780;
                background: linear-gradient(135deg, var(--teal), var(--cyan));
                box-shadow: 0 16px 34px rgba(0, 133, 140, 0.28);
            }

            .hero-ghost {
                display: inline-block;
                padding: 0.72rem 0.95rem;
                border-radius: 8px;
                color: var(--teal);
                font-weight: 750;
                border: 1px solid #b8dddf;
                background: #ffffff;
            }

            .workflow-strip {
                display: grid;
                grid-template-columns: repeat(4, minmax(160px, 1fr));
                gap: 0.8rem;
                margin: 0 0 1.25rem;
            }

            .workflow-card {
                background: rgba(255, 255, 255, 0.96);
                border: 1px solid var(--border);
                border-radius: 8px;
                padding: 1rem;
                box-shadow: 0 18px 44px rgba(12, 47, 56, 0.1);
            }

            .workflow-card span {
                display: block;
                color: var(--teal);
                font-weight: 820;
                font-size: 0.78rem;
                margin-bottom: 0.35rem;
            }

            .workflow-card strong {
                display: block;
                color: var(--ink);
                font-size: 1rem;
                margin-bottom: 0.2rem;
            }

            .workflow-card p {
                margin: 0;
                color: var(--muted);
                font-size: 0.86rem;
                line-height: 1.45;
            }

            .services-grid {
                display: grid;
                grid-template-columns: repeat(3, minmax(0, 1fr));
                gap: 1rem;
                margin-top: 1rem;
            }

            .service-card {
                background: var(--panel);
                border: 1px solid var(--border);
                border-radius: 8px;
                padding: 1.15rem;
                box-shadow: 0 18px 42px rgba(12, 47, 56, 0.08);
                position: relative;
                overflow: hidden;
            }

            .service-card::before {
                content: "";
                position: absolute;
                inset: 0 0 auto;
                height: 4px;
                background: linear-gradient(90deg, var(--teal), var(--gold));
            }

            .service-card h3 {
                margin: 0.2rem 0 0.45rem;
                font-size: 1.05rem;
                color: var(--ink);
            }

            .service-card p {
                margin: 0;
                color: var(--muted);
                line-height: 1.55;
                font-size: 0.92rem;
            }

            .service-band {
                margin-top: 1.1rem;
                background: linear-gradient(135deg, rgba(0, 133, 140, 0.14), rgba(32, 92, 122, 0.12), rgba(201, 145, 47, 0.12));
                border: 1px solid var(--border);
                border-radius: 8px;
                padding: 1rem 1.1rem;
            }

            .surface {
                background: var(--panel);
                border: 1px solid var(--border);
                border-radius: 8px;
                padding: 1.05rem 1.1rem;
                box-shadow: 0 18px 44px rgba(12, 47, 56, 0.08);
            }

            div[data-testid="stMetric"] {
                background: var(--panel);
                border: 1px solid var(--border);
                border-radius: 8px;
                padding: 1rem;
                box-shadow: 0 18px 42px rgba(12, 47, 56, 0.08);
            }

            div[data-testid="stMetric"] label {
                color: var(--muted);
                font-weight: 750;
            }

            .stButton > button,
            .stDownloadButton > button {
                border-radius: 8px;
                border: 1px solid rgba(0, 133, 140, 0.24);
                background: linear-gradient(135deg, var(--teal), var(--cyan));
                color: white;
                font-weight: 750;
            }

            .stTabs [data-baseweb="tab-list"] {
                gap: 0.35rem;
                background: #ffffff;
                border: 1px solid var(--border);
                border-radius: 12px;
                padding: 0.45rem;
                box-shadow: 0 14px 34px rgba(12, 47, 56, 0.06);
                flex-wrap: wrap;
            }

            .stTabs [data-baseweb="tab"] {
                border-radius: 9px;
                font-weight: 750;
                background: transparent;
                padding: 0.45rem 0.75rem;
                min-height: 2.25rem;
            }

            .stTabs [aria-selected="true"] {
                background: #e8f7f8;
                color: var(--teal);
                box-shadow: none;
            }

            h2, h3 {
                letter-spacing: 0;
                color: var(--ink);
            }

            @media (max-width: 900px) {
                .hero-row,
                .workflow-strip,
                .services-grid {
                    grid-template-columns: 1fr;
                }

                .hero h1 {
                    font-size: 1.9rem;
                }
            }
        </style>
        """
    st.markdown(
        css,
        unsafe_allow_html=True,
    )


def render_hero() -> None:
    st.markdown(
        """
        <section class="hero">
            <div class="hero-chip"><span>AI-powered</span> decision intelligence</div>
            <h1>From raw data files to predictions, drivers, and next best actions.</h1>
            <p>
                Upload CSV, Excel, or JSON data. The app profiles quality, cleans records,
                explores patterns, recommends decisions, and trains an explainable model.
            </p>
            <div class="hero-cta-row">
                <span class="hero-cta">Upload CSV, Excel, or JSON</span>
                <span class="hero-ghost">Or try sample sales data</span>
            </div>
            <div class="hero-row">
                <div class="hero-pill"><strong>Analyze</strong><span>Quality and structure</span></div>
                <div class="hero-pill"><strong>Explore</strong><span>Charts and trends</span></div>
                <div class="hero-pill"><strong>Predict</strong><span>Model and drivers</span></div>
                <div class="hero-pill"><strong>Recommend</strong><span>Next best actions</span></div>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_workflow_strip() -> None:
    st.markdown(
        """
        <section class="workflow-strip">
            <div class="workflow-card">
                <span>01</span>
                <strong>Load Data</strong>
                <p>Upload CSV, Excel, or JSON data, or use the sample dataset to start immediately.</p>
            </div>
            <div class="workflow-card">
                <span>02</span>
                <strong>Profile Quality</strong>
                <p>Review missing values, duplicates, column types, and summary statistics.</p>
            </div>
            <div class="workflow-card">
                <span>03</span>
                <strong>Predict Outcome</strong>
                <p>Train a baseline model and see the drivers behind predictions.</p>
            </div>
            <div class="workflow-card">
                <span>04</span>
                <strong>Recommend Action</strong>
                <p>Convert analysis into practical business next steps.</p>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state() -> None:
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown('<div class="surface">', unsafe_allow_html=True)
        st.subheader("Start your analysis")
        st.write(
            "Use the sidebar to upload a CSV, Excel, or JSON file. You can also switch to the sample dataset "
            "to see the complete workflow immediately."
        )
        st.write("Expected workflow: analyze data, clean it, explore patterns, generate recommendations, and predict an outcome.")
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.info("Choose a data source in the sidebar to begin.")


def render_metric_row(df: pd.DataFrame) -> None:
    summary = basic_summary(df)
    columns = st.columns(4)
    columns[0].metric("Rows", f"{summary['rows']:,}")
    columns[1].metric("Columns", f"{summary['columns']:,}")
    columns[2].metric("Missing Cells", f"{summary['missing_cells']:,}")
    columns[3].metric("Duplicate Rows", f"{summary['duplicate_rows']:,}")


def render_dashboard(df: pd.DataFrame) -> None:
    render_metric_row(df)

    st.subheader("Decision Workspace")
    render_data_preview(df, title="Full Data Preview", key_prefix="dashboard_preview")

    st.subheader("Executive Insights")
    for insight in generate_text_insights(df):
        st.write(f"- {insight}")


def render_data_preview(df: pd.DataFrame, title: str = "Data Preview", key_prefix: str = "preview") -> None:
    st.subheader(title)
    if len(df) <= 5000:
        st.caption(f"Showing all {len(df):,} rows and {df.shape[1]:,} columns.")
        preview_df = df
    else:
        row_limit = st.number_input(
            "Rows to display",
            min_value=100,
            max_value=len(df),
            value=5000,
            step=500,
            key=f"{key_prefix}_row_limit",
        )
        st.caption(f"Showing {row_limit:,} of {len(df):,} rows.")
        preview_df = df.head(int(row_limit))

    st.dataframe(preview_df, use_container_width=True, height=520)


def render_services() -> None:
    st.subheader("Services Offered")
    st.write(
        "This platform can be positioned as a decision intelligence service for teams that "
        "need faster analysis, prediction, and action recommendations from business data."
    )

    st.markdown(
        """
        <div class="services-grid">
            <div class="service-card">
                <h3>Data Analysis</h3>
                <p>Upload CSV, Excel, or JSON data, inspect rows and columns, check missing values, and understand dataset structure.</p>
            </div>
            <div class="service-card">
                <h3>Data Cleaning</h3>
                <p>Remove duplicate records, standardize column names, fill missing values, and download a cleaned dataset.</p>
            </div>
            <div class="service-card">
                <h3>Prediction Models</h3>
                <p>Choose an outcome column and train a baseline machine learning model for regression or classification.</p>
            </div>
            <div class="service-card">
                <h3>Model Explainability</h3>
                <p>View feature importance so business users can understand which columns are influencing predictions.</p>
            </div>
            <div class="service-card">
                <h3>Decision Recommendations</h3>
                <p>Generate practical next steps based on data quality, metric behavior, and business performance signals.</p>
            </div>
            <div class="service-card">
                <h3>Snowflake AI Ready</h3>
                <p>Use the Snowflake and Cortex modules as a path toward warehouse-scale AI recommendations and native app packaging.</p>
            </div>
        </div>
        <div class="service-band">
            <strong>Best fit:</strong> sales analysis, customer churn prediction, operations monitoring,
            cost optimization, demand forecasting, and KPI performance review.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Prediction Service Examples")
    examples = pd.DataFrame(
        [
            {
                "Use Case": "Sales Forecasting",
                "Target Column": "sales",
                "Business Value": "Estimate future sales and identify revenue drivers.",
            },
            {
                "Use Case": "Customer Churn",
                "Target Column": "churn",
                "Business Value": "Predict customers likely to leave and plan retention actions.",
            },
            {
                "Use Case": "Profit Risk",
                "Target Column": "profit",
                "Business Value": "Find factors that improve or reduce profitability.",
            },
            {
                "Use Case": "Operational Delay",
                "Target Column": "delay_status",
                "Business Value": "Predict delays and prioritize process improvements.",
            },
        ]
    )
    st.dataframe(examples, use_container_width=True, hide_index=True)


def render_data_quality(df: pd.DataFrame) -> None:
    quality_report = build_quality_report(df)

    st.subheader("Column Health")
    st.dataframe(quality_report, use_container_width=True, hide_index=True)

    missing_columns = quality_report[quality_report["Missing"] > 0]
    if missing_columns.empty:
        st.success("No missing values found in this dataset.")
        return

    st.subheader("Missing Values by Column")
    chart_data = missing_columns.set_index("Column")["Missing %"]
    st.bar_chart(chart_data)


def render_cleaning(original_df: pd.DataFrame, cleaned_df: pd.DataFrame, cleaning_level: str) -> None:
    original = basic_summary(original_df)
    cleaned = basic_summary(cleaned_df)

    st.subheader(f"{cleaning_level} Impact")
    columns = st.columns(4)
    columns[0].metric("Rows", f"{cleaned['rows']:,}", cleaned["rows"] - original["rows"])
    columns[1].metric("Columns", f"{cleaned['columns']:,}", cleaned["columns"] - original["columns"])
    columns[2].metric(
        "Missing Cells",
        f"{cleaned['missing_cells']:,}",
        cleaned["missing_cells"] - original["missing_cells"],
    )
    columns[3].metric(
        "Duplicate Rows",
        f"{cleaned['duplicate_rows']:,}",
        cleaned["duplicate_rows"] - original["duplicate_rows"],
    )

    render_data_preview(cleaned_df, title="Full Cleaned Data Preview", key_prefix="cleaned_preview")
    st.download_button(
        "Download Cleaned CSV",
        data=dataframe_to_csv(cleaned_df),
        file_name="cleaned_dataset.csv",
        mime="text/csv",
    )


def render_profile(df: pd.DataFrame, numeric_columns: list[str]) -> None:
    if not numeric_columns:
        st.info("No numeric columns found for profiling.")
        return

    st.subheader("Numeric Summary")
    st.dataframe(numeric_summary(df), use_container_width=True)

    corr = correlation_report(df)
    if corr.empty:
        st.info("At least two numeric columns are needed for correlation.")
        return

    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(8, 5))
    image = ax.imshow(corr, cmap="GnBu", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr.index)), corr.index)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    st.pyplot(fig, clear_figure=True)


def render_explore(
    df: pd.DataFrame,
    numeric_columns: list[str],
    categorical_columns: list[str],
    date_columns: list[str],
) -> None:
    if not numeric_columns:
        st.info("Upload data with numeric columns to explore charts.")
        return

    controls, chart = st.columns([1, 2])
    metric = controls.selectbox("Metric", numeric_columns)
    view = controls.radio("Chart", ["Distribution", "Category comparison", "Trend"], horizontal=False)

    with chart:
        if view == "Distribution":
            fig, ax = plt.subplots(figsize=(8, 4))
            df[metric].dropna().hist(ax=ax, bins=30, color="#00858c")
            ax.set_title(f"Distribution of {metric}")
            ax.set_xlabel(metric)
            ax.set_ylabel("Rows")
            st.pyplot(fig, clear_figure=True)
        elif view == "Category comparison":
            if not categorical_columns:
                st.info("No categorical columns found.")
                return
            category = controls.selectbox("Group by", categorical_columns)
            grouped = (
                df.groupby(category, dropna=False)[metric]
                .mean()
                .sort_values(ascending=False)
                .head(10)
            )
            st.bar_chart(grouped)
        else:
            if not date_columns:
                st.info("No date-like columns found.")
                return
            date_column = controls.selectbox("Date column", date_columns)
            trend_df = df[[date_column, metric]].copy()
            trend_df[date_column] = pd.to_datetime(trend_df[date_column], errors="coerce")
            trend_df = (
                trend_df.dropna()
                .set_index(date_column)
                .sort_index()
                .resample("ME")[metric]
                .mean()
            )
            st.line_chart(trend_df)


def render_recommendations(df: pd.DataFrame, numeric_columns: list[str]) -> None:
    st.subheader("Decision Recommendations")
    focus_column = st.selectbox("Focus metric", numeric_columns) if numeric_columns else None
    recommendations = generate_recommendations(df, focus_column)

    for index, recommendation in enumerate(recommendations, start=1):
        st.markdown(f"**{index}.** {recommendation}")


def render_prediction(df: pd.DataFrame) -> None:
    if df.shape[0] < 10:
        st.info("Prediction needs at least 10 rows.")
        return

    target = st.selectbox("Outcome to predict", df.columns)
    if not st.button("Train Baseline Model"):
        st.caption("Choose a target column and train a baseline model to see metrics and drivers.")
        return

    try:
        with st.spinner("Training model and calculating feature importance..."):
            result = train_model(df, target_column=target)
    except Exception as exc:
        st.error(f"Training failed: {exc}")
        return

    st.success(f"Trained a {result.task_type} model for '{result.target_column}'.")

    metric_columns = st.columns(max(1, len(result.metrics)))
    for index, (name, value) in enumerate(result.metrics.items()):
        metric_columns[index].metric(name.replace("_", " ").title(), f"{value:,.3f}")

    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("Feature Importance")
        if result.feature_importance.empty:
            st.info("Feature importance was not available.")
        else:
            top_features = result.feature_importance.head(12).set_index("feature")["importance"]
            st.bar_chart(top_features)
    with right:
        st.subheader("Actual vs Predicted")
        st.dataframe(result.test_predictions.head(50), use_container_width=True, hide_index=True)

    with st.expander("View feature importance table"):
        st.dataframe(result.feature_importance, use_container_width=True, hide_index=True)


def get_dataset_from_sidebar() -> tuple[pd.DataFrame | None, list[str], str, float, bool]:
    with st.sidebar:
        st.header("Data Source")
        source = st.radio("Choose data", ["Upload file", "Use sample data"])

        df = None
        if source == "Upload file":
            uploaded_file = st.file_uploader(
                "Data file",
                type=["csv", "xlsx", "xls", "json"],
                help="Supported formats: CSV, Excel workbook, and JSON.",
            )
            if uploaded_file is not None:
                try:
                    df = load_uploaded_file(uploaded_file)
                except Exception as exc:
                    st.error(f"Could not load {uploaded_file.name}: {exc}")
                    df = None
                else:
                    st.success(f"Loaded {uploaded_file.name}")
                    st.caption(f"{df.shape[0]:,} rows x {df.shape[1]:,} columns")
        else:
            df = load_sample_data()
            st.caption(f"Loaded {SAMPLE_DATA_PATH}")

        columns_to_drop = []
        if df is not None and not df.empty:
            st.header("Column Control")
            columns_to_drop = st.multiselect(
                "Drop columns",
                options=df.columns.tolist(),
                help="Selected columns will be removed before cleaning, profiling, recommendations, and prediction.",
            )

        st.header("Cleaning")
        cleaning_level = st.radio(
            "Cleaning level",
            ["No cleaning", "Basic cleaning", "Advanced cleaning"],
            index=2,
        )
        missing_threshold = st.slider(
            "Drop columns missing above",
            min_value=0,
            max_value=100,
            value=50,
            step=5,
            format="%d%%",
        )
        use_cleaned_data = st.toggle("Use cleaned data across tabs", value=True)

    return df, columns_to_drop, cleaning_level, missing_threshold / 100, use_cleaned_data


def apply_selected_cleaning(
    df: pd.DataFrame,
    cleaning_level: str,
    missing_threshold: float,
) -> pd.DataFrame:
    if cleaning_level == "No cleaning":
        return df.copy()
    if cleaning_level == "Basic cleaning":
        return clean_dataset(df, missing_threshold=missing_threshold)
    return advanced_clean_dataset(df, missing_threshold=missing_threshold)


def render_cleaning_level_note(cleaning_level: str) -> None:
    notes = {
        "No cleaning": "Using the original uploaded data without automatic changes.",
        "Basic cleaning": "Standardizes column names, removes duplicates, drops highly missing columns, and fills missing values.",
        "Advanced cleaning": (
            "Adds text normalization, date parsing, numeric-text conversion, outlier capping, "
            "constant-column removal, duplicate removal, and missing-value handling."
        ),
    }
    st.caption(notes[cleaning_level])


def render_streamlit_app() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon=":bar_chart:", layout="wide")
    render_theme()
    render_hero()
    render_workflow_strip()

    try:
        df, columns_to_drop, cleaning_level, missing_threshold, use_cleaned_data = get_dataset_from_sidebar()
    except Exception as exc:
        st.error(f"Could not load data: {exc}")
        return

    if df is None:
        render_empty_state()
        return

    if df.empty:
        st.warning("The selected dataset has no rows.")
        return

    original_df = df
    if columns_to_drop:
        df = df.drop(columns=columns_to_drop)
        st.caption("Dropped columns: " + ", ".join(columns_to_drop))

    render_cleaning_level_note(cleaning_level)
    cleaned_df = apply_selected_cleaning(df, cleaning_level, missing_threshold)
    active_df = cleaned_df if use_cleaned_data else df
    numeric_columns, categorical_columns, date_columns = get_column_groups(active_df)

    tabs = st.tabs(
        [
            "Dashboard",
            "Services",
            "Quality",
            "Clean",
            "Profile",
            "Explore",
            "Actions",
            "Predict",
        ]
    )

    with tabs[0]:
        render_dashboard(active_df)
    with tabs[1]:
        render_services()
    with tabs[2]:
        render_data_quality(active_df)
    with tabs[3]:
        render_cleaning(df, cleaned_df, cleaning_level)
    with tabs[4]:
        render_profile(active_df, numeric_columns)
    with tabs[5]:
        render_explore(active_df, numeric_columns, categorical_columns, date_columns)
    with tabs[6]:
        render_recommendations(active_df, numeric_columns)
    with tabs[7]:
        render_prediction(active_df)


if __name__ == "__main__":
    if running_inside_streamlit():
        render_streamlit_app()
    else:
        launch_streamlit()
