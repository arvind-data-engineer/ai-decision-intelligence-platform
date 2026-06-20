from __future__ import annotations

import base64
import json
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd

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
APP_HOST = "127.0.0.1"
APP_PORT = 8501
APP_URL = f"http://localhost:{APP_PORT}"
SAMPLE_DATA_PATH = Path("data/sample_sales.csv")
HERO_IMAGE_PATH = Path("assets/decision-hero.png")


def web_server_is_running() -> bool:
    try:
        with urllib.request.urlopen(f"{APP_URL}/api/health", timeout=1) as response:
            return response.status == 200
    except (OSError, urllib.error.URLError):
        return False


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


def load_file_bytes(file_name: str, file_content: bytes) -> pd.DataFrame:
    file_name = file_name.lower()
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


def parse_datetime_safely(series: pd.Series) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return pd.to_datetime(series, errors="coerce")


def get_column_groups(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    numeric_columns = df.select_dtypes(include="number").columns.tolist()
    date_columns = []

    for column in df.columns:
        if column in numeric_columns:
            continue
        parsed = parse_datetime_safely(df[column])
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


def apply_selected_cleaning(
    df: pd.DataFrame,
    columns_to_drop: list[str],
    cleaning_level: str,
    missing_threshold: float,
) -> pd.DataFrame:
    selected_columns = [column for column in columns_to_drop if column in df.columns]
    working_df = df.drop(columns=selected_columns) if selected_columns else df.copy()

    if cleaning_level == "Advanced":
        return advanced_clean_dataset(working_df, missing_threshold=missing_threshold)
    return clean_dataset(working_df, missing_threshold=missing_threshold)


def dataframe_payload(df: pd.DataFrame, rows: int = 12) -> list[dict[str, Any]]:
    text = df.head(rows).to_json(orient="records", date_format="iso")
    return json.loads(text)


def table_payload(df: pd.DataFrame, rows: int = 12) -> dict[str, Any]:
    return {
        "columns": [str(column) for column in df.columns],
        "records": dataframe_payload(df, rows=rows),
        "totalRows": int(len(df)),
    }


def frame_to_records(df: pd.DataFrame, rows: int = 50) -> list[dict[str, Any]]:
    if df.empty:
        return []
    return json.loads(df.head(rows).to_json(orient="records", date_format="iso"))


def chart_series(series: pd.Series, limit: int = 12) -> list[dict[str, Any]]:
    return [
        {"label": str(index), "value": float(value) if pd.notna(value) else 0.0}
        for index, value in series.head(limit).items()
    ]


def load_dataset_from_payload(payload: dict[str, Any]) -> pd.DataFrame:
    if payload.get("source") == "sample":
        return load_sample_data()

    file_name = payload.get("fileName") or ""
    file_base64 = payload.get("fileBase64") or ""
    if not file_name or not file_base64:
        raise ValueError("Choose the sample data or upload a CSV, Excel, or JSON file.")
    return load_file_bytes(file_name, base64.b64decode(file_base64))


def analyze_dataset(payload: dict[str, Any]) -> dict[str, Any]:
    original_df = load_dataset_from_payload(payload)
    cleaning_level = payload.get("cleaningLevel") or "Advanced"
    missing_threshold = float(payload.get("missingThreshold", 0.5))
    columns_to_drop = payload.get("columnsToDrop") or []
    cleaned_df = apply_selected_cleaning(
        original_df,
        columns_to_drop=columns_to_drop,
        cleaning_level=cleaning_level,
        missing_threshold=missing_threshold,
    )
    active_df = cleaned_df
    numeric_columns, categorical_columns, date_columns = get_column_groups(active_df)
    quality = build_quality_report(active_df)
    original_summary = basic_summary(original_df)
    cleaned_summary = basic_summary(cleaned_df)
    recommendations = generate_recommendations(
        active_df,
        numeric_columns[0] if numeric_columns else None,
    )
    missing_series = quality.set_index("Column")["Missing %"] if not quality.empty else pd.Series(dtype=float)

    return {
        "sourceName": "Sample sales data" if payload.get("source") == "sample" else payload.get("fileName"),
        "cleaningLevel": cleaning_level,
        "summary": cleaned_summary,
        "originalSummary": original_summary,
        "cleaningImpact": {
            "rows": cleaned_summary["rows"] - original_summary["rows"],
            "columns": cleaned_summary["columns"] - original_summary["columns"],
            "missingCells": cleaned_summary["missing_cells"] - original_summary["missing_cells"],
            "duplicateRows": cleaned_summary["duplicate_rows"] - original_summary["duplicate_rows"],
        },
        "columns": {
            "all": active_df.columns.tolist(),
            "numeric": numeric_columns,
            "categorical": categorical_columns,
            "date": date_columns,
        },
        "insights": generate_text_insights(active_df),
        "recommendations": recommendations,
        "quality": frame_to_records(quality, rows=30),
        "numericSummary": frame_to_records(numeric_summary(active_df), rows=30),
        "correlation": frame_to_records(correlation_report(active_df), rows=30),
        "missingChart": chart_series(missing_series[missing_series > 0], limit=10),
        "preview": table_payload(active_df, rows=16),
        "csvBase64": base64.b64encode(dataframe_to_csv(cleaned_df)).decode("ascii"),
    }


def train_prediction(payload: dict[str, Any]) -> dict[str, Any]:
    df = load_dataset_from_payload(payload)
    cleaned_df = apply_selected_cleaning(
        df,
        columns_to_drop=payload.get("columnsToDrop") or [],
        cleaning_level=payload.get("cleaningLevel") or "Advanced",
        missing_threshold=float(payload.get("missingThreshold", 0.5)),
    )
    target = payload.get("target")
    if not target:
        raise ValueError("Choose an outcome column before training.")

    result = train_model(cleaned_df, target_column=target)
    return {
        "taskType": result.task_type,
        "modelName": result.model_name,
        "targetColumn": result.target_column,
        "metrics": result.metrics,
        "featureImportance": frame_to_records(result.feature_importance, rows=12),
        "predictions": frame_to_records(result.test_predictions, rows=30),
    }


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>AI Decision Intelligence Platform</title>
  <style>
    :root {
      --ink: #10242b;
      --muted: #53666f;
      --page: #eef5f5;
      --panel: #ffffff;
      --soft: #f7fbfb;
      --border: #d9e6e7;
      --teal: #007d83;
      --cyan: #13a8ba;
      --gold: #b98421;
      --blue: #245f7d;
      --danger: #a33d2f;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }

    * { box-sizing: border-box; }
    body {
      margin: 0;
      color: var(--ink);
      background:
        linear-gradient(180deg, #f7fbfb 0%, var(--page) 42%, #ffffff 100%),
        radial-gradient(circle at 88% 4%, rgba(19, 168, 186, 0.18), transparent 28%),
        radial-gradient(circle at 10% 10%, rgba(185, 132, 33, 0.12), transparent 24%);
    }

    button, input, select { font: inherit; }
    button { cursor: pointer; }

    .topbar {
      position: sticky;
      top: 0;
      z-index: 10;
      backdrop-filter: blur(18px);
      background: rgba(247, 251, 251, 0.88);
      border-bottom: 1px solid rgba(217, 230, 231, 0.8);
    }

    .nav {
      width: min(1180px, calc(100% - 32px));
      margin: 0 auto;
      min-height: 68px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 10px;
      font-weight: 900;
      color: var(--ink);
    }

    .brand-mark {
      width: 34px;
      height: 34px;
      border-radius: 10px;
      background: linear-gradient(135deg, #005f66, #13a8ba 58%, #b98421);
      box-shadow: 0 12px 24px rgba(0, 125, 131, 0.24);
    }

    .nav-links {
      display: flex;
      gap: 18px;
      color: var(--muted);
      font-size: 0.94rem;
      font-weight: 750;
    }

    .shell {
      width: min(1280px, calc(100% - 32px));
      margin: 0 auto;
    }

    .hero {
      display: grid;
      grid-template-columns: minmax(0, 1.05fr) minmax(360px, 0.95fr);
      gap: 34px;
      align-items: center;
      min-height: calc(100vh - 112px);
      padding: 34px 0 24px;
    }

    .eyebrow {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      width: fit-content;
      padding: 8px 12px;
      border: 1px solid #b8dddf;
      border-radius: 999px;
      background: #e8f7f8;
      color: var(--teal);
      font-size: 0.82rem;
      font-weight: 900;
      text-transform: uppercase;
    }

    h1 {
      margin: 18px 0 14px;
      max-width: 780px;
      font-size: clamp(2.2rem, 5vw, 4.8rem);
      line-height: 0.96;
      letter-spacing: 0;
    }

    .hero-copy {
      max-width: 680px;
      color: var(--muted);
      font-size: 1.06rem;
      line-height: 1.7;
    }

    .hero-actions {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      margin-top: 24px;
    }

    .btn {
      min-height: 46px;
      border: 0;
      border-radius: 10px;
      padding: 0 18px;
      font-weight: 900;
      color: #ffffff;
      background:
        linear-gradient(180deg, rgba(255, 255, 255, 0.23), rgba(255, 255, 255, 0) 42%),
        linear-gradient(135deg, #005f66 0%, #089aa8 48%, #245f7d 100%);
      box-shadow:
        0 18px 34px rgba(0, 125, 131, 0.28),
        inset 0 1px 0 rgba(255, 255, 255, 0.3);
      transition: transform 160ms ease, box-shadow 160ms ease, filter 160ms ease;
    }

    .btn:hover {
      transform: translateY(-2px);
      filter: saturate(1.08) brightness(1.02);
      box-shadow: 0 24px 44px rgba(0, 125, 131, 0.34);
    }

    .btn:disabled {
      cursor: wait;
      filter: grayscale(0.2);
      opacity: 0.75;
      transform: none;
    }

    .btn.secondary {
      color: var(--teal);
      border: 1px solid #b8dddf;
      background: linear-gradient(180deg, #ffffff, #eefafa);
      box-shadow: 0 12px 26px rgba(12, 47, 56, 0.08);
    }

    .hero-visual {
      min-height: 520px;
      border-radius: 18px;
      background:
        linear-gradient(180deg, rgba(16, 36, 43, 0.08), rgba(16, 36, 43, 0.22)),
        url("/assets/decision-hero.png") center / cover;
      box-shadow: 0 28px 70px rgba(12, 47, 56, 0.2);
      position: relative;
      overflow: hidden;
    }

    .hero-visual::after {
      content: "";
      position: absolute;
      inset: auto 18px 18px;
      height: 132px;
      border: 1px solid rgba(255, 255, 255, 0.34);
      border-radius: 14px;
      background: rgba(255, 255, 255, 0.84);
      backdrop-filter: blur(18px);
      box-shadow: 0 18px 44px rgba(12, 47, 56, 0.22);
    }

    .visual-card {
      position: absolute;
      z-index: 1;
      left: 38px;
      right: 38px;
      bottom: 42px;
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 12px;
    }

    .visual-card span {
      display: block;
      color: var(--muted);
      font-size: 0.75rem;
      font-weight: 800;
      text-transform: uppercase;
    }

    .visual-card strong {
      display: block;
      margin-top: 4px;
      font-size: 1.3rem;
    }

    .workspace {
      padding: 24px 0 56px;
    }

    .command {
      display: grid;
      grid-template-columns: minmax(0, 0.95fr) minmax(420px, 1.05fr);
      gap: 22px;
      align-items: stretch;
      margin-bottom: 22px;
    }

    .panel {
      background: rgba(255, 255, 255, 0.94);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 24px;
      box-shadow: 0 18px 44px rgba(12, 47, 56, 0.08);
    }

    .panel h2, .panel h3 {
      margin: 0 0 10px;
      letter-spacing: 0;
    }

    .panel p {
      margin: 0;
      color: var(--muted);
      line-height: 1.55;
    }

    .controls {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
      margin-top: 16px;
    }

    .field {
      display: grid;
      gap: 7px;
    }

    label {
      color: var(--muted);
      font-size: 0.82rem;
      font-weight: 850;
      text-transform: uppercase;
    }

    input[type="file"], select, input[type="range"] {
      width: 100%;
    }

    select, .file-input {
      min-height: 44px;
      border: 1px solid var(--border);
      border-radius: 10px;
      background: #ffffff;
      color: var(--ink);
      padding: 0 12px;
      font-weight: 750;
    }

    .action-row {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
      margin-top: 18px;
    }

    .tool-action {
      min-height: 92px;
      display: grid;
      align-content: center;
      gap: 3px;
      text-align: left;
      white-space: normal;
    }

    .tool-action span {
      display: block;
      color: inherit;
      font-size: 0.96rem;
      line-height: 1.18;
    }

    .tool-action small {
      display: block;
      color: rgba(255, 255, 255, 0.82);
      font-size: 0.76rem;
      font-weight: 750;
      line-height: 1.25;
    }

    .tool-action.secondary small {
      color: #5c777f;
    }

    .workflow-guide {
      display: grid;
      grid-template-columns: 1fr;
      gap: 10px;
      margin-top: 16px;
    }

    .guide-step {
      border: 1px solid var(--border);
      border-radius: 10px;
      background: #f8fcfc;
      padding: 12px;
    }

    .guide-step strong {
      display: block;
      margin-bottom: 4px;
      font-size: 0.9rem;
    }

    .guide-step span {
      display: block;
      color: var(--muted);
      font-size: 0.82rem;
      line-height: 1.4;
    }

    .service-panel {
      display: grid;
      gap: 18px;
      align-content: start;
      background:
        linear-gradient(135deg, rgba(0, 125, 131, 0.09), rgba(185, 132, 33, 0.08)),
        rgba(255, 255, 255, 0.96);
    }

    .service-panel h3 {
      font-size: 1.55rem;
      line-height: 1.15;
    }

    .service-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
    }

    .service-item {
      min-height: 132px;
      border: 1px solid #cfe1e3;
      border-radius: 10px;
      background: #ffffff;
      padding: 16px;
      box-shadow: 0 14px 30px rgba(12, 47, 56, 0.06);
    }

    .service-item span {
      display: inline-grid;
      place-items: center;
      width: 34px;
      height: 34px;
      margin-bottom: 12px;
      border-radius: 9px;
      color: #ffffff;
      background: linear-gradient(135deg, var(--teal), var(--blue));
      font-weight: 950;
    }

    .service-item strong {
      display: block;
      margin-bottom: 6px;
      font-size: 1rem;
    }

    .service-item p {
      font-size: 0.88rem;
      line-height: 1.45;
    }

    .service-note {
      border-left: 4px solid var(--gold);
      padding: 12px 14px;
      border-radius: 8px;
      background: #fffaf0;
      color: var(--ink);
      font-weight: 800;
      line-height: 1.45;
    }

    .status {
      margin-top: 12px;
      color: var(--muted);
      font-weight: 750;
      min-height: 24px;
    }

    .status.error { color: var(--danger); }

    .metrics {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 12px;
      margin: 16px 0;
    }

    .metric {
      background: #ffffff;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px;
      box-shadow: 0 14px 34px rgba(12, 47, 56, 0.07);
    }

    .metric span {
      display: block;
      color: var(--muted);
      font-size: 0.76rem;
      font-weight: 850;
      text-transform: uppercase;
    }

    .metric strong {
      display: block;
      margin-top: 7px;
      font-size: 1.55rem;
    }

    .grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
      margin-top: 16px;
    }

    .list {
      display: grid;
      gap: 10px;
      padding: 0;
      margin: 0;
      list-style: none;
    }

    .list li {
      border-left: 4px solid var(--cyan);
      padding: 10px 12px;
      background: var(--soft);
      border-radius: 8px;
      color: var(--ink);
      line-height: 1.45;
    }

    .chart {
      display: grid;
      gap: 10px;
    }

    .bar-row {
      display: grid;
      grid-template-columns: minmax(90px, 160px) 1fr 58px;
      gap: 10px;
      align-items: center;
      color: var(--muted);
      font-size: 0.88rem;
      font-weight: 760;
    }

    .bar-track {
      height: 10px;
      overflow: hidden;
      border-radius: 999px;
      background: #e6f0f1;
    }

    .bar-fill {
      height: 100%;
      border-radius: inherit;
      background: linear-gradient(90deg, var(--teal), var(--gold));
    }

    .table-wrap {
      width: 100%;
      overflow: auto;
      border: 1px solid var(--border);
      border-radius: 10px;
      background: #ffffff;
    }

    table {
      width: 100%;
      border-collapse: collapse;
      min-width: 620px;
    }

    th, td {
      padding: 10px 12px;
      border-bottom: 1px solid #edf3f3;
      text-align: left;
      white-space: nowrap;
      font-size: 0.88rem;
    }

    th {
      background: #f3fafa;
      color: var(--muted);
      font-size: 0.75rem;
      text-transform: uppercase;
    }

    .hidden { display: none; }

    @media (max-width: 920px) {
      .hero, .command, .grid { grid-template-columns: 1fr; }
      .hero { min-height: auto; }
      .hero-visual { min-height: 360px; }
      .metrics { grid-template-columns: repeat(2, 1fr); }
      .action-row, .service-grid { grid-template-columns: 1fr 1fr; }
      .controls { grid-template-columns: 1fr; }
      .nav-links { display: none; }
    }

    @media (max-width: 560px) {
      .metrics, .visual-card, .action-row, .service-grid { grid-template-columns: 1fr; }
      .hero-visual::after { height: 210px; }
      .bar-row { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <header class="topbar">
    <nav class="nav">
      <div class="brand"><span class="brand-mark"></span> AI Decision Intelligence</div>
      <div class="nav-links">
        <span>Analyze</span>
        <span>Clean</span>
        <span>Predict</span>
      </div>
    </nav>
  </header>

  <main class="shell">
    <section class="hero">
      <div>
        <div class="eyebrow">AI-powered decision workspace</div>
        <h1>Turn business data into decisions, forecasts, and next actions.</h1>
        <p class="hero-copy">
          Upload a spreadsheet or launch the sample dataset. The platform profiles quality,
          cleans records, explains patterns, recommends action, and trains a baseline model.
        </p>
        <div class="hero-actions">
          <button class="btn" id="heroAnalyze">Analyze sample data</button>
          <button class="btn secondary" id="heroUpload">Upload dataset</button>
        </div>
      </div>
      <div class="hero-visual" aria-label="Decision intelligence product preview">
        <div class="visual-card">
          <div><span>Data quality</span><strong id="heroQuality">Ready</strong></div>
          <div><span>Model mode</span><strong>Auto</strong></div>
          <div><span>Decision flow</span><strong>Live</strong></div>
        </div>
      </div>
    </section>

    <section class="workspace" id="workspace">
      <div class="command">
        <div class="panel">
          <h2>Decision Workspace</h2>
          <p>Select a dataset and run the full decision intelligence workflow.</p>
          <div class="controls">
            <div class="field">
              <label for="datasetFile">Dataset</label>
              <input class="file-input" id="datasetFile" type="file" accept=".csv,.xlsx,.xls,.json">
            </div>
            <div class="field">
              <label for="cleaningLevel">Cleaning level</label>
              <select id="cleaningLevel">
                <option selected>Advanced</option>
                <option>Standard</option>
              </select>
            </div>
            <div class="field">
              <label for="missingThreshold">Missing threshold <span id="thresholdLabel">50%</span></label>
              <input id="missingThreshold" type="range" min="5" max="95" value="50">
            </div>
            <div class="field">
              <label for="targetSelect">Prediction target</label>
              <select id="targetSelect">
                <option value="">Analyze data first</option>
              </select>
            </div>
          </div>
          <div class="action-row">
            <button class="btn tool-action" id="analyzeBtn" title="Profile the selected dataset and show insights">
              <span>Analyze uploaded file</span>
              <small>Clean, profile, and explain it</small>
            </button>
            <button class="btn secondary tool-action" id="sampleBtn" title="Start with the built-in sales data">
              <span>Try sample data</span>
              <small>No file needed</small>
            </button>
            <button class="btn secondary tool-action" id="trainBtn" title="Build a baseline prediction model after analysis">
              <span>Train prediction model</span>
              <small>Pick a target column first</small>
            </button>
            <button class="btn secondary tool-action" id="downloadBtn" title="Save the cleaned dataset after analysis">
              <span>Export cleaned CSV</span>
              <small>Available after analysis</small>
            </button>
          </div>
          <div class="workflow-guide" aria-label="Workflow guide">
            <div class="guide-step"><strong>1. Start</strong><span>Upload your file or try the sample dataset.</span></div>
            <div class="guide-step"><strong>2. Understand</strong><span>Run analysis to clean data and reveal patterns.</span></div>
            <div class="guide-step"><strong>3. Predict</strong><span>Choose the outcome column, then train a model.</span></div>
          </div>
          <div class="status" id="status">Ready for a CSV, Excel, or JSON dataset.</div>
        </div>

        <div class="panel service-panel">
          <h3>Commercial AI Services</h3>
          <p>Use this area as a guided business workflow: start with data, understand quality, find decisions, then build a prediction model when the target is clear.</p>
          <div class="service-grid">
            <div class="service-item">
              <span>1</span>
              <strong>Data profiling</strong>
              <p>Checks rows, columns, missing values, duplicates, and usable field types.</p>
            </div>
            <div class="service-item">
              <span>2</span>
              <strong>Smart cleaning</strong>
              <p>Prepares a cleaner dataset before insights or model training begin.</p>
            </div>
            <div class="service-item">
              <span>3</span>
              <strong>Decision insights</strong>
              <p>Summarizes patterns and turns them into recommended next actions.</p>
            </div>
            <div class="service-item">
              <span>4</span>
              <strong>Prediction model</strong>
              <p>Trains a baseline model after you select the outcome column.</p>
            </div>
          </div>
          <div class="service-note">New users can click Try sample data first to see the full workflow without uploading a file.</div>
        </div>
      </div>

      <div class="metrics hidden" id="metrics"></div>

      <div class="grid hidden" id="insightGrid">
        <div class="panel">
          <h3>Executive Insights</h3>
          <ul class="list" id="insights"></ul>
        </div>
        <div class="panel">
          <h3>Decision Recommendations</h3>
          <ul class="list" id="recommendations"></ul>
        </div>
      </div>

      <div class="grid hidden" id="chartGrid">
        <div class="panel">
          <h3>Missing Values by Column</h3>
          <div class="chart" id="missingChart"></div>
        </div>
        <div class="panel">
          <h3>Model Results</h3>
          <div id="modelResults"><p>Choose a prediction target and train a model.</p></div>
        </div>
      </div>

      <div class="grid hidden" id="tableGrid">
        <div class="panel">
          <h3>Column Health</h3>
          <div class="table-wrap" id="qualityTable"></div>
        </div>
        <div class="panel">
          <h3>Data Preview</h3>
          <div class="table-wrap" id="previewTable"></div>
        </div>
      </div>
    </section>
  </main>

  <script>
    const state = {
      source: "sample",
      fileName: "",
      fileBase64: "",
      csvBase64: "",
      lastAnalysis: null
    };

    const $ = (id) => document.getElementById(id);
    const status = $("status");

    function setBusy(isBusy, message) {
      ["analyzeBtn", "sampleBtn", "trainBtn", "downloadBtn", "heroAnalyze", "heroUpload"].forEach((id) => {
        $(id).disabled = isBusy;
      });
      status.textContent = message;
      status.classList.remove("error");
    }

    function setError(message) {
      status.textContent = message;
      status.classList.add("error");
    }

    function payloadBase() {
      return {
        source: state.source,
        fileName: state.fileName,
        fileBase64: state.fileBase64,
        cleaningLevel: $("cleaningLevel").value,
        missingThreshold: Number($("missingThreshold").value) / 100,
        columnsToDrop: []
      };
    }

    async function api(path, payload) {
      const response = await fetch(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      const data = await response.json();
      if (!response.ok || data.error) {
        throw new Error(data.error || "Request failed.");
      }
      return data;
    }

    function formatNumber(value) {
      return new Intl.NumberFormat().format(value ?? 0);
    }

    function metric(label, value, delta) {
      const signed = delta === undefined ? "" : `<small>${delta > 0 ? "+" : ""}${formatNumber(delta)}</small>`;
      return `<div class="metric"><span>${label}</span><strong>${formatNumber(value)}</strong>${signed}</div>`;
    }

    function renderMetrics(data) {
      $("metrics").classList.remove("hidden");
      $("metrics").innerHTML = [
        metric("Rows", data.summary.rows, data.cleaningImpact.rows),
        metric("Columns", data.summary.columns, data.cleaningImpact.columns),
        metric("Missing cells", data.summary.missing_cells, data.cleaningImpact.missingCells),
        metric("Duplicate rows", data.summary.duplicate_rows, data.cleaningImpact.duplicateRows)
      ].join("");
      $("heroQuality").textContent = `${formatNumber(data.summary.rows)} rows`;
    }

    function renderList(id, items) {
      $(id).innerHTML = (items || []).map((item) => `<li>${escapeHtml(item)}</li>`).join("");
    }

    function escapeHtml(value) {
      return String(value ?? "").replace(/[&<>"']/g, (char) => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#039;"
      }[char]));
    }

    function renderBars(items) {
      if (!items || items.length === 0) {
        $("missingChart").innerHTML = "<p>No missing values found in this dataset.</p>";
        return;
      }
      const max = Math.max(...items.map((item) => item.value), 1);
      $("missingChart").innerHTML = items.map((item) => `
        <div class="bar-row">
          <span>${escapeHtml(item.label)}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${Math.max(2, item.value / max * 100)}%"></div></div>
          <strong>${item.value.toFixed(1)}%</strong>
        </div>
      `).join("");
    }

    function renderTable(targetId, payload) {
      if (!payload || !payload.records || payload.records.length === 0) {
        $(targetId).innerHTML = "<p>No records to display.</p>";
        return;
      }
      const columns = payload.columns || Object.keys(payload.records[0]);
      const thead = columns.map((column) => `<th>${escapeHtml(column)}</th>`).join("");
      const rows = payload.records.map((record) => `
        <tr>${columns.map((column) => `<td>${escapeHtml(record[column])}</td>`).join("")}</tr>
      `).join("");
      $(targetId).innerHTML = `<table><thead><tr>${thead}</tr></thead><tbody>${rows}</tbody></table>`;
    }

    function renderRecordTable(targetId, records) {
      if (!records || records.length === 0) {
        $(targetId).innerHTML = "<p>No records to display.</p>";
        return;
      }
      renderTable(targetId, { columns: Object.keys(records[0]), records });
    }

    function populateTargets(columns) {
      const options = [`<option value="">Choose target</option>`].concat(
        columns.map((column) => `<option value="${escapeHtml(column)}">${escapeHtml(column)}</option>`)
      );
      $("targetSelect").innerHTML = options.join("");
    }

    async function runAnalysis(useSample = false) {
      if (useSample) {
        state.source = "sample";
      } else if (state.fileBase64) {
        state.source = "upload";
      }

      setBusy(true, "Analyzing dataset...");
      try {
        const data = await api("/api/analyze", payloadBase());
        state.lastAnalysis = data;
        state.csvBase64 = data.csvBase64;
        renderMetrics(data);
        $("insightGrid").classList.remove("hidden");
        $("chartGrid").classList.remove("hidden");
        $("tableGrid").classList.remove("hidden");
        renderList("insights", data.insights);
        renderList("recommendations", data.recommendations);
        renderBars(data.missingChart);
        renderRecordTable("qualityTable", data.quality);
        renderTable("previewTable", data.preview);
        populateTargets(data.columns.all);
        status.textContent = `Analysis complete for ${data.sourceName}. Choose a prediction target when you are ready to train a model.`;
      } catch (error) {
        setError(error.message);
      } finally {
        setBusy(false, status.textContent);
      }
    }

    async function trainModel() {
      const target = $("targetSelect").value;
      if (!state.lastAnalysis) {
        setError("Run analysis first so the app can find columns for prediction.");
        return;
      }
      if (!target) {
        setError("Choose the outcome column you want to predict, then train the model.");
        return;
      }
      setBusy(true, "Training and selecting the best model...");
      try {
        const data = await api("/api/predict", { ...payloadBase(), target });
        const metrics = Object.entries(data.metrics).map(([name, value]) =>
          `<div class="metric"><span>${escapeHtml(name.replaceAll("_", " "))}</span><strong>${Number(value).toFixed(3)}</strong></div>`
        ).join("");
        $("modelResults").innerHTML = `
          <p>Selected ${escapeHtml(data.modelName || "a prediction model")} for ${escapeHtml(data.targetColumn)} (${escapeHtml(data.taskType)}).</p>
          <div class="metrics">${metrics}</div>
          <h3>Feature Importance</h3>
          <div class="table-wrap" id="featureTable"></div>
          <h3>Actual vs Predicted</h3>
          <div class="table-wrap" id="predictionTable"></div>
        `;
        renderRecordTable("featureTable", data.featureImportance);
        renderRecordTable("predictionTable", data.predictions);
        status.textContent = "Model training complete.";
      } catch (error) {
        setError(error.message);
      } finally {
        setBusy(false, status.textContent);
      }
    }

    function downloadCsv() {
      if (!state.csvBase64) {
        setError("Run analysis before downloading the cleaned CSV.");
        return;
      }
      const link = document.createElement("a");
      link.href = `data:text/csv;base64,${state.csvBase64}`;
      link.download = "cleaned_dataset.csv";
      link.click();
    }

    $("datasetFile").addEventListener("change", async (event) => {
      const file = event.target.files[0];
      if (!file) return;
      const buffer = await file.arrayBuffer();
      const bytes = new Uint8Array(buffer);
      let binary = "";
      bytes.forEach((byte) => binary += String.fromCharCode(byte));
      state.fileBase64 = btoa(binary);
      state.fileName = file.name;
      state.source = "upload";
      status.textContent = `${file.name} selected. Run analysis when ready.`;
    });

    $("thresholdLabel").textContent = `${$("missingThreshold").value}%`;
    $("missingThreshold").addEventListener("input", () => {
      $("thresholdLabel").textContent = `${$("missingThreshold").value}%`;
    });

    $("analyzeBtn").addEventListener("click", () => runAnalysis(false));
    $("sampleBtn").addEventListener("click", () => runAnalysis(true));
    $("trainBtn").addEventListener("click", trainModel);
    $("downloadBtn").addEventListener("click", downloadCsv);
    $("heroAnalyze").addEventListener("click", () => {
      $("workspace").scrollIntoView({ behavior: "smooth" });
      runAnalysis(true);
    });
    $("heroUpload").addEventListener("click", () => {
      $("workspace").scrollIntoView({ behavior: "smooth" });
      $("datasetFile").click();
    });
  </script>
</body>
</html>
"""


class DecisionIntelligenceHandler(BaseHTTPRequestHandler):
    server_version = "DecisionIntelligenceHTTP/1.0"
    client_disconnect_errors = (BrokenPipeError, ConnectionAbortedError, ConnectionResetError)

    def log_message(self, format: str, *args: Any) -> None:
        return

    def handle_one_request(self) -> None:
        try:
            super().handle_one_request()
        except self.client_disconnect_errors:
            return

    def do_GET(self) -> None:
        parsed_path = urllib.parse.urlparse(self.path)
        if parsed_path.path == "/":
            self.send_text(INDEX_HTML, "text/html; charset=utf-8")
            return
        if parsed_path.path == "/api/health":
            self.send_json({"status": "ok"})
            return
        if parsed_path.path == "/assets/decision-hero.png":
            self.send_file(HERO_IMAGE_PATH, "image/png")
            return
        self.send_error(404, "Not found")

    def do_POST(self) -> None:
        try:
            payload = self.read_json_body()
            if self.path == "/api/analyze":
                self.send_json(analyze_dataset(payload))
                return
            if self.path == "/api/predict":
                self.send_json(train_prediction(payload))
                return
            self.send_error(404, "Not found")
        except self.client_disconnect_errors:
            return
        except Exception as exc:
            self.send_json({"error": str(exc)}, status=400)

    def read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        if not body:
            return {}
        return json.loads(body.decode("utf-8"))

    def send_text(self, content: str, content_type: str, status: int = 200) -> None:
        encoded = content.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        encoded = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def send_file(self, path: Path, content_type: str) -> None:
        if not path.exists():
            self.send_error(404, "Asset not found")
            return
        content = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)


def run_server(open_browser: bool = True) -> None:
    if web_server_is_running():
        if open_browser:
            webbrowser.open(APP_URL)
        print(f"Website is already running: {APP_URL}")
        return

    server = ThreadingHTTPServer((APP_HOST, APP_PORT), DecisionIntelligenceHandler)
    print(f"Serving {APP_TITLE} at {APP_URL}")
    if open_browser:
        webbrowser.open(APP_URL)
    server.serve_forever()


def launch_detached() -> None:
    if web_server_is_running():
        webbrowser.open(APP_URL)
        print(f"Website is already running: {APP_URL}")
        return

    subprocess.Popen([sys.executable, __file__, "--no-browser"])
    time.sleep(1)
    webbrowser.open(APP_URL)


if __name__ == "__main__":
    run_server(open_browser="--no-browser" not in sys.argv)
