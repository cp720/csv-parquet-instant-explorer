"""Automated dataset profiling, schema inspection, and data-quality metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class OverviewStats:
    """Top-level dataset health metrics."""

    rows: int
    columns: int
    missing_cells: int
    missing_pct: float
    duplicate_rows: int
    memory_mb: float
    numeric_cols: int
    categorical_cols: int
    datetime_cols: int
    boolean_cols: int


def format_bytes(num_bytes: int) -> str:
    """Format byte counts into a human-readable string."""
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0 or unit == "GB":
            return f"{value:.2f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{num_bytes} B"


def classify_columns(df: pd.DataFrame) -> dict[str, list[str]]:
    """Group DataFrame columns into numeric, datetime, boolean, and categorical lists."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    boolean_cols = df.select_dtypes(include=["bool", "boolean"]).columns.tolist()
    # Exclude booleans/datetimes/numerics from categorical
    used = set(numeric_cols) | set(datetime_cols) | set(boolean_cols)
    categorical_cols = [c for c in df.columns if c not in used]
    return {
        "numeric": numeric_cols,
        "datetime": datetime_cols,
        "boolean": boolean_cols,
        "categorical": categorical_cols,
    }


def compute_overview_stats(df: pd.DataFrame) -> OverviewStats:
    """Compute summary metrics for the dataset KPI row."""
    rows, cols = df.shape
    total_cells = rows * cols
    missing_cells = int(df.isna().sum().sum()) if total_cells else 0
    missing_pct = (missing_cells / total_cells * 100.0) if total_cells else 0.0
    try:
        duplicate_rows = int(df.duplicated().sum())
    except TypeError:
        # Handle unhashable nested types (e.g. list/dict columns in Parquet)
        duplicate_rows = int(df.astype(str).duplicated().sum())
    memory_mb = float(df.memory_usage(deep=True).sum() / (1024 * 1024))
    col_groups = classify_columns(df)
    return OverviewStats(
        rows=rows,
        columns=cols,
        missing_cells=missing_cells,
        missing_pct=missing_pct,
        duplicate_rows=duplicate_rows,
        memory_mb=memory_mb,
        numeric_cols=len(col_groups["numeric"]),
        categorical_cols=len(col_groups["categorical"]),
        datetime_cols=len(col_groups["datetime"]),
        boolean_cols=len(col_groups["boolean"]),
    )


def build_column_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Build a detailed per-column schema and data-quality DataFrame."""
    records = []
    n_rows = len(df)
    for col in df.columns:
        series = df[col]
        null_count = int(series.isna().sum())
        null_pct = round((null_count / n_rows * 100.0) if n_rows else 0.0, 2)
        non_null = series.dropna()

        try:
            unique_count = int(non_null.nunique())
        except TypeError:
            unique_count = int(non_null.astype(str).nunique())

        unique_pct = round((unique_count / len(non_null) * 100.0) if len(non_null) else 0.0, 2)

        sample_val = ""
        if not non_null.empty:
            sample_str = str(non_null.iloc[0])
            sample_val = sample_str if len(sample_str) <= 45 else sample_str[:42] + "..."

        records.append(
            {
                "Column": col,
                "Dtype": str(series.dtype),
                "Non-Null": int(len(non_null)),
                "Missing": null_count,
                "Missing (%)": null_pct,
                "Unique": unique_count,
                "Cardinality (%)": unique_pct,
                "Sample Value": sample_val,
            }
        )
    return pd.DataFrame(records)


def build_numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics + IQR outliers for numeric columns."""
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.empty:
        return pd.DataFrame()

    rows = []
    for col in numeric_df.columns:
        s = numeric_df[col].dropna()
        if s.empty:
            rows.append({"Column": col, "Count": 0})
            continue
        q25 = float(s.quantile(0.25))
        q50 = float(s.quantile(0.50))
        q75 = float(s.quantile(0.75))
        iqr = q75 - q25
        outliers = int(((s < q25 - 1.5 * iqr) | (s > q75 + 1.5 * iqr)).sum())
        rows.append(
            {
                "Column": col,
                "Count": int(s.count()),
                "Mean": round(float(s.mean()), 4),
                "Std": round(float(s.std(ddof=1)) if len(s) > 1 else 0.0, 4),
                "Min": round(float(s.min()), 4),
                "25%": round(q25, 4),
                "Median": round(q50, 4),
                "75%": round(q75, 4),
                "Max": round(float(s.max()), 4),
                "Skew": round(float(s.skew()) if len(s) > 2 else 0.0, 3),
                "IQR Outliers": outliers,
            }
        )
    return pd.DataFrame(rows)


def build_categorical_summary(df: pd.DataFrame, top_n: int = 10) -> dict[str, pd.DataFrame]:
    """Return top-N value frequencies for each categorical/boolean column."""
    col_groups = classify_columns(df)
    target_cols = col_groups["categorical"] + col_groups["boolean"]
    result: dict[str, pd.DataFrame] = {}
    total_rows = len(df)
    for col in target_cols:
        vc = df[col].fillna("<MISSING>").astype(str).value_counts().head(top_n)
        summary_df = pd.DataFrame(
            {
                "Value": vc.index,
                "Count": vc.values,
                "Share (%)": np.round(vc.values / total_rows * 100.0, 2) if total_rows else 0.0,
            }
        )
        result[col] = summary_df
    return result


def build_missing_sample_matrix(df: pd.DataFrame, max_rows: int = 250) -> pd.DataFrame:
    """Create a downsampled 0/1 missingness matrix for fast heatmap rendering."""
    if df.empty:
        return pd.DataFrame()
    if len(df) > max_rows:
        indices = np.linspace(0, len(df) - 1, num=max_rows, dtype=int)
        sampled = df.iloc[indices]
    else:
        sampled = df
    return sampled.isna().astype(int)
