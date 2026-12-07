"""DuckDB in-memory SQL execution and export helpers."""

from __future__ import annotations

import io
import time

import duckdb
import pandas as pd


def _quote_ident(name: str) -> str:
    """Safely double-quote a SQL identifier for DuckDB."""
    return '"' + name.replace('"', '""') + '"'


def build_sql_presets(
    df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    datetime_cols: list[str],
) -> dict[str, str]:
    """Generate schema-aware starter SQL queries for the active dataset."""
    presets: dict[str, str] = {
        "Preview First 100 Rows": "SELECT *\nFROM data\nLIMIT 100;",
        "Row Count & Memory Check": "SELECT COUNT(*) AS total_rows\nFROM data;",
    }

    if categorical_cols and numeric_cols:
        cat = _quote_ident(categorical_cols[0])
        num = _quote_ident(numeric_cols[0])
        presets[f"Group By {categorical_cols[0]}"] = (
            f"SELECT\n"
            f"    {cat},\n"
            f"    COUNT(*) AS row_count,\n"
            f"    ROUND(AVG({num}), 2) AS avg_{numeric_cols[0].replace(' ', '_')},\n"
            f"    ROUND(SUM({num}), 2) AS total_{numeric_cols[0].replace(' ', '_')}\n"
            f"FROM data\n"
            f"GROUP BY 1\n"
            f"ORDER BY row_count DESC\n"
            f"LIMIT 25;"
        )

    if datetime_cols and numeric_cols:
        dt = _quote_ident(datetime_cols[0])
        num = _quote_ident(numeric_cols[0])
        presets[f"Monthly Trend ({datetime_cols[0]})"] = (
            f"SELECT\n"
            f"    DATE_TRUNC('month', {dt}) AS month,\n"
            f"    COUNT(*) AS records,\n"
            f"    ROUND(SUM({num}), 2) AS sum_val,\n"
            f"    ROUND(AVG({num}), 2) AS avg_val\n"
            f"FROM data\n"
            f"WHERE {dt} IS NOT NULL\n"
            f"GROUP BY 1\n"
            f"ORDER BY 1;"
        )

    if numeric_cols:
        num = _quote_ident(numeric_cols[0])
        presets[f"Top 20 by {numeric_cols[0]}"] = (
            f"SELECT *\n"
            f"FROM data\n"
            f"WHERE {num} IS NOT NULL\n"
            f"ORDER BY {num} DESC\n"
            f"LIMIT 20;"
        )

    # Null audit on up to first 8 columns
    null_checks = ",\n    ".join(
        f"SUM(CASE WHEN {_quote_ident(c)} IS NULL THEN 1 ELSE 0 END) AS {_quote_ident(c + '_nulls')}"
        for c in df.columns[:8]
    )
    if null_checks:
        presets["Null Count Audit"] = f"SELECT\n    {null_checks}\nFROM data;"

    return presets


def run_duckdb_query(df: pd.DataFrame, query: str) -> tuple[pd.DataFrame, float]:
    """Execute a DuckDB SQL query against the DataFrame registered as table `data`."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Please enter a SQL query to run.")

    conn = duckdb.connect(database=":memory:")
    try:
        conn.register("data", df)
        start = time.perf_counter()
        result_df = conn.execute(cleaned).df()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return result_df, elapsed_ms
    finally:
        conn.close()


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to UTF-8 CSV bytes."""
    return df.to_csv(index=False).encode("utf-8")


def to_parquet_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to Parquet bytes."""
    buffer = io.BytesIO()
    df.to_parquet(buffer, index=False)
    return buffer.getvalue()
