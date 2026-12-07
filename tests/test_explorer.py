"""Unit and smoke tests for CSV / Parquet Instant Explorer."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest

from src.charts import (
    make_correlation_heatmap,
    make_custom_chart,
    make_missing_bar_chart,
    make_missing_heatmap,
)
from src.loader import generate_sample_dataset, load_uploaded_bytes
from src.profiler import (
    build_categorical_summary,
    build_column_profile,
    build_missing_sample_matrix,
    build_numeric_summary,
    classify_columns,
    compute_overview_stats,
    format_bytes,
)
from src.sql_engine import build_sql_presets, run_duckdb_query, to_csv_bytes, to_parquet_bytes


def test_csv_ingestion_delimiter_encoding_and_dates() -> None:
    csv_text = "id;order_date;region;amount\n1;2025-01-15;São Paulo;120.5\n2;2025-01-16;Munich;85.0\n"
    raw = csv_text.encode("latin-1")

    df, info = load_uploaded_bytes(raw, "sales_export.csv")
    assert info.source_type == "CSV"
    assert info.delimiter == ";"
    assert info.encoding == "cp1252" or info.encoding == "latin-1"
    assert list(df.columns) == ["id", "order_date", "region", "amount"]
    assert pd.api.types.is_datetime64_any_dtype(df["order_date"])
    assert len(df) == 2


def test_parquet_roundtrip_ingestion() -> None:
    src_df = pd.DataFrame({"k": ["a", "b"], "val": [10.5, 20.25]})
    pq_bytes = to_parquet_bytes(src_df)

    loaded_df, info = load_uploaded_bytes(pq_bytes, "metrics.parquet")
    assert info.source_type == "Parquet"
    assert loaded_df.equals(src_df)


def test_unsupported_extension_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported file format"):
        load_uploaded_bytes(b"hello", "data.xlsx")


@pytest.mark.parametrize(
    "sample_name,expected_min_rows",
    [
        ("E-Commerce Orders (1,500 rows)", 1500),
        ("Tech Compensation Survey (1,000 rows)", 1000),
    ],
)
def test_sample_datasets_and_profiler(sample_name: str, expected_min_rows: int) -> None:
    df, info = generate_sample_dataset(sample_name)
    assert len(df) >= expected_min_rows
    assert info.file_size_bytes > 0

    overview = compute_overview_stats(df)
    assert overview.rows == len(df)
    assert overview.columns == df.shape[1]
    assert overview.missing_cells > 0

    profile_df = build_column_profile(df)
    assert len(profile_df) == df.shape[1]
    assert "Missing (%)" in profile_df.columns

    num_summary = build_numeric_summary(df)
    assert not num_summary.empty
    assert "IQR Outliers" in num_summary.columns

    cat_summary = build_categorical_summary(df, top_n=5)
    assert len(cat_summary) >= 1

    matrix = build_missing_sample_matrix(df, max_rows=100)
    assert len(matrix) <= 100
    assert make_missing_bar_chart(profile_df) is not None
    assert make_missing_heatmap(matrix) is not None


def test_chart_builders_cover_all_modes() -> None:
    df, _ = generate_sample_dataset("E-Commerce Orders (1,500 rows)")
    cols = classify_columns(df)

    assert make_custom_chart(df, "Histogram", x_col="revenue", color_col="category") is not None
    assert make_custom_chart(df, "Box Plot", x_col="category", y_col="revenue") is not None
    assert make_custom_chart(df, "Violin Plot", x_col="region", y_col="profit") is not None
    assert make_custom_chart(
        df,
        "Scatter Plot",
        x_col="unit_price",
        y_col="revenue",
        color_col="category",
        add_trendline=True,
    ) is not None
    assert make_custom_chart(
        df,
        "Aggregated Bar",
        x_col="category",
        y_col="revenue",
        agg_func="sum",
        top_k=5,
    ) is not None
    assert make_custom_chart(
        df,
        "Time Series",
        x_col="order_date",
        y_col="revenue",
        agg_func="sum",
        time_freq="Monthly",
    ) is not None
    assert make_correlation_heatmap(df, cols["numeric"][:4], method="spearman") is not None


def test_duckdb_sql_and_exports() -> None:
    df, _ = generate_sample_dataset("E-Commerce Orders (1,500 rows)")
    cols = classify_columns(df)
    presets = build_sql_presets(df, cols["numeric"], cols["categorical"], cols["datetime"])
    assert len(presets) >= 4

    res_df, elapsed_ms = run_duckdb_query(
        df,
        "SELECT category, COUNT(*) AS cnt, ROUND(SUM(revenue), 2) AS total_rev FROM data GROUP BY 1 ORDER BY cnt DESC",
    )
    assert elapsed_ms >= 0.0
    assert len(res_df) == 5
    assert list(res_df.columns) == ["category", "cnt", "total_rev"]

    csv_out = to_csv_bytes(res_df)
    reloaded = pd.read_csv(io.BytesIO(csv_out))
    assert len(reloaded) == 5
    assert format_bytes(2048) == "2.00 KB"


def test_streamlit_app_renders_cleanly() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception
    assert "CSV / Parquet Instant Explorer" in [t.value for t in at.title]

    # Switch sample dataset via sidebar selectbox and verify clean rerun
    at.sidebar.selectbox[0].select("Tech Compensation Survey (1,000 rows)").run()
    assert not at.exception
