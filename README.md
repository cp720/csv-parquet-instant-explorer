# CSV / Parquet Instant Explorer

An interactive data profiling, visualization, and in-memory SQL analytics workbench built with **Streamlit**, **Plotly**, **DuckDB**, and **PyArrow**.

## Key Features

- **Zero-Friction File Loading:** Drag & drop `.csv`, `.tsv`, or `.parquet` files (with automatic delimiter sniffing, encoding fallback, and datetime inference) or launch immediately with built-in sample datasets.
- **Global Interactive Filtering:** Slice by categorical dimensions, numeric ranges, and exact-row deduplication across every tab simultaneously, then export the filtered subset to CSV or Parquet.
- **Automated Data Quality & Profiling:** Instant KPI cards, column schema & cardinality profiling, missing-value pattern matrix heatmap, IQR outlier detection, skewness, and top-N categorical breakdowns.
- **Interactive Plotly Chart Studio:** Build Histograms, Box Plots, Violin Plots, Scatter Plots (with optional OLS trendlines), Aggregated Bar Charts, and Resampled Time Series charts.
- **Correlation Explorer:** Annotated Pearson, Spearman, and Kendall correlation matrices with ranked pairwise relationships.
- **DuckDB SQL Workbench:** Run fast analytical SQL directly against the active dataset (`SELECT * FROM data`) with schema-aware starter queries, execution timing, and CSV/Parquet export.

## Project Structure

```text
csv_parquet_explorer/
├── .streamlit/
│   └── config.toml
├── src/
│   ├── __init__.py
│   ├── loader.py        # CSV/TSV/Parquet ingestion + deterministic sample datasets
│   ├── profiler.py      # Column schema, summary stats, outlier & missingness engine
│   ├── charts.py        # Plotly Express & Graph Objects figure builders
│   └── sql_engine.py    # DuckDB in-memory SQL runner & CSV/Parquet serializers
├── tests/
│   └── test_explorer.py # Unit tests for ingestion, profiling, charts, and SQL
├── app.py               # Streamlit application entrypoint
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Running Tests

```bash
pytest
```
