"""CSV / Parquet Instant Explorer — interactive profiling, charting, and DuckDB SQL workbench."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.charts import (
    make_correlation_heatmap,
    make_custom_chart,
    make_missing_bar_chart,
    make_missing_heatmap,
)
from src.loader import DatasetInfo, generate_sample_dataset, load_uploaded_bytes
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

st.set_page_config(
    page_title="CSV / Parquet Instant Explorer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner="Loading uploaded file...")
def cached_load_upload(
    raw_bytes: bytes,
    filename: str,
    delimiter_override: str,
    parse_dates: bool,
) -> tuple[pd.DataFrame, DatasetInfo]:
    """Cached wrapper around uploaded file parsing."""
    return load_uploaded_bytes(
        raw_bytes=raw_bytes,
        filename=filename,
        delimiter_override=delimiter_override,
        parse_dates=parse_dates,
    )


@st.cache_data(show_spinner="Loading sample dataset...")
def cached_load_sample(sample_name: str) -> tuple[pd.DataFrame, DatasetInfo]:
    """Cached wrapper around built-in sample dataset generation."""
    return generate_sample_dataset(sample_name)


def render_sidebar() -> tuple[pd.DataFrame, DatasetInfo, pd.DataFrame]:
    """Render sidebar controls for data loading and interactive filtering."""
    st.sidebar.title("📊 Instant Explorer")
    st.sidebar.caption("Profile, visualize, and query CSV & Parquet files locally with DuckDB.")

    source_mode = st.sidebar.radio(
        "Data Source",
        options=["Built-in Sample", "Upload File"],
        horizontal=True,
    )

    df: pd.DataFrame
    info: DatasetInfo

    if source_mode == "Upload File":
        uploaded = st.sidebar.file_uploader(
            "Choose a CSV, TSV, or Parquet file",
            type=["csv", "tsv", "txt", "parquet", "pq"],
            help="Processed locally in memory. Max upload size: 200 MB.",
        )
        with st.sidebar.expander("Parsing Options", expanded=False):
            delim_choice = st.selectbox(
                "CSV Delimiter",
                options=["Auto", ",", ";", "\\t", "|"],
                index=0,
            )
            parse_dates = st.checkbox("Auto-detect date columns", value=True)

        if uploaded is None:
            st.info("Upload a `.csv`, `.tsv`, or `.parquet` file from the sidebar, or switch to **Built-in Sample** to explore immediately.")
            st.stop()

        try:
            df, info = cached_load_upload(
                uploaded.getvalue(),
                uploaded.name,
                delim_choice,
                parse_dates,
            )
        except Exception as exc:
            st.error(f"Could not load `{uploaded.name}`: {exc}")
            st.stop()
    else:
        sample_name = st.sidebar.selectbox(
            "Sample Dataset",
            options=[
                "E-Commerce Orders (1,500 rows)",
                "Tech Compensation Survey (1,000 rows)",
            ],
        )
        df, info = cached_load_sample(sample_name)

    st.sidebar.divider()
    st.sidebar.subheader("Global Filters")
    filtered_df = df.copy()

    drop_dupes = st.sidebar.checkbox("Deduplicate exact rows", value=False)
    if drop_dupes:
        filtered_df = filtered_df.drop_duplicates()

    col_groups = classify_columns(filtered_df)

    # Categorical filter (up to 2 user-chosen columns for clean sidebar UX)
    low_card_cats = [
        c
        for c in col_groups["categorical"]
        if 1 < filtered_df[c].nunique(dropna=True) <= 40
    ]
    if low_card_cats:
        selected_cat_filters = st.sidebar.multiselect(
            "Filter by categorical columns",
            options=low_card_cats,
            max_selections=3,
        )
        for col in selected_cat_filters:
            unique_vals = sorted(filtered_df[col].dropna().astype(str).unique().tolist())
            chosen_vals = st.sidebar.multiselect(
                f"{col}",
                options=unique_vals,
                default=unique_vals,
                key=f"filter_cat_{info.name}_{col}",
            )
            if chosen_vals and len(chosen_vals) < len(unique_vals):
                filtered_df = filtered_df[filtered_df[col].astype(str).isin(chosen_vals)]

    # Numeric range filter
    if col_groups["numeric"]:
        num_filter_col = st.sidebar.selectbox(
            "Filter by numeric range",
            options=["(None)"] + col_groups["numeric"],
            key=f"filter_num_select_{info.name}",
        )
        if num_filter_col != "(None)":
            col_series = filtered_df[num_filter_col].dropna()
            if not col_series.empty:
                min_v = float(col_series.min())
                max_v = float(col_series.max())
                if min_v < max_v:
                    lo, hi = st.sidebar.slider(
                        f"{num_filter_col} range",
                        min_value=min_v,
                        max_value=max_v,
                        value=(min_v, max_v),
                        key=f"filter_num_range_{info.name}_{num_filter_col}",
                    )
                    filtered_df = filtered_df[
                        filtered_df[num_filter_col].between(lo, hi, inclusive="both")
                    ]

    st.sidebar.caption(f"Active rows: **{len(filtered_df):,}** / {len(df):,}")
    return df, info, filtered_df


def render_header_and_kpis(raw_df: pd.DataFrame, active_df: pd.DataFrame, info: DatasetInfo) -> None:
    """Display dataset metadata header and top-level KPI metrics."""
    meta_parts = [f"**{info.name}**", f"Format: `{info.source_type}`", f"Size: `{format_bytes(info.file_size_bytes)}`"]
    if info.delimiter:
        delim_label = "\\t" if info.delimiter == "\t" else info.delimiter
        meta_parts.append(f"Delimiter: `{delim_label}`")
    if info.encoding:
        meta_parts.append(f"Encoding: `{info.encoding}`")

    st.title("CSV / Parquet Instant Explorer")
    st.caption("  •  ".join(meta_parts))

    stats = compute_overview_stats(active_df)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Rows",
        f"{stats.rows:,}",
        delta=f"{stats.rows - len(raw_df):,} filtered" if len(active_df) != len(raw_df) else None,
    )
    c2.metric("Columns", f"{stats.columns:,}")
    c3.metric("Missing Cells", f"{stats.missing_cells:,}", delta=f"{stats.missing_pct:.2f}%", delta_color="off")
    c4.metric("Duplicate Rows", f"{stats.duplicate_rows:,}")
    c5.metric("Memory Footprint", f"{stats.memory_mb:.2f} MB")


def render_overview_tab(df: pd.DataFrame, info: DatasetInfo) -> None:
    """Render data preview, column schema table, and filtered export controls."""
    col_a, col_b, col_c = st.columns([2, 1, 1])
    with col_a:
        selected_cols = st.multiselect(
            "Visible columns",
            options=df.columns.tolist(),
            default=df.columns.tolist(),
        )
    with col_b:
        preview_limit = st.number_input("Preview rows", min_value=10, max_value=5000, value=200, step=50)
    with col_c:
        search_text = st.text_input("Quick row search", placeholder="Contains text...")

    display_df = df[selected_cols] if selected_cols else df
    if search_text.strip():
        mask = display_df.astype(str).apply(
            lambda col: col.str.contains(search_text.strip(), case=False, na=False)
        ).any(axis=1)
        display_df = display_df[mask]

    st.dataframe(display_df.head(int(preview_limit)), use_container_width=True, height=360)

    exp_col1, exp_col2, _ = st.columns([1, 1, 4])
    base_name = info.name.rsplit(".", 1)[0]
    with exp_col1:
        st.download_button(
            "Download Filtered CSV",
            data=to_csv_bytes(display_df),
            file_name=f"{base_name}_filtered.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with exp_col2:
        st.download_button(
            "Download Filtered Parquet",
            data=to_parquet_bytes(display_df),
            file_name=f"{base_name}_filtered.parquet",
            mime="application/octet-stream",
            use_container_width=True,
        )

    st.divider()
    st.subheader("Column Schema & Quality Profile")
    profile_df = build_column_profile(df)
    st.dataframe(profile_df, use_container_width=True, hide_index=True)


def render_quality_tab(df: pd.DataFrame) -> None:
    """Render missing-value diagnostics, numeric summary stats, and categorical breakdowns."""
    profile_df = build_column_profile(df)
    missing_bar = make_missing_bar_chart(profile_df)

    if missing_bar is None:
        st.success("Zero missing values detected in the active dataset.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(missing_bar, use_container_width=True)
        with col2:
            missing_matrix = build_missing_sample_matrix(df)
            heatmap = make_missing_heatmap(missing_matrix)
            if heatmap is not None:
                st.plotly_chart(heatmap, use_container_width=True)

    st.divider()
    st.subheader("Numeric Summary Statistics")
    num_summary = build_numeric_summary(df)
    if num_summary.empty:
        st.info("No numeric columns found in this dataset.")
    else:
        st.dataframe(num_summary, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Categorical Value Breakdown")
    cat_summaries = build_categorical_summary(df, top_n=10)
    if not cat_summaries:
        st.info("No categorical or boolean columns found in this dataset.")
    else:
        chosen_cat = st.selectbox("Inspect column frequencies", options=list(cat_summaries.keys()))
        freq_df = cat_summaries[chosen_cat]
        c_left, c_right = st.columns([1, 1.3])
        with c_left:
            st.dataframe(freq_df, use_container_width=True, hide_index=True)
        with c_right:
            fig = make_custom_chart(
                df,
                chart_type="Aggregated Bar",
                x_col=chosen_cat,
                agg_func="count",
                top_k=10,
            )
            st.plotly_chart(fig, use_container_width=True)


def render_chart_builder_tab(df: pd.DataFrame) -> None:
    """Render the interactive Plotly Express chart studio."""
    col_groups = classify_columns(df)
    all_cols = df.columns.tolist()
    numeric_cols = col_groups["numeric"]
    datetime_cols = col_groups["datetime"]

    if df.empty:
        st.warning("Active dataset has 0 rows after filtering. Adjust sidebar filters to plot charts.")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        chart_type = st.selectbox(
            "Chart Type",
            options=["Histogram", "Aggregated Bar", "Scatter Plot", "Box Plot", "Violin Plot", "Time Series"],
        )

    x_col = None
    y_col = None
    color_col = None
    size_col = None
    agg_func = "mean"
    bins = 30
    top_k = 15
    add_trendline = False
    time_freq = "Auto"

    if chart_type == "Histogram":
        with c2:
            x_col = st.selectbox("Column", options=numeric_cols or all_cols)
        with c3:
            color_col = st.selectbox("Color (optional)", options=["(None)"] + col_groups["categorical"])
        with c4:
            bins = st.slider("Bins", min_value=5, max_value=100, value=30)

    elif chart_type in ("Box Plot", "Violin Plot"):
        if not numeric_cols:
            st.info("Box and violin plots require at least one numeric column.")
            return
        with c2:
            y_col = st.selectbox("Numeric Y", options=numeric_cols)
        with c3:
            x_col = st.selectbox("Group By X (optional)", options=["(None)"] + col_groups["categorical"])
        with c4:
            color_col = st.selectbox("Color (optional)", options=["(None)"] + col_groups["categorical"])

    elif chart_type == "Scatter Plot":
        if len(numeric_cols) < 2:
            st.info("Scatter plots require at least two numeric columns.")
            return
        with c2:
            x_col = st.selectbox("X Axis", options=numeric_cols, index=0)
        with c3:
            y_col = st.selectbox("Y Axis", options=numeric_cols, index=min(1, len(numeric_cols) - 1))
        with c4:
            color_col = st.selectbox("Color (optional)", options=["(None)"] + col_groups["categorical"] + numeric_cols)
        opt1, opt2 = st.columns([1, 3])
        with opt1:
            size_col = st.selectbox("Bubble Size (optional)", options=["(None)"] + numeric_cols)
        with opt2:
            add_trendline = st.checkbox("Overlay linear OLS trendline", value=True)

    elif chart_type == "Aggregated Bar":
        with c2:
            x_col = st.selectbox("Category X", options=col_groups["categorical"] or all_cols)
        with c3:
            agg_func = st.selectbox("Aggregation", options=["count", "sum", "mean", "median", "min", "max"])
        with c4:
            if agg_func == "count":
                top_k = st.slider("Top Categories", min_value=5, max_value=40, value=15)
            else:
                if not numeric_cols:
                    st.info("Numeric aggregations require at least one numeric column. Switch Aggregation to `count`.")
                    return
                y_col = st.selectbox("Numeric Metric Y", options=numeric_cols)
        opt1, opt2 = st.columns(2)
        with opt1:
            color_col = st.selectbox("Stack / Group Color (optional)", options=["(None)"] + col_groups["categorical"])
        with opt2:
            if agg_func != "count":
                top_k = st.slider("Top Categories", min_value=5, max_value=40, value=15)

    elif chart_type == "Time Series":
        if not datetime_cols or not numeric_cols:
            st.info("Time Series requires at least one datetime column and one numeric column.")
            return
        with c2:
            x_col = st.selectbox("Date / Time Column", options=datetime_cols)
        with c3:
            y_col = st.selectbox("Metric Y", options=numeric_cols)
        with c4:
            agg_func = st.selectbox("Aggregation", options=["sum", "mean", "median", "count"])
        opt1, opt2 = st.columns(2)
        with opt1:
            time_freq = st.selectbox("Resample Frequency", options=["Auto", "Daily", "Weekly", "Monthly", "Quarterly"])
        with opt2:
            color_col = st.selectbox("Series Color (optional)", options=["(None)"] + col_groups["categorical"])

    try:
        fig = make_custom_chart(
            df=df,
            chart_type=chart_type,
            x_col=x_col,
            y_col=y_col,
            color_col=color_col,
            size_col=size_col,
            agg_func=agg_func,
            bins=bins,
            top_k=top_k,
            add_trendline=add_trendline,
            time_freq=time_freq,
        )
        st.plotly_chart(fig, use_container_width=True)
    except Exception as exc:
        st.error(f"Could not render chart: {exc}")


def render_correlation_tab(df: pd.DataFrame) -> None:
    """Render numeric correlation matrix and top correlated pairs."""
    numeric_cols = classify_columns(df)["numeric"]
    if len(numeric_cols) < 2:
        st.info("Correlation analysis requires at least 2 numeric columns.")
        return

    c1, c2 = st.columns([3, 1])
    with c1:
        selected = st.multiselect(
            "Numeric columns to correlate",
            options=numeric_cols,
            default=numeric_cols[: min(10, len(numeric_cols))],
        )
    with c2:
        method = st.selectbox("Method", options=["pearson", "spearman", "kendall"])

    if len(selected) < 2:
        st.warning("Select at least 2 numeric columns.")
        return

    fig = make_correlation_heatmap(df, selected, method=method)
    if fig is not None:
        st.plotly_chart(fig, use_container_width=True)

    # Top strongest correlations table
    corr_matrix = df[selected].corr(method=method)
    pairs = []
    for i, col_a in enumerate(selected):
        for col_b in selected[i + 1 :]:
            val = corr_matrix.loc[col_a, col_b]
            if pd.notna(val):
                pairs.append(
                    {
                        "Column A": col_a,
                        "Column B": col_b,
                        "Correlation": round(float(val), 4),
                        "Abs Correlation": round(abs(float(val)), 4),
                    }
                )
    if pairs:
        st.subheader("Strongest Pairwise Relationships")
        pairs_df = pd.DataFrame(pairs).sort_values("Abs Correlation", ascending=False).drop(columns=["Abs Correlation"])
        st.dataframe(pairs_df, use_container_width=True, hide_index=True)


def render_sql_tab(df: pd.DataFrame, info: DatasetInfo) -> None:
    """Render DuckDB SQL workbench targeting the active DataFrame as `data`."""
    col_groups = classify_columns(df)
    presets = build_sql_presets(
        df=df,
        numeric_cols=col_groups["numeric"],
        categorical_cols=col_groups["categorical"],
        datetime_cols=col_groups["datetime"],
    )

    st.markdown("Query the active filtered dataset using **DuckDB SQL**. Reference the table as `data`.")

    with st.expander("Table Schema (`data`)", expanded=False):
        schema_df = pd.DataFrame({"Column": df.columns, "Dtype": [str(t) for t in df.dtypes]})
        st.dataframe(schema_df, use_container_width=True, hide_index=True)

    sql_state_key = f"sql_query_text_{info.name}"
    preset_choice_key = f"sql_preset_prev_{info.name}"

    p_col1, p_col2 = st.columns([2, 1])
    with p_col1:
        selected_preset = st.selectbox("Starter Queries", options=list(presets.keys()))
    with p_col2:
        st.write("")
        st.write("")
        load_preset = st.button("Load Starter Query", use_container_width=True)

    if sql_state_key not in st.session_state:
        st.session_state[sql_state_key] = presets[selected_preset]
        st.session_state[preset_choice_key] = selected_preset
    elif load_preset:
        st.session_state[sql_state_key] = presets[selected_preset]
        st.session_state[preset_choice_key] = selected_preset

    query_text = st.text_area(
        "SQL Query",
        key=sql_state_key,
        height=170,
    )

    run_clicked = st.button("Run SQL Query", type="primary")
    result_key = f"sql_result_{info.name}"

    if run_clicked or load_preset or result_key not in st.session_state:
        try:
            res_df, elapsed_ms = run_duckdb_query(df, query_text)
            st.session_state[result_key] = (res_df, elapsed_ms, None)
        except Exception as exc:
            st.session_state[result_key] = (None, 0.0, str(exc))

    res_df, elapsed_ms, err_msg = st.session_state[result_key]
    if err_msg:
        st.error(f"SQL Error: {err_msg}")
        return

    if res_df is not None:
        st.caption(f"Returned **{len(res_df):,}** rows × **{len(res_df.columns)}** columns in **{elapsed_ms:.1f} ms**")
        st.dataframe(res_df, use_container_width=True, height=340)

        d1, d2, _ = st.columns([1, 1, 4])
        with d1:
            st.download_button(
                "Export Result CSV",
                data=to_csv_bytes(res_df),
                file_name="query_result.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with d2:
            st.download_button(
                "Export Result Parquet",
                data=to_parquet_bytes(res_df),
                file_name="query_result.parquet",
                mime="application/octet-stream",
                use_container_width=True,
            )


def main() -> None:
    """Application entrypoint."""
    raw_df, info, active_df = render_sidebar()
    render_header_and_kpis(raw_df, active_df, info)

    tab_overview, tab_quality, tab_charts, tab_corr, tab_sql = st.tabs(
        [
            "📋 Overview & Preview",
            "🩺 Data Quality & Stats",
            "📈 Chart Builder",
            "🔗 Correlations",
            "🦆 DuckDB SQL",
        ]
    )

    with tab_overview:
        render_overview_tab(active_df, info)
    with tab_quality:
        render_quality_tab(active_df)
    with tab_charts:
        render_chart_builder_tab(active_df)
    with tab_corr:
        render_correlation_tab(active_df)
    with tab_sql:
        render_sql_tab(active_df, info)


if __name__ == "__main__":
    main()
