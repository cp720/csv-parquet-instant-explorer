"""Interactive Plotly chart builders for profiling, distributions, and correlations."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def make_missing_bar_chart(profile_df: pd.DataFrame) -> Optional[go.Figure]:
    """Horizontal bar chart showing missingness percentage by column."""
    missing = profile_df[profile_df["Missing"] > 0].sort_values("Missing (%)", ascending=True)
    if missing.empty:
        return None
    fig = px.bar(
        missing,
        x="Missing (%)",
        y="Column",
        orientation="h",
        text="Missing",
        color="Missing (%)",
        color_continuous_scale="Reds",
        title="Missing Values by Column",
    )
    fig.update_layout(
        height=max(260, 32 * len(missing) + 90),
        margin=dict(l=10, r=20, t=45, b=20),
        coloraxis_showscale=False,
    )
    fig.update_traces(texttemplate="%{text:,} nulls", textposition="outside")
    return fig


def make_missing_heatmap(missing_matrix: pd.DataFrame) -> Optional[go.Figure]:
    """Heatmap of sampled rows vs columns highlighting missing cell patterns."""
    if missing_matrix.empty or missing_matrix.values.sum() == 0:
        return None
    fig = px.imshow(
        missing_matrix.T,
        color_continuous_scale=[[0.0, "#E2E8F0"], [1.0, "#EF4444"]],
        zmin=0,
        zmax=1,
        aspect="auto",
        labels=dict(x="Sampled Row Position", y="Column", color="Is Missing"),
        title="Missing-Value Pattern Matrix (Red = Missing, Gray = Present)",
    )
    fig.update_layout(
        height=max(300, 24 * len(missing_matrix.columns) + 100),
        margin=dict(l=10, r=20, t=45, b=20),
        coloraxis_showscale=False,
    )
    return fig


def make_correlation_heatmap(
    df: pd.DataFrame,
    columns: list[str],
    method: str = "pearson",
) -> Optional[go.Figure]:
    """Render an annotated correlation matrix for selected numeric columns."""
    if len(columns) < 2:
        return None
    corr = df[columns].corr(method=method).round(3)
    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
        title=f"{method.title()} Correlation Matrix",
    )
    fig.update_layout(
        height=max(420, 42 * len(columns) + 120),
        margin=dict(l=10, r=20, t=50, b=20),
    )
    return fig


def make_custom_chart(
    df: pd.DataFrame,
    chart_type: str,
    x_col: Optional[str] = None,
    y_col: Optional[str] = None,
    color_col: Optional[str] = None,
    size_col: Optional[str] = None,
    agg_func: str = "mean",
    bins: int = 30,
    top_k: int = 20,
    add_trendline: bool = False,
    time_freq: str = "Auto",
) -> go.Figure:
    """Build an interactive Plotly figure from user-selected chart parameters."""
    color_arg = None if color_col in (None, "(None)") else color_col
    size_arg = None if size_col in (None, "(None)") else size_col

    if chart_type == "Histogram":
        fig = px.histogram(
            df,
            x=x_col,
            color=color_arg,
            nbins=bins,
            marginal="box",
            opacity=0.85,
            title=f"Distribution of {x_col}",
        )

    elif chart_type == "Box Plot":
        fig = px.box(
            df,
            x=x_col if x_col and x_col != "(None)" else None,
            y=y_col,
            color=color_arg,
            points="outliers",
            title=f"Box Plot of {y_col}" + (f" by {x_col}" if x_col and x_col != "(None)" else ""),
        )

    elif chart_type == "Violin Plot":
        fig = px.violin(
            df,
            x=x_col if x_col and x_col != "(None)" else None,
            y=y_col,
            color=color_arg,
            box=True,
            points="outliers",
            title=f"Violin Plot of {y_col}" + (f" by {x_col}" if x_col and x_col != "(None)" else ""),
        )

    elif chart_type == "Scatter Plot":
        plot_df = df.dropna(subset=[x_col, y_col])
        if len(plot_df) > 15_000:
            plot_df = plot_df.sample(15_000, random_state=42)
        fig = px.scatter(
            plot_df,
            x=x_col,
            y=y_col,
            color=color_arg,
            size=size_arg,
            opacity=0.75,
            title=f"{y_col} vs. {x_col}",
        )
        if add_trendline and pd.api.types.is_numeric_dtype(plot_df[x_col]) and pd.api.types.is_numeric_dtype(plot_df[y_col]):
            valid = plot_df[[x_col, y_col]].dropna()
            if len(valid) >= 2 and valid[x_col].nunique() > 1:
                slope, intercept = np.polyfit(valid[x_col].to_numpy(dtype=float), valid[y_col].to_numpy(dtype=float), 1)
                x_line = np.linspace(float(valid[x_col].min()), float(valid[x_col].max()), 100)
                y_line = slope * x_line + intercept
                fig.add_trace(
                    go.Scatter(
                        x=x_line,
                        y=y_line,
                        mode="lines",
                        name=f"OLS Fit (slope={slope:.3g})",
                        line=dict(color="#0F172A", width=2, dash="dash"),
                    )
                )

    elif chart_type == "Aggregated Bar":
        group_cols = [x_col] + ([color_arg] if color_arg and color_arg != x_col else [])
        if agg_func == "count":
            grouped = df.groupby(group_cols, dropna=False).size().reset_index(name="count")
            metric_label = "count"
        else:
            grouped = getattr(df.groupby(group_cols, dropna=False)[y_col], agg_func)().reset_index()
            metric_label = y_col

        # Keep top_k categories ordered by total value
        top_cats = (
            grouped.groupby(x_col, dropna=False)[metric_label]
            .sum()
            .nlargest(top_k)
            .index.tolist()
        )
        grouped = grouped[grouped[x_col].isin(top_cats)]
        grouped[x_col] = grouped[x_col].fillna("<MISSING>").astype(str)
        fig = px.bar(
            grouped,
            x=x_col,
            y=metric_label,
            color=color_arg if color_arg != x_col else None,
            barmode="group",
            title=f"{agg_func.upper()}({metric_label}) by {x_col} (Top {top_k})",
        )
        fig.update_xaxes(categoryorder="total descending")

    elif chart_type == "Time Series":
        ts_df = df.dropna(subset=[x_col]).copy()
        ts_df[x_col] = pd.to_datetime(ts_df[x_col], errors="coerce")
        ts_df = ts_df.dropna(subset=[x_col])

        freq_map = {"Daily": "D", "Weekly": "W", "Monthly": "ME", "Quarterly": "QE"}
        if time_freq in freq_map:
            rule = freq_map[time_freq]
            if color_arg:
                ts_df[color_arg] = ts_df[color_arg].fillna("<MISSING>").astype(str)
                grouped = (
                    ts_df.set_index(x_col)
                    .groupby(color_arg)[y_col]
                    .resample(rule)
                    .agg(agg_func)
                    .reset_index()
                )
            else:
                grouped = (
                    ts_df.set_index(x_col)[y_col]
                    .resample(rule)
                    .agg(agg_func)
                    .reset_index()
                )
            plot_df = grouped
        else:
            group_cols = [x_col] + ([color_arg] if color_arg else [])
            plot_df = getattr(ts_df.groupby(group_cols, dropna=False)[y_col], agg_func)().reset_index()
            plot_df = plot_df.sort_values(x_col)

        fig = px.line(
            plot_df,
            x=x_col,
            y=y_col,
            color=color_arg,
            markers=len(plot_df) <= 90,
            title=f"{agg_func.upper()}({y_col}) over {x_col}",
        )

    else:
        raise ValueError(f"Unsupported chart type: {chart_type}")

    fig.update_layout(height=470, margin=dict(l=15, r=20, t=50, b=25))
    return fig
