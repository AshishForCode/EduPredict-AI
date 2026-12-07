"""Reusable Plotly chart helpers for EduPredict AI."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def plot_table_overview_bar(overview_df: pd.DataFrame) -> go.Figure:
    """Create a horizontal bar chart of row counts across loaded OULAD tables.

    Args:
        overview_df: DataFrame containing ``table_name`` and ``row_count`` columns.

    Returns:
        Configured Plotly Figure.
    """
    sorted_df = overview_df.sort_values("row_count", ascending=True)
    fig = px.bar(
        sorted_df,
        x="row_count",
        y="table_name",
        orientation="h",
        text="row_count",
        title="Record Count by OULAD Table",
        labels={"row_count": "Number of Records", "table_name": "Dataset Table"},
    )
    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig.update_layout(height=360, margin=dict(l=20, r=40, t=50, b=20))
    return fig


def plot_missing_values_bar(missing_df: pd.DataFrame, table_name: str) -> go.Figure:
    """Create a bar chart showing missing value percentages per column.

    Args:
        missing_df: DataFrame with ``column``, ``missing_count``, and ``missing_pct``.
        table_name: Name of the inspected table for chart titling.

    Returns:
        Configured Plotly Figure.
    """
    filtered = missing_df[missing_df["missing_count"] > 0].sort_values(
        "missing_pct", ascending=True
    )
    if filtered.empty:
        fig = go.Figure()
        fig.add_annotation(
            text=f"No missing values detected in {table_name}",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=14),
        )
        fig.update_layout(
            title=f"Missing Values — {table_name}",
            height=260,
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
        )
        return fig

    fig = px.bar(
        filtered,
        x="missing_pct",
        y="column",
        orientation="h",
        text="missing_count",
        title=f"Missing Values (%) — {table_name}",
        labels={"missing_pct": "Missing (%)", "column": "Column"},
    )
    fig.update_traces(texttemplate="%{text:,} rows", textposition="outside")
    fig.update_layout(
        height=max(280, 42 * len(filtered) + 90),
        margin=dict(l=20, r=50, t=50, b=20),
    )
    return fig


def plot_numeric_distribution(
    series: pd.Series, column_name: str, bins: int = 25
) -> go.Figure:
    """Create a fast binned histogram using exact NumPy bin counts on full data.

    Args:
        series: Numeric Pandas Series.
        column_name: Column label for display.
        bins: Maximum number of histogram bins.

    Returns:
        Configured Plotly Figure.
    """
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        fig = go.Figure()
        fig.add_annotation(
            text=f"No valid numeric values in {column_name}",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        fig.update_layout(title=f"Distribution — {column_name}", height=320)
        return fig

    unique_count = clean.nunique()
    if unique_count <= bins:
        counts = clean.value_counts().sort_index()
        x_labels = [str(val) for val in counts.index]
        y_values = counts.values
    else:
        hist_counts, bin_edges = np.histogram(clean.to_numpy(), bins=bins)
        x_labels = [
            f"{bin_edges[i]:.2f}–{bin_edges[i + 1]:.2f}"
            for i in range(len(hist_counts))
        ]
        y_values = hist_counts

    fig = go.Figure(
        data=[
            go.Bar(
                x=x_labels,
                y=y_values,
                hovertemplate="%{x}<br>Count: %{y:,}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=f"Distribution of {column_name} (n={len(clean):,})",
        xaxis_title=column_name,
        yaxis_title="Count",
        height=360,
        margin=dict(l=20, r=20, t=50, b=40),
    )
    return fig


def plot_categorical_counts(
    series: pd.Series, column_name: str, top_n: int = 15
) -> go.Figure:
    """Create a horizontal bar chart of top category frequencies.

    Args:
        series: Categorical/object Pandas Series.
        column_name: Column label for display.
        top_n: Maximum number of top categories to display.

    Returns:
        Configured Plotly Figure.
    """
    value_counts = (
        series.fillna("<Missing>").astype(str).value_counts().head(top_n)
    )
    df_counts = value_counts.rename_axis("category").reset_index(name="count")
    df_counts = df_counts.sort_values("count", ascending=True)

    fig = px.bar(
        df_counts,
        x="count",
        y="category",
        orientation="h",
        text="count",
        title=f"Top {len(df_counts)} Categories in {column_name}",
        labels={"count": "Count", "category": column_name},
    )
    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig.update_layout(
        height=max(300, 34 * len(df_counts) + 100),
        margin=dict(l=20, r=50, t=50, b=20),
    )
    return fig


def plot_eda_pie(
    df: pd.DataFrame,
    names_col: str,
    values_col: str,
    title: str,
    color_map: dict[str, str] | None = None,
) -> go.Figure:
    """Create a Plotly donut/pie chart for categorical outcome shares."""
    fig = px.pie(
        df,
        names=names_col,
        values=values_col,
        title=title,
        hole=0.35,
        color=names_col if color_map else None,
        color_discrete_map=color_map or {},
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(height=380, margin=dict(l=20, r=20, t=55, b=20))
    return fig


def plot_eda_bar(
    df: pd.DataFrame,
    category_col: str,
    value_col: str,
    title: str,
    orientation: str = "v",
    color_col: str | None = None,
    color_map: dict[str, str] | None = None,
) -> go.Figure:
    """Create a Plotly bar chart with exact formatted labels."""
    if orientation == "h":
        plot_df = df.sort_values(value_col, ascending=True)
        fig = px.bar(
            plot_df,
            x=value_col,
            y=category_col,
            orientation="h",
            text=value_col,
            title=title,
            color=color_col,
            color_discrete_map=color_map or {},
        )
        fig.update_traces(texttemplate="%{text:,}", textposition="outside")
        fig.update_layout(
            height=max(320, 34 * len(plot_df) + 100),
            margin=dict(l=20, r=60, t=55, b=20),
        )
    else:
        fig = px.bar(
            df,
            x=category_col,
            y=value_col,
            text=value_col,
            title=title,
            color=color_col,
            color_discrete_map=color_map or {},
        )
        fig.update_traces(texttemplate="%{text:,}", textposition="outside")
        fig.update_layout(height=380, margin=dict(l=20, r=20, t=55, b=40))
    return fig


def plot_eda_box_by_outcome(
    df: pd.DataFrame,
    value_col: str,
    outcome_order: tuple[str, ...],
    color_map: dict[str, str],
    title: str,
    y_label: str,
    log1p: bool = False,
) -> go.Figure:
    """Create a Plotly box plot comparing a numeric metric across academic outcomes."""
    fig = go.Figure()
    for outcome in outcome_order:
        subset = df.loc[df["final_result"] == outcome, value_col].dropna()
        if subset.empty:
            continue
        values = np.log1p(subset.to_numpy()) if log1p else subset.to_numpy()
        fig.add_trace(
            go.Box(
                y=values,
                name=f"{outcome} (n={len(subset):,})",
                boxpoints=False,
                marker_color=color_map.get(outcome),
            )
        )
    fig.update_layout(
        title=title,
        yaxis_title=y_label,
        xaxis_title="Final Result",
        height=400,
        showlegend=False,
        margin=dict(l=20, r=20, t=55, b=30),
    )
    return fig


def plot_eda_stacked_percentage(
    pct_df: pd.DataFrame,
    x_col: str,
    outcome_order: tuple[str, ...],
    color_map: dict[str, str],
    title: str,
) -> go.Figure:
    """Create a 100% stacked bar chart of outcome percentages across groups."""
    fig = go.Figure()
    x_labels = [
        f"{row[x_col]} (n={int(row['Total (n)']):,})" for _, row in pct_df.iterrows()
    ]
    for outcome in outcome_order:
        if outcome in pct_df.columns:
            fig.add_trace(
                go.Bar(
                    name=outcome,
                    x=x_labels,
                    y=pct_df[outcome],
                    marker_color=color_map.get(outcome),
                    text=pct_df[outcome].map(lambda v: f"{v:.1f}%"),
                    textposition="inside",
                )
            )
    fig.update_layout(
        barmode="stack",
        title=title,
        xaxis_title="Previous Attempts",
        yaxis_title="Percentage of Enrollments (%)",
        height=400,
        margin=dict(l=20, r=20, t=55, b=40),
    )
    return fig


def plot_eda_correlation_heatmap(corr_df: pd.DataFrame, title: str) -> go.Figure:
    """Create an annotated correlation heatmap for non-ID numeric features."""
    fig = px.imshow(
        corr_df,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
        title=title,
    )
    fig.update_layout(height=460, margin=dict(l=20, r=20, t=60, b=30))
    return fig
