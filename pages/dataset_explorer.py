"""Interactive OULAD Dataset Explorer page for EduPredict AI."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.charts import (
    plot_categorical_counts,
    plot_missing_values_bar,
    plot_numeric_distribution,
    plot_table_overview_bar,
)
from components.metrics import render_kpi_row, render_page_header
from config import APP_CONFIG
from pages import eda
from src.data_loader import (
    DatasetLoadResult,
    check_table_relationships,
    get_column_info,
    get_duplicate_summary,
    get_missing_values_summary,
    get_statistical_summary,
    get_table_overview,
    load_all_oulad_tables,
)


@st.cache_resource(show_spinner="Loading OULAD raw CSV tables...")
def _load_cached_dataset(data_dir_str: str) -> DatasetLoadResult:
    """Load OULAD tables once and keep raw DataFrames immutable in cache."""
    return load_all_oulad_tables(data_dir=data_dir_str)


@st.cache_data(show_spinner="Computing dataset overview...")
def _compute_cached_overview(data_dir_str: str) -> pd.DataFrame:
    """Compute and cache the cross-table overview metrics."""
    result = _load_cached_dataset(data_dir_str)
    return get_table_overview(result.tables)


@st.cache_data(show_spinner="Checking relational integrity across OULAD tables...")
def _compute_cached_relationships(data_dir_str: str) -> pd.DataFrame:
    """Compute and cache foreign-key overlap checks across tables."""
    result = _load_cached_dataset(data_dir_str)
    return check_table_relationships(result.tables)


def _render_missing_and_error_notices(result: DatasetLoadResult) -> None:
    """Display clear diagnostic messages for missing or invalid OULAD files."""
    if result.missing_files:
        st.warning(
            f"Missing OULAD file(s) in `{result.data_dir}`: "
            f"{', '.join(result.missing_files)}. "
            "Available tables are still loaded below."
        )

    other_errors = {
        name: msg
        for name, msg in result.errors.items()
        if f"{name}.csv" not in result.missing_files
    }
    for table_name, message in other_errors.items():
        st.error(f"Validation error for `{table_name}`: {message}")


def _render_validation_tab(result: DatasetLoadResult, rel_df: pd.DataFrame) -> None:
    """Render schema validation results and inter-table relationship checks."""
    validation_rows = [
        {
            "table_name": v.table_name,
            "file_found": v.exists,
            "schema_valid": v.is_valid,
            "expected_cols": len(v.expected_columns),
            "actual_cols": len(v.actual_columns),
            "missing_cols": ", ".join(v.missing_columns) or "None",
            "extra_cols": ", ".join(v.extra_columns) or "None",
            "status_detail": v.error_message or "OK",
        }
        for v in result.validations.values()
    ]
    st.markdown("#### Schema Validation Summary")
    st.dataframe(pd.DataFrame(validation_rows), use_container_width=True, hide_index=True)

    st.markdown("#### Relational Integrity Checks")
    st.caption(
        "Verifies foreign-key overlap between child and parent OULAD tables "
        "when both tables are available."
    )
    st.dataframe(rel_df, use_container_width=True, hide_index=True)


def _render_table_inspector(table_name: str, df: pd.DataFrame) -> None:
    """Render detailed preview, quality, types, and statistics for one table."""
    dup_info = get_duplicate_summary(df)
    missing_df = get_missing_values_summary(df)
    total_missing = int(missing_df["missing_count"].sum()) if not missing_df.empty else 0

    render_kpi_row(
        [
            {"label": "Records", "value": f"{len(df):,}"},
            {"label": "Columns", "value": f"{df.shape[1]:,}"},
            {
                "label": "Duplicate Rows",
                "value": f"{dup_info['duplicate_count']:,}",
                "delta": f"{dup_info['duplicate_pct']}% of rows",
            },
            {"label": "Missing Cells", "value": f"{total_missing:,}"},
        ]
    )

    tab_preview, tab_schema, tab_missing, tab_stats = st.tabs(
        [
            "Data Preview",
            "Columns & Data Types",
            "Missing Values",
            "Statistical Summary & Plots",
        ]
    )

    with tab_preview:
        ctrl_col1, ctrl_col2 = st.columns([1, 2])
        with ctrl_col1:
            preview_rows = st.slider(
                "Rows to preview",
                min_value=5,
                max_value=100,
                value=15,
                step=5,
                key=f"preview_rows_{table_name}",
            )
        with ctrl_col2:
            selected_cols = st.multiselect(
                "Filter columns",
                options=list(df.columns),
                default=list(df.columns),
                key=f"preview_cols_{table_name}",
            )

        if selected_cols:
            st.dataframe(
                df[selected_cols].head(preview_rows),
                use_container_width=True,
            )
        else:
            st.info("Select at least one column to preview records.")

    with tab_schema:
        col_info_df = get_column_info(df)
        st.dataframe(col_info_df, use_container_width=True, hide_index=True)

    with tab_missing:
        chart_col, table_col = st.columns([1.2, 1])
        with chart_col:
            fig_missing = plot_missing_values_bar(missing_df, table_name)
            st.plotly_chart(fig_missing, use_container_width=True)
        with table_col:
            st.dataframe(missing_df, use_container_width=True, hide_index=True)

    with tab_stats:
        numeric_summary, categorical_summary = get_statistical_summary(df)

        if not numeric_summary.empty:
            st.markdown("##### Numeric Columns Summary")
            st.dataframe(numeric_summary, use_container_width=True, hide_index=True)
        else:
            st.info("No numeric columns present in this table.")

        if not categorical_summary.empty:
            st.markdown("##### Categorical / Text Columns Summary")
            st.dataframe(
                categorical_summary, use_container_width=True, hide_index=True
            )

        st.markdown("##### Interactive Column Distribution")
        chosen_col = st.selectbox(
            "Select column to visualize",
            options=list(df.columns),
            key=f"dist_col_{table_name}",
        )
        if chosen_col:
            if pd.api.types.is_numeric_dtype(df[chosen_col]):
                fig_dist = plot_numeric_distribution(df[chosen_col], chosen_col)
            else:
                fig_dist = plot_categorical_counts(df[chosen_col], chosen_col)
            st.plotly_chart(fig_dist, use_container_width=True)


def _render_raw_explorer() -> None:
    """Render raw OULAD table validation, profiling, and distribution inspection."""
    data_dir_str = str(APP_CONFIG.paths.raw_data_dir)
    if st.button("Reload Dataset from Disk", type="secondary"):
        st.cache_resource.clear()
        st.cache_data.clear()

    result = _load_cached_dataset(data_dir_str)
    _render_missing_and_error_notices(result)

    if not result.tables:
        st.error(
            "No valid OULAD CSV tables could be loaded. "
            f"Please add OULAD CSV files to `{result.data_dir}` and click Reload."
        )
        return

    overview_df = _compute_cached_overview(data_dir_str)
    rel_df = _compute_cached_relationships(data_dir_str)

    total_records = int(overview_df["row_count"].sum())
    total_missing = int(overview_df["missing_cells"].sum())
    total_duplicates = int(overview_df["duplicate_rows"].sum())

    render_kpi_row(
        [
            {
                "label": "Tables Loaded",
                "value": f"{len(result.tables)} / {len(result.validations)}",
            },
            {"label": "Total Records", "value": f"{total_records:,}"},
            {"label": "Total Missing Cells", "value": f"{total_missing:,}"},
            {"label": "Exact Duplicate Rows", "value": f"{total_duplicates:,}"},
        ]
    )

    st.divider()
    st.subheader("Dataset Overview")
    ov_col1, ov_col2 = st.columns([1.2, 1])
    with ov_col1:
        st.dataframe(overview_df, use_container_width=True, hide_index=True)
    with ov_col2:
        st.plotly_chart(plot_table_overview_bar(overview_df), use_container_width=True)

    with st.expander("Schema Validation & Table Relationships", expanded=False):
        _render_validation_tab(result, rel_df)

    st.divider()
    st.subheader("Table-Level Inspection")
    table_names = sorted(result.tables.keys())
    default_index = (
        table_names.index("studentInfo") if "studentInfo" in table_names else 0
    )
    selected_table = st.selectbox(
        "Choose an OULAD table to inspect",
        options=table_names,
        index=default_index,
    )
    _render_table_inspector(selected_table, result.tables[selected_table])


def render() -> None:
    """Render the OULAD Dataset Explorer & EDA page."""
    render_page_header(
        "Dataset Explorer & Exploratory Analysis",
        f"Inspecting unmodified OULAD CSV tables from `{APP_CONFIG.paths.raw_data_dir}` "
        "with schema validation, relationship checks, and empirical EDA.",
    )
    tab_raw, tab_eda = st.tabs(
        ["Raw Tables & Quality Checks", "Exploratory Data Analysis (OULAD)"]
    )
    with tab_raw:
        _render_raw_explorer()
    with tab_eda:
        eda.render()


if __name__ == "__main__":
    render()
