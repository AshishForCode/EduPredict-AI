"""OULAD dataset loading, schema validation, profiling, and relationship checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence
import zipfile

import pandas as pd

from config import APP_CONFIG

# Official Open University Learning Analytics Dataset (OULAD) expected tables
# and their exact column schemas.
OULAD_SCHEMA: dict[str, tuple[str, ...]] = {
    "courses": (
        "code_module",
        "code_presentation",
        "module_presentation_length",
    ),
    "assessments": (
        "code_module",
        "code_presentation",
        "id_assessment",
        "assessment_type",
        "date",
        "weight",
    ),
    "vle": (
        "id_site",
        "code_module",
        "code_presentation",
        "activity_type",
        "week_from",
        "week_to",
    ),
    "studentInfo": (
        "code_module",
        "code_presentation",
        "id_student",
        "gender",
        "region",
        "highest_education",
        "imd_band",
        "age_band",
        "num_of_prev_attempts",
        "studied_credits",
        "disability",
        "final_result",
    ),
    "studentRegistration": (
        "code_module",
        "code_presentation",
        "id_student",
        "date_registration",
        "date_unregistration",
    ),
    "studentAssessment": (
        "id_assessment",
        "id_student",
        "date_submitted",
        "is_banked",
        "score",
    ),
    "studentVle": (
        "code_module",
        "code_presentation",
        "id_student",
        "id_site",
        "date",
        "sum_click",
    ),
}

# Foreign-key / relational links: (child_table, parent_table, join_columns)
OULAD_RELATIONSHIPS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("studentInfo", "courses", ("code_module", "code_presentation")),
    (
        "studentRegistration",
        "studentInfo",
        ("code_module", "code_presentation", "id_student"),
    ),
    ("assessments", "courses", ("code_module", "code_presentation")),
    ("studentAssessment", "assessments", ("id_assessment",)),
    ("studentAssessment", "studentInfo", ("id_student",)),
    ("vle", "courses", ("code_module", "code_presentation")),
    ("studentVle", "vle", ("id_site", "code_module", "code_presentation")),
    (
        "studentVle",
        "studentInfo",
        ("code_module", "code_presentation", "id_student"),
    ),
)

# OULAD encodes missing values in CSV files using "?" in addition to blank cells.
OULAD_NA_VALUES: tuple[str, ...] = ("?",)


class DatasetNotFoundError(FileNotFoundError):
    """Raised when an expected OULAD dataset file or directory is missing."""


class DatasetValidationError(ValueError):
    """Raised when an OULAD dataset table fails schema validation."""


@dataclass(frozen=True)
class TableValidationResult:
    """Validation outcome for a single OULAD CSV table."""

    table_name: str
    file_path: Path
    exists: bool
    is_valid: bool
    expected_columns: tuple[str, ...]
    actual_columns: tuple[str, ...] = ()
    missing_columns: tuple[str, ...] = ()
    extra_columns: tuple[str, ...] = ()
    error_message: str | None = None


@dataclass
class DatasetLoadResult:
    """Container for loaded OULAD tables and validation/error diagnostics."""

    data_dir: Path
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    validations: dict[str, TableValidationResult] = field(default_factory=dict)
    missing_files: list[str] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)

    @property
    def loaded_table_names(self) -> list[str]:
        """Return names of successfully loaded tables."""
        return list(self.tables.keys())


def _resolve_table_name(table_name: str) -> str:
    """Normalize a table name by stripping an optional ``.csv`` suffix."""
    return table_name[:-4] if table_name.lower().endswith(".csv") else table_name


def ensure_oulad_raw_from_archive(
    raw_dir: Path | str = APP_CONFIG.paths.raw_data_dir,
    archive_path: Path | str | None = None,
) -> bool:
    """Extract OULAD CSVs from bundled ``data/external/oulad.zip`` if missing.

    Uses strict path-traversal checks so zip extraction stays confined to ``raw_dir``.
    Returns True if extraction ran, False if files were already present or archive absent.
    """
    target_dir = Path(raw_dir)
    zip_file = Path(archive_path) if archive_path else (APP_CONFIG.paths.external_data_dir / "oulad.zip")
    if not zip_file.is_file():
        return False

    missing = [name for name in OULAD_SCHEMA if not (target_dir / f"{name}.csv").is_file()]
    if not missing:
        return False

    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_target = target_dir.resolve()
    with zipfile.ZipFile(zip_file, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            member_name = Path(member.filename).name
            if not member_name or member_name not in {f"{k}.csv" for k in OULAD_SCHEMA} | {"OULAD.names"}:
                continue
            dest = (target_dir / member_name).resolve()
            if resolved_target not in dest.parents and dest != resolved_target:
                continue
            if not dest.is_file():
                with zf.open(member, "r") as src, dest.open("wb") as dst:
                    dst.write(src.read())
    return True


def discover_oulad_files(
    data_dir: Path | str = APP_CONFIG.paths.raw_data_dir,
) -> dict[str, Path]:
    """Discover which expected OULAD CSV files are present in ``data_dir``.

    Args:
        data_dir: Directory containing raw OULAD CSV files.

    Returns:
        Mapping of table name to existing CSV file path.
    """
    directory = Path(data_dir)
    try:
        if directory.resolve() == APP_CONFIG.paths.raw_data_dir.resolve():
            ensure_oulad_raw_from_archive(raw_dir=directory)
    except OSError:
        pass
    discovered: dict[str, Path] = {}
    if not directory.exists() or not directory.is_dir():
        return discovered

    for table_name in OULAD_SCHEMA:
        candidate = directory / f"{table_name}.csv"
        if candidate.is_file():
            discovered[table_name] = candidate
    return discovered


def validate_table_columns(
    df: pd.DataFrame,
    table_name: str,
    file_path: Path,
    expected_columns: tuple[str, ...] | None = None,
) -> TableValidationResult:
    """Validate that a DataFrame contains all expected columns for an OULAD table.

    Args:
        df: Loaded Pandas DataFrame.
        table_name: Canonical OULAD table name.
        file_path: Source CSV path.
        expected_columns: Optional override of expected column names.

    Returns:
        Structured ``TableValidationResult``.
    """
    canonical_name = _resolve_table_name(table_name)
    expected = expected_columns or OULAD_SCHEMA.get(canonical_name, ())
    actual = tuple(str(col) for col in df.columns)
    missing = tuple(col for col in expected if col not in actual)
    extra = tuple(col for col in actual if expected and col not in expected)

    is_valid = len(missing) == 0 and len(actual) > 0
    error_message: str | None = None
    if missing:
        error_message = (
            f"Table '{canonical_name}' is missing required column(s): "
            f"{', '.join(missing)}."
        )
    elif len(actual) == 0:
        error_message = f"Table '{canonical_name}' contains no columns."

    return TableValidationResult(
        table_name=canonical_name,
        file_path=file_path,
        exists=True,
        is_valid=is_valid,
        expected_columns=expected,
        actual_columns=actual,
        missing_columns=missing,
        extra_columns=extra,
        error_message=error_message,
    )


def load_oulad_table(
    table_name: str,
    data_dir: Path | str = APP_CONFIG.paths.raw_data_dir,
    nrows: int | None = None,
    strict: bool = False,
) -> tuple[pd.DataFrame | None, TableValidationResult]:
    """Load and validate a single OULAD CSV table without modifying source files.

    Args:
        table_name: Canonical table name (with or without ``.csv``).
        data_dir: Directory containing raw CSV files.
        nrows: Optional row limit for lightweight sampling/testing.
        strict: If True, raise ``DatasetNotFoundError`` or
            ``DatasetValidationError`` on missing or invalid files.

    Returns:
        Tuple of ``(dataframe_or_none, TableValidationResult)``.
    """
    canonical_name = _resolve_table_name(table_name)
    if canonical_name not in OULAD_SCHEMA:
        available = ", ".join(OULAD_SCHEMA.keys())
        message = (
            f"Unknown OULAD table '{table_name}'. "
            f"Expected one of: {available}."
        )
        if strict:
            raise DatasetValidationError(message)
        return None, TableValidationResult(
            table_name=canonical_name,
            file_path=Path(data_dir) / f"{canonical_name}.csv",
            exists=False,
            is_valid=False,
            expected_columns=(),
            error_message=message,
        )

    directory = Path(data_dir)
    file_path = directory / f"{canonical_name}.csv"
    expected = OULAD_SCHEMA[canonical_name]

    if not directory.exists():
        message = (
            f"Raw dataset directory does not exist: '{directory}'. "
            f"Place OULAD CSV files inside '{directory}'."
        )
        if strict:
            raise DatasetNotFoundError(message)
        return None, TableValidationResult(
            table_name=canonical_name,
            file_path=file_path,
            exists=False,
            is_valid=False,
            expected_columns=expected,
            error_message=message,
        )

    if not file_path.is_file():
        message = (
            f"Missing OULAD file '{file_path.name}' in '{directory}'. "
            f"Download OULAD and place '{file_path.name}' in data/raw/."
        )
        if strict:
            raise DatasetNotFoundError(message)
        return None, TableValidationResult(
            table_name=canonical_name,
            file_path=file_path,
            exists=False,
            is_valid=False,
            expected_columns=expected,
            error_message=message,
        )

    try:
        df = pd.read_csv(
            file_path,
            na_values=list(OULAD_NA_VALUES),
            keep_default_na=True,
            nrows=nrows,
            low_memory=False,
        )
    except pd.errors.EmptyDataError:
        message = f"OULAD file '{file_path.name}' is empty and cannot be parsed."
        if strict:
            raise DatasetValidationError(message)
        return None, TableValidationResult(
            table_name=canonical_name,
            file_path=file_path,
            exists=True,
            is_valid=False,
            expected_columns=expected,
            error_message=message,
        )
    except Exception as exc:
        message = f"Failed to read '{file_path.name}': {exc}"
        if strict:
            raise DatasetValidationError(message) from exc
        return None, TableValidationResult(
            table_name=canonical_name,
            file_path=file_path,
            exists=True,
            is_valid=False,
            expected_columns=expected,
            error_message=message,
        )

    validation = validate_table_columns(df, canonical_name, file_path, expected)
    if strict and not validation.is_valid:
        raise DatasetValidationError(validation.error_message or "Invalid schema.")

    return df, validation


def load_all_oulad_tables(
    data_dir: Path | str = APP_CONFIG.paths.raw_data_dir,
    tables: Sequence[str] | None = None,
    nrows: int | None = None,
) -> DatasetLoadResult:
    """Load all available OULAD CSV tables from ``data_dir``.

    Missing files do not abort loading; they are recorded in ``missing_files``
    and ``errors`` with descriptive messages.

    Args:
        data_dir: Directory containing raw OULAD CSV files.
        tables: Optional subset of OULAD table names to load.
        nrows: Optional maximum rows per table.

    Returns:
        ``DatasetLoadResult`` containing loaded DataFrames and diagnostics.
    """
    directory = Path(data_dir)
    target_tables = (
        [_resolve_table_name(t) for t in tables]
        if tables is not None
        else list(OULAD_SCHEMA.keys())
    )
    result = DatasetLoadResult(data_dir=directory)

    for table_name in target_tables:
        df, validation = load_oulad_table(
            table_name=table_name,
            data_dir=directory,
            nrows=nrows,
            strict=False,
        )
        result.validations[validation.table_name] = validation
        if not validation.exists:
            result.missing_files.append(f"{validation.table_name}.csv")
            if validation.error_message:
                result.errors[validation.table_name] = validation.error_message
            continue

        if df is None or not validation.is_valid:
            if validation.error_message:
                result.errors[validation.table_name] = validation.error_message
            continue

        result.tables[validation.table_name] = df

    return result


def get_duplicate_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute exact duplicate row counts and percentages for a DataFrame."""
    row_count = int(len(df))
    if row_count == 0:
        return {
            "row_count": 0,
            "duplicate_count": 0,
            "duplicate_pct": 0.0,
            "unique_row_count": 0,
        }

    duplicate_count = int(df.duplicated().sum())
    duplicate_pct = round((duplicate_count / row_count) * 100.0, 4)
    return {
        "row_count": row_count,
        "duplicate_count": duplicate_count,
        "duplicate_pct": duplicate_pct,
        "unique_row_count": row_count - duplicate_count,
    }


def get_missing_values_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize missing values per column for a DataFrame."""
    row_count = len(df)
    rows: list[dict[str, Any]] = []
    for col in df.columns:
        missing_count = int(df[col].isna().sum())
        non_null_count = int(row_count - missing_count)
        missing_pct = (
            round((missing_count / row_count) * 100.0, 2) if row_count > 0 else 0.0
        )
        rows.append(
            {
                "column": str(col),
                "dtype": str(df[col].dtype),
                "non_null_count": non_null_count,
                "missing_count": missing_count,
                "missing_pct": missing_pct,
            }
        )

    summary = pd.DataFrame(rows)
    if not summary.empty:
        summary = summary.sort_values(
            by=["missing_count", "column"], ascending=[False, True]
        ).reset_index(drop=True)
    return summary


def get_column_info(df: pd.DataFrame) -> pd.DataFrame:
    """Return data type, completeness, cardinality, and sample values per column."""
    row_count = len(df)
    rows: list[dict[str, Any]] = []
    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        non_null_series = series.dropna()
        sample_value = (
            str(non_null_series.iloc[0]) if not non_null_series.empty else "N/A"
        )
        rows.append(
            {
                "column": str(col),
                "dtype": str(series.dtype),
                "non_null_count": int(row_count - missing_count),
                "missing_count": missing_count,
                "unique_count": int(series.nunique(dropna=True)),
                "sample_value": sample_value,
            }
        )
    return pd.DataFrame(rows)


def get_statistical_summary(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute separate statistical summaries for numeric and categorical columns."""
    numeric_df = df.select_dtypes(include="number")
    numeric_summary = (
        numeric_df.describe().T.reset_index().rename(columns={"index": "column"})
        if not numeric_df.empty
        else pd.DataFrame()
    )

    categorical_df = df.select_dtypes(exclude="number")
    categorical_summary = (
        categorical_df.describe()
        .T.reset_index()
        .rename(columns={"index": "column"})
        if not categorical_df.empty
        else pd.DataFrame()
    )
    return numeric_summary, categorical_summary


def get_table_overview(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build a high-level profiling overview across all loaded OULAD tables."""
    rows: list[dict[str, Any]] = []
    for table_name, df in tables.items():
        row_count, col_count = df.shape
        total_cells = row_count * col_count
        missing_cells = int(df.isna().sum().sum())
        missing_pct = (
            round((missing_cells / total_cells) * 100.0, 2)
            if total_cells > 0
            else 0.0
        )
        dup_info = get_duplicate_summary(df)
        memory_mb = round(df.memory_usage(deep=False).sum() / (1024 * 1024), 2)
        rows.append(
            {
                "table_name": table_name,
                "row_count": int(row_count),
                "column_count": int(col_count),
                "missing_cells": missing_cells,
                "missing_pct": missing_pct,
                "duplicate_rows": dup_info["duplicate_count"],
                "duplicate_pct": dup_info["duplicate_pct"],
                "memory_mb": memory_mb,
            }
        )

    overview = pd.DataFrame(rows)
    if not overview.empty:
        overview = overview.sort_values("table_name").reset_index(drop=True)
    return overview


def _extract_unique_keys(df: pd.DataFrame, keys: tuple[str, ...]) -> pd.MultiIndex | pd.Index:
    """Extract unique non-null key tuples from a DataFrame."""
    key_df = df[list(keys)].dropna().drop_duplicates()
    if len(keys) == 1:
        return pd.Index(key_df[keys[0]])
    return pd.MultiIndex.from_frame(key_df)


def check_table_relationships(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Check referential key overlap across loaded OULAD tables.

    Args:
        tables: Dictionary of loaded OULAD DataFrames keyed by table name.

    Returns:
        DataFrame detailing match counts, orphan key counts, and status for
        each defined OULAD relationship.
    """
    rows: list[dict[str, Any]] = []
    for child_name, parent_name, join_keys in OULAD_RELATIONSHIPS:
        key_label = ", ".join(join_keys)
        if child_name not in tables or parent_name not in tables:
            missing_sides = [
                name for name in (child_name, parent_name) if name not in tables
            ]
            rows.append(
                {
                    "child_table": child_name,
                    "parent_table": parent_name,
                    "join_keys": key_label,
                    "status": f"Skipped (missing: {', '.join(missing_sides)})",
                    "child_unique_keys": 0,
                    "matched_keys": 0,
                    "unmatched_child_keys": 0,
                    "match_rate_pct": 0.0,
                }
            )
            continue

        child_df = tables[child_name]
        parent_df = tables[parent_name]
        missing_cols = [
            col
            for col in join_keys
            if col not in child_df.columns or col not in parent_df.columns
        ]
        if missing_cols:
            rows.append(
                {
                    "child_table": child_name,
                    "parent_table": parent_name,
                    "join_keys": key_label,
                    "status": f"Column Error (missing: {', '.join(missing_cols)})",
                    "child_unique_keys": 0,
                    "matched_keys": 0,
                    "unmatched_child_keys": 0,
                    "match_rate_pct": 0.0,
                }
            )
            continue

        child_keys = _extract_unique_keys(child_df, join_keys)
        parent_keys = _extract_unique_keys(parent_df, join_keys)
        total_child = len(child_keys)
        matched_count = int(child_keys.isin(parent_keys).sum()) if total_child > 0 else 0
        unmatched_count = int(total_child - matched_count)
        match_rate = (
            round((matched_count / total_child) * 100.0, 2)
            if total_child > 0
            else 0.0
        )
        status = "Valid" if unmatched_count == 0 else "Orphan Keys Found"

        rows.append(
            {
                "child_table": child_name,
                "parent_table": parent_name,
                "join_keys": key_label,
                "status": status,
                "child_unique_keys": int(total_child),
                "matched_keys": matched_count,
                "unmatched_child_keys": unmatched_count,
                "match_rate_pct": match_rate,
            }
        )

    return pd.DataFrame(rows)
