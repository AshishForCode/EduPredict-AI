"""SQLite database integration for EduPredict AI.

Implements automatic database creation, table initialization, anonymized
prediction history persistence, model registry synchronization, dataset
registry tracking, parameterized filtering, deletion, and error handling.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from config import APP_CONFIG
from src.predict import PredictionResult

# Excluded from persisted prediction_history.input_features to protect privacy
# and prevent storing unnecessary sensitive demographic or identifier fields.
SENSITIVE_OR_IDENTIFIER_FIELDS: frozenset[str] = frozenset(
    {
        "id_student",
        "id_assessment",
        "id_site",
        "code_presentation",
        "student_name",
        "email",
        "phone",
        "dob",
        "ssn",
        "address",
        "gender",
        "region",
        "imd_band",
        "age_band",
        "disability",
        "final_result",
        "date_unregistration",
    }
)


class DatabaseError(RuntimeError):
    """Raised when a SQLite database operation fails."""


def sanitize_input_features_for_storage(
    input_features: dict[str, Any],
) -> dict[str, Any]:
    """Strip identifiers and sensitive demographic fields before persisting."""
    sanitized: dict[str, Any] = {}
    for key, value in input_features.items():
        if key in SENSITIVE_OR_IDENTIFIER_FIELDS:
            continue
        if pd.isna(value):
            sanitized[str(key)] = None
        elif hasattr(value, "item"):
            sanitized[str(key)] = value.item()
        else:
            sanitized[str(key)] = value
    return sanitized


def get_connection(
    db_path: Path | str = APP_CONFIG.paths.database_path,
) -> sqlite3.Connection:
    """Open a SQLite connection, creating parent directories if needed."""
    try:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to connect to SQLite database '{db_path}': {exc}") from exc


def init_db(
    db_path: Path | str = APP_CONFIG.paths.database_path,
    schema_path: Path | str = APP_CONFIG.paths.schema_path,
) -> None:
    """Create database automatically and initialize tables if they do not exist."""
    schema_file = Path(schema_path)
    if not schema_file.is_file():
        raise FileNotFoundError(f"Database schema file not found: '{schema_file}'.")

    sql = schema_file.read_text(encoding="utf-8")
    try:
        with get_connection(db_path) as conn:
            conn.executescript(sql)
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to initialize database schema: {exc}") from exc


def save_prediction(
    prediction: PredictionResult,
    input_features: dict[str, Any],
    source_mode: str = "single",
    model_version: str | None = None,
    db_path: Path | str = APP_CONFIG.paths.database_path,
) -> int:
    """Save a sanitized prediction record to prediction_history and return its ID."""
    init_db(db_path=db_path)
    timestamp = datetime.now(timezone.utc).isoformat()
    sanitized_inputs = sanitize_input_features_for_storage(input_features)
    resolved_version = model_version or (
        f"{prediction.model_name} (cutoff-d{prediction.cutoff_day or 90})"
    )

    try:
        with get_connection(db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO prediction_history (
                    prediction_timestamp,
                    input_features,
                    predicted_outcome,
                    risk_category,
                    class_probabilities,
                    model_version,
                    source_mode,
                    code_module,
                    unfavorable_probability,
                    confidence_score,
                    uncertainty_level
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp,
                    json.dumps(sanitized_inputs),
                    prediction.predicted_outcome,
                    prediction.risk_category,
                    json.dumps(prediction.class_probabilities),
                    resolved_version,
                    source_mode,
                    sanitized_inputs.get("code_module"),
                    float(prediction.unfavorable_probability),
                    float(prediction.confidence_score),
                    prediction.uncertainty_level,
                ),
            )
            conn.commit()
            return int(cursor.lastrowid or 0)
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to save prediction history: {exc}") from exc


# Backwards-compatible alias
log_prediction = save_prediction


def get_prediction_history(
    limit: int = 50,
    risk_filter: str | None = None,
    outcome_filter: str | None = None,
    course_filter: str | None = None,
    model_version_filter: str | None = None,
    db_path: Path | str = APP_CONFIG.paths.database_path,
) -> pd.DataFrame:
    """Retrieve and filter prediction_history records using parameterized SQL."""
    init_db(db_path=db_path)
    query = """
        SELECT
            id,
            prediction_timestamp,
            source_mode,
            code_module,
            predicted_outcome,
            risk_category,
            class_probabilities,
            unfavorable_probability,
            confidence_score,
            uncertainty_level,
            model_version,
            input_features
        FROM prediction_history
        WHERE 1 = 1
    """
    params: list[Any] = []
    if risk_filter and risk_filter != "All":
        query += " AND risk_category = ?"
        params.append(risk_filter)
    if outcome_filter and outcome_filter != "All":
        query += " AND predicted_outcome = ?"
        params.append(outcome_filter)
    if course_filter and course_filter != "All":
        query += " AND code_module = ?"
        params.append(course_filter)
    if model_version_filter and model_version_filter != "All":
        query += " AND model_version = ?"
        params.append(model_version_filter)

    query += " ORDER BY id DESC LIMIT ?"
    params.append(int(limit))

    try:
        with get_connection(db_path) as conn:
            df = pd.read_sql_query(query, conn, params=params)
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to query prediction history: {exc}") from exc

    if not df.empty:
        parsed_probs = df["class_probabilities"].apply(json.loads)
        df["prob_distinction"] = parsed_probs.apply(lambda p: float(p.get("Distinction", 0.0)))
        df["prob_pass"] = parsed_probs.apply(lambda p: float(p.get("Pass", 0.0)))
        df["prob_fail"] = parsed_probs.apply(lambda p: float(p.get("Fail", 0.0)))
        df["prob_withdrawn"] = parsed_probs.apply(lambda p: float(p.get("Withdrawn", 0.0)))

    return df


# Alias for UI compatibility
fetch_recent_predictions = get_prediction_history


def get_prediction_log_count(
    db_path: Path | str = APP_CONFIG.paths.database_path,
) -> int:
    """Return total record count in prediction_history."""
    init_db(db_path=db_path)
    try:
        with get_connection(db_path) as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM prediction_history").fetchone()
            return int(row["cnt"]) if row else 0
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to count prediction history: {exc}") from exc


def delete_prediction_by_id(
    record_id: int,
    db_path: Path | str = APP_CONFIG.paths.database_path,
) -> bool:
    """Delete a single prediction_history record by primary key ID."""
    init_db(db_path=db_path)
    try:
        with get_connection(db_path) as conn:
            cur = conn.execute(
                "DELETE FROM prediction_history WHERE id = ?",
                (int(record_id),),
            )
            conn.commit()
            return (cur.rowcount or 0) > 0
    except sqlite3.Error as exc:
        raise DatabaseError(
            f"Failed to delete prediction record {record_id}: {exc}"
        ) from exc


def clear_prediction_logs(
    db_path: Path | str = APP_CONFIG.paths.database_path,
) -> int:
    """Delete all records from prediction_history and return removed count."""
    init_db(db_path=db_path)
    try:
        with get_connection(db_path) as conn:
            cur = conn.execute("DELETE FROM prediction_history")
            conn.commit()
            return int(cur.rowcount or 0)
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to clear prediction history: {exc}") from exc


def register_model(
    model_name: str,
    model_version: str,
    training_date: str,
    evaluation_metrics: dict[str, Any],
    selected_status: str = "candidate",
    db_path: Path | str = APP_CONFIG.paths.database_path,
) -> int:
    """Insert or update a model entry in model_registry using parameterized SQL."""
    init_db(db_path=db_path)
    try:
        with get_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO model_registry (
                    model_name,
                    model_version,
                    training_date,
                    evaluation_metrics,
                    selected_status
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(model_name, model_version) DO UPDATE SET
                    training_date = excluded.training_date,
                    evaluation_metrics = excluded.evaluation_metrics,
                    selected_status = excluded.selected_status
                """,
                (
                    model_name,
                    model_version,
                    training_date,
                    json.dumps(evaluation_metrics),
                    selected_status,
                ),
            )
            row = conn.execute(
                "SELECT id FROM model_registry WHERE model_name = ? AND model_version = ?",
                (model_name, model_version),
            ).fetchone()
            conn.commit()
            return int(row["id"]) if row else 0
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to register model '{model_name}': {exc}") from exc


def get_model_registry(
    db_path: Path | str = APP_CONFIG.paths.database_path,
) -> pd.DataFrame:
    """Fetch all registered models from model_registry."""
    init_db(db_path=db_path)
    try:
        with get_connection(db_path) as conn:
            return pd.read_sql_query(
                """
                SELECT id, model_name, model_version, training_date, evaluation_metrics, selected_status
                FROM model_registry
                ORDER BY CASE WHEN selected_status = 'selected' THEN 0 ELSE 1 END, id DESC
                """,
                conn,
            )
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to fetch model_registry: {exc}") from exc


def register_dataset(
    dataset_name: str,
    dataset_version: str,
    upload_date: str,
    record_count: int,
    db_path: Path | str = APP_CONFIG.paths.database_path,
) -> int:
    """Insert or update a dataset entry in dataset_registry using parameterized SQL."""
    init_db(db_path=db_path)
    try:
        with get_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO dataset_registry (
                    dataset_name,
                    dataset_version,
                    upload_date,
                    record_count
                ) VALUES (?, ?, ?, ?)
                ON CONFLICT(dataset_name, dataset_version) DO UPDATE SET
                    upload_date = excluded.upload_date,
                    record_count = excluded.record_count
                """,
                (dataset_name, dataset_version, upload_date, int(record_count)),
            )
            row = conn.execute(
                "SELECT id FROM dataset_registry WHERE dataset_name = ? AND dataset_version = ?",
                (dataset_name, dataset_version),
            ).fetchone()
            conn.commit()
            return int(row["id"]) if row else 0
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to register dataset '{dataset_name}': {exc}") from exc


def get_dataset_registry(
    db_path: Path | str = APP_CONFIG.paths.database_path,
) -> pd.DataFrame:
    """Fetch all registered datasets from dataset_registry."""
    init_db(db_path=db_path)
    try:
        with get_connection(db_path) as conn:
            return pd.read_sql_query(
                """
                SELECT id, dataset_name, dataset_version, upload_date, record_count
                FROM dataset_registry
                ORDER BY id DESC
                """,
                conn,
            )
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to fetch dataset_registry: {exc}") from exc


def sync_registries_from_artifacts(
    db_path: Path | str = APP_CONFIG.paths.database_path,
    models_dir: Path | str = APP_CONFIG.paths.models_dir,
    reports_dir: Path | str = APP_CONFIG.paths.reports_dir,
    processed_dir: Path | str = APP_CONFIG.paths.processed_data_dir,
) -> None:
    """Synchronize model_registry and dataset_registry from actual saved artifacts."""
    init_db(db_path=db_path)
    meta_path = Path(models_dir) / "model_metadata.json"
    eval_path = Path(reports_dir) / "evaluation_results.json"
    prep_meta_path = Path(processed_dir) / "preprocessing_metadata.json"

    if meta_path.is_file() and eval_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        eval_res = json.loads(eval_path.read_text(encoding="utf-8"))
        trained_at = str(meta.get("trained_at_utc", datetime.now(timezone.utc).isoformat()))
        cutoff = meta.get("dataset_version", {}).get("cutoff_day", 90)
        best_name = eval_res.get("best_model", "")
        cv_map = eval_res.get("cross_validation", {})

        for item in eval_res.get("test_evaluations", []):
            m_name = str(item["model_name"])
            metrics_payload = {
                "accuracy": item.get("accuracy"),
                "balanced_accuracy": item.get("balanced_accuracy"),
                "macro_f1": item.get("macro_f1"),
                "weighted_f1": item.get("weighted_f1"),
                "test_samples": item.get("test_samples"),
                "cv": cv_map.get(m_name, {}),
            }
            register_model(
                model_name=m_name,
                model_version=f"cutoff-d{cutoff}-seed{meta.get('random_seed', 42)}",
                training_date=trained_at,
                evaluation_metrics=metrics_payload,
                selected_status="selected" if m_name == best_name else "candidate",
                db_path=db_path,
            )

    if prep_meta_path.is_file():
        prep_meta = json.loads(prep_meta_path.read_text(encoding="utf-8"))
        cutoff = prep_meta.get("cutoff_day", 90)
        timestamp = datetime.now(timezone.utc).isoformat()
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            train_sha = str(meta.get("dataset_version", {}).get("train_features_sha256", ""))[:12]
            test_sha = str(meta.get("dataset_version", {}).get("test_features_sha256", ""))[:12]
            timestamp = str(meta.get("trained_at_utc", timestamp))
        else:
            train_sha = "local"
            test_sha = "local"

        register_dataset(
            dataset_name="OULAD Processed Training Split (2013B-2014B)",
            dataset_version=f"cutoff-d{cutoff}-{train_sha}",
            upload_date=timestamp,
            record_count=int(prep_meta.get("train_rows", 0)),
            db_path=db_path,
        )
        register_dataset(
            dataset_name="OULAD Processed Holdout Test Split (2014J)",
            dataset_version=f"cutoff-d{cutoff}-{test_sha}",
            upload_date=timestamp,
            record_count=int(prep_meta.get("test_rows", 0)),
            db_path=db_path,
        )
