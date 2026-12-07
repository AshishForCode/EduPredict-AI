"""Unit and integration tests for SQLite database operations and app wiring."""

import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

import app
from config import APP_CONFIG
from database.db import (
    DatabaseError,
    clear_prediction_logs,
    delete_prediction_by_id,
    get_dataset_registry,
    get_model_registry,
    get_prediction_history,
    get_prediction_log_count,
    init_db,
    register_dataset,
    register_model,
    sanitize_input_features_for_storage,
    save_prediction,
    sync_registries_from_artifacts,
)
from src.predict import EduPredictEngine


def test_sqlite_prediction_history_crud_and_privacy(tmp_path: Path) -> None:
    """Verify auto DB init, PII stripping, parameterized filters, and deletes."""
    db_file = tmp_path / "nested" / "edupredict_test.db"
    init_db(db_path=db_file)
    assert db_file.is_file()
    assert get_prediction_log_count(db_path=db_file) == 0

    # Verify table names exist
    with sqlite3.connect(db_file) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
    assert {"prediction_history", "model_registry", "dataset_registry"}.issubset(tables)

    engine = EduPredictEngine()
    test_df = pd.read_csv(APP_CONFIG.paths.processed_data_dir / "test_features.csv")
    row_1 = test_df.iloc[0].drop("final_result").to_dict()
    row_2 = test_df.iloc[10].drop("final_result").to_dict()

    # Inject sensitive/ID keys to verify sanitization strips them
    row_1_with_sensitive = dict(row_1)
    row_1_with_sensitive["id_student"] = 999999
    row_1_with_sensitive["student_name"] = "Test Student"
    sanitized = sanitize_input_features_for_storage(row_1_with_sensitive)
    for forbidden in (
        "id_student",
        "student_name",
        "gender",
        "region",
        "imd_band",
        "age_band",
        "disability",
    ):
        assert forbidden not in sanitized

    pred_1 = engine.predict_one(row_1)
    pred_2 = engine.predict_one(row_2)

    id_1 = save_prediction(pred_1, row_1_with_sensitive, source_mode="single", db_path=db_file)
    id_2 = save_prediction(pred_2, row_2, source_mode="batch", db_path=db_file)
    assert id_1 == 1 and id_2 == 2
    assert get_prediction_log_count(db_path=db_file) == 2

    all_rows = get_prediction_history(limit=10, db_path=db_file)
    assert len(all_rows) == 2
    stored_inputs = json.loads(all_rows.iloc[1]["input_features"])
    assert "id_student" not in stored_inputs
    assert "gender" not in stored_inputs

    # Parameterized filter + SQL-injection safety check
    inj = get_prediction_history(
        risk_filter="' OR '1'='1", db_path=db_file
    )
    assert inj.empty

    filtered_risk = get_prediction_history(
        risk_filter=pred_1.risk_category, db_path=db_file
    )
    assert not filtered_risk.empty
    assert (filtered_risk["risk_category"] == pred_1.risk_category).all()

    # Single-record deletion
    assert delete_prediction_by_id(id_1, db_path=db_file) is True
    assert delete_prediction_by_id(9999, db_path=db_file) is False
    assert get_prediction_log_count(db_path=db_file) == 1

    # Full clear
    removed = clear_prediction_logs(db_path=db_file)
    assert removed == 1
    assert get_prediction_log_count(db_path=db_file) == 0


def test_model_and_dataset_registries_and_error_handling(tmp_path: Path) -> None:
    """Verify model_registry, dataset_registry, artifact sync, and DB error handling."""
    db_file = tmp_path / "registry.db"
    init_db(db_path=db_file)

    m_id = register_model(
        model_name="Random Forest",
        model_version="v1.0",
        training_date="2026-12-07T00:00:00Z",
        evaluation_metrics={"macro_f1": 0.5717},
        selected_status="selected",
        db_path=db_file,
    )
    assert m_id >= 1

    d_id = register_dataset(
        dataset_name="OULAD Test",
        dataset_version="2014J",
        upload_date="2026-12-07T00:00:00Z",
        record_count=11260,
        db_path=db_file,
    )
    assert d_id >= 1

    sync_registries_from_artifacts(db_path=db_file)
    models_df = get_model_registry(db_path=db_file)
    datasets_df = get_dataset_registry(db_path=db_file)
    assert "Random Forest" in set(models_df["model_name"])
    assert "Logistic Regression" in set(models_df["model_name"])
    assert "Gradient Boosting" in set(models_df["model_name"])
    assert len(datasets_df) >= 3

    with pytest.raises(FileNotFoundError):
        init_db(db_path=db_file, schema_path=tmp_path / "missing_schema.sql")

    bad_db = tmp_path / "corrupt.db"
    bad_db.write_text("not a valid sqlite database", encoding="utf-8")
    with pytest.raises(DatabaseError):
        init_db(db_path=bad_db)


def test_navigation_wiring_matches_config() -> None:
    """Verify app.PAGE_RENDERERS implements every configured sidebar route."""
    assert set(app.PAGE_RENDERERS.keys()) == set(APP_CONFIG.navigation_pages)
    for page_name, fn in app.PAGE_RENDERERS.items():
        assert callable(fn), f"Page '{page_name}' renderer is not callable."
