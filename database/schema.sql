-- EduPredict AI SQLite Database Schema
-- Stores anonymized prediction history, model registry, and dataset registry.
-- PII and sensitive student demographic attributes are excluded by design.

CREATE TABLE IF NOT EXISTS prediction_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_timestamp TEXT NOT NULL,
    input_features TEXT NOT NULL,
    predicted_outcome TEXT NOT NULL,
    risk_category TEXT NOT NULL,
    class_probabilities TEXT NOT NULL,
    model_version TEXT NOT NULL,
    source_mode TEXT NOT NULL DEFAULT 'single',
    code_module TEXT,
    unfavorable_probability REAL NOT NULL DEFAULT 0.0,
    confidence_score REAL NOT NULL DEFAULT 0.0,
    uncertainty_level TEXT NOT NULL DEFAULT 'Unknown'
);

CREATE INDEX IF NOT EXISTS idx_prediction_history_timestamp
    ON prediction_history (prediction_timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_prediction_history_risk
    ON prediction_history (risk_category);

CREATE INDEX IF NOT EXISTS idx_prediction_history_outcome
    ON prediction_history (predicted_outcome);

CREATE TABLE IF NOT EXISTS model_registry (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    training_date TEXT NOT NULL,
    evaluation_metrics TEXT NOT NULL,
    selected_status TEXT NOT NULL DEFAULT 'candidate',
    UNIQUE (model_name, model_version)
);

CREATE TABLE IF NOT EXISTS dataset_registry (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_name TEXT NOT NULL,
    dataset_version TEXT NOT NULL,
    upload_date TEXT NOT NULL,
    record_count INTEGER NOT NULL,
    UNIQUE (dataset_name, dataset_version)
);
