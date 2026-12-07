"""Preprocessing, leakage guards, temporal splitting, and dataset persistence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import APP_CONFIG
from src.data_loader import load_all_oulad_tables
from src.feature_engineering import (
    ALL_MODEL_FEATURES,
    CATEGORICAL_FEATURES,
    DEFAULT_CUTOFF_DAY,
    IDENTIFIER_COLUMNS,
    LEAKAGE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_CLASSES,
    TARGET_COLUMN,
    build_feature_dataset,
)

DEFAULT_TEST_PRESENTATIONS: tuple[str, ...] = ("2014J",)
TARGET_TO_ID: dict[str, int] = {label: idx for idx, label in enumerate(TARGET_CLASSES)}
ID_TO_TARGET: dict[int, str] = {idx: label for idx, label in enumerate(TARGET_CLASSES)}


@dataclass
class PreprocessedDataset:
    """Container holding split features, targets, fitted preprocessor, and metadata."""

    X_train_raw: pd.DataFrame
    X_test_raw: pd.DataFrame
    X_train_processed: pd.DataFrame
    X_test_processed: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    y_train_encoded: np.ndarray
    y_test_encoded: np.ndarray
    preprocessor: ColumnTransformer
    feature_names_out: list[str]
    metadata: dict[str, Any]


def assert_no_leakage_columns(feature_df: pd.DataFrame) -> None:
    """Verify that no identifiers or target-leakage fields exist in model features."""
    forbidden = set(IDENTIFIER_COLUMNS) | set(LEAKAGE_COLUMNS)
    present_forbidden = sorted(forbidden.intersection(feature_df.columns))
    if present_forbidden:
        raise ValueError(
            "Data leakage / identifier columns detected in model inputs: "
            f"{', '.join(present_forbidden)}"
        )


def encode_target(y: pd.Series) -> np.ndarray:
    """Encode ``final_result`` labels into deterministic integer IDs."""
    unknown = set(y.dropna().unique()) - set(TARGET_TO_ID.keys())
    if unknown:
        raise ValueError(f"Unexpected target labels encountered: {sorted(unknown)}")
    return y.map(TARGET_TO_ID).to_numpy(dtype=int)


def decode_target(encoded: Sequence[int] | np.ndarray) -> list[str]:
    """Decode integer target IDs back into ``final_result`` category strings."""
    return [ID_TO_TARGET[int(val)] for val in encoded]


def temporal_train_test_split(
    feature_df: pd.DataFrame,
    test_presentations: Sequence[str] = DEFAULT_TEST_PRESENTATIONS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split engineered dataset chronologically by presentation cohort.

    Training cohorts precede the held-out test presentation(s), preventing
    future cohort outcomes or distributions from leaking into training.
    ``code_presentation`` is used exclusively for splitting and removed from X.
    """
    if "code_presentation" not in feature_df.columns:
        raise ValueError("feature_df must include 'code_presentation' for temporal splitting.")
    if TARGET_COLUMN not in feature_df.columns:
        raise ValueError(f"feature_df must include target column '{TARGET_COLUMN}'.")

    test_set = set(test_presentations)
    is_test = feature_df["code_presentation"].isin(test_set)

    train_slice = feature_df.loc[~is_test].copy()
    test_slice = feature_df.loc[is_test].copy()

    if train_slice.empty or test_slice.empty:
        raise ValueError(
            f"Temporal split produced an empty partition "
            f"(train={len(train_slice)}, test={len(test_slice)}) "
            f"for test_presentations={sorted(test_set)}."
        )

    feature_cols = list(ALL_MODEL_FEATURES)
    X_train = train_slice[feature_cols].reset_index(drop=True)
    X_test = test_slice[feature_cols].reset_index(drop=True)
    y_train = train_slice[TARGET_COLUMN].reset_index(drop=True)
    y_test = test_slice[TARGET_COLUMN].reset_index(drop=True)

    assert_no_leakage_columns(X_train)
    assert_no_leakage_columns(X_test)
    return X_train, X_test, y_train, y_test


def build_preprocessor(
    numeric_features: Sequence[str] = NUMERIC_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for missing values, encoding, and scaling."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, list(numeric_features)),
            ("cat", categorical_pipeline, list(categorical_features)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def fit_and_transform_splits(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    preprocessor: ColumnTransformer | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, ColumnTransformer, list[str]]:
    """Fit preprocessing strictly on X_train and transform both X_train and X_test."""
    assert_no_leakage_columns(X_train)
    assert_no_leakage_columns(X_test)

    transformer = preprocessor or build_preprocessor()
    X_train_arr = transformer.fit_transform(X_train)
    X_test_arr = transformer.transform(X_test)

    feature_names = [str(name) for name in transformer.get_feature_names_out()]
    X_train_df = pd.DataFrame(X_train_arr, columns=feature_names, index=X_train.index)
    X_test_df = pd.DataFrame(X_test_arr, columns=feature_names, index=X_test.index)
    return X_train_df, X_test_df, transformer, feature_names


def save_processed_datasets(
    dataset: PreprocessedDataset,
    output_dir: Path | str = APP_CONFIG.paths.processed_data_dir,
) -> dict[str, Path]:
    """Persist engineered and preprocessed train/test splits and metadata to disk."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "train_features": out_dir / "train_features.csv",
        "test_features": out_dir / "test_features.csv",
        "X_train_preprocessed": out_dir / "X_train_preprocessed.csv",
        "X_test_preprocessed": out_dir / "X_test_preprocessed.csv",
        "y_train": out_dir / "y_train.csv",
        "y_test": out_dir / "y_test.csv",
        "preprocessor": out_dir / "preprocessor.joblib",
        "metadata": out_dir / "preprocessing_metadata.json",
    }

    train_raw_with_target = dataset.X_train_raw.copy()
    train_raw_with_target[TARGET_COLUMN] = dataset.y_train
    train_raw_with_target.to_csv(paths["train_features"], index=False)

    test_raw_with_target = dataset.X_test_raw.copy()
    test_raw_with_target[TARGET_COLUMN] = dataset.y_test
    test_raw_with_target.to_csv(paths["test_features"], index=False)

    dataset.X_train_processed.to_csv(paths["X_train_preprocessed"], index=False)
    dataset.X_test_processed.to_csv(paths["X_test_preprocessed"], index=False)

    pd.DataFrame(
        {TARGET_COLUMN: dataset.y_train, "target_id": dataset.y_train_encoded}
    ).to_csv(paths["y_train"], index=False)
    pd.DataFrame(
        {TARGET_COLUMN: dataset.y_test, "target_id": dataset.y_test_encoded}
    ).to_csv(paths["y_test"], index=False)

    joblib.dump(dataset.preprocessor, paths["preprocessor"])
    paths["metadata"].write_text(
        json.dumps(dataset.metadata, indent=2), encoding="utf-8"
    )
    return paths


def run_preprocessing_pipeline(
    tables: dict[str, pd.DataFrame] | None = None,
    raw_data_dir: Path | str = APP_CONFIG.paths.raw_data_dir,
    processed_data_dir: Path | str = APP_CONFIG.paths.processed_data_dir,
    cutoff_day: int = DEFAULT_CUTOFF_DAY,
    test_presentations: Sequence[str] = DEFAULT_TEST_PRESENTATIONS,
    save_outputs: bool = True,
) -> tuple[PreprocessedDataset, dict[str, Path]]:
    """Execute end-to-end feature engineering, temporal split, and preprocessing."""
    if tables is None:
        load_res = load_all_oulad_tables(data_dir=raw_data_dir)
        if load_res.errors:
            raise FileNotFoundError(
                f"Cannot run preprocessing due to dataset errors: {load_res.errors}"
            )
        tables = load_res.tables

    feature_df = build_feature_dataset(tables, cutoff_day=cutoff_day)
    X_train, X_test, y_train, y_test = temporal_train_test_split(
        feature_df, test_presentations=test_presentations
    )
    X_train_proc, X_test_proc, preprocessor, feature_names = fit_and_transform_splits(
        X_train, X_test
    )
    y_train_enc = encode_target(y_train)
    y_test_enc = encode_target(y_test)

    train_presentations = sorted(
        set(feature_df["code_presentation"].unique()) - set(test_presentations)
    )
    metadata: dict[str, Any] = {
        "cutoff_day": cutoff_day,
        "split_strategy": "Temporal cohort split by code_presentation",
        "train_presentations": train_presentations,
        "test_presentations": list(test_presentations),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "raw_feature_count": int(X_train.shape[1]),
        "preprocessed_feature_count": int(X_train_proc.shape[1]),
        "target_mapping": TARGET_TO_ID,
        "excluded_identifiers": list(IDENTIFIER_COLUMNS),
        "excluded_leakage_columns": list(LEAKAGE_COLUMNS),
        "train_class_distribution": y_train.value_counts().to_dict(),
        "test_class_distribution": y_test.value_counts().to_dict(),
    }

    dataset = PreprocessedDataset(
        X_train_raw=X_train,
        X_test_raw=X_test,
        X_train_processed=X_train_proc,
        X_test_processed=X_test_proc,
        y_train=y_train,
        y_test=y_test,
        y_train_encoded=y_train_enc,
        y_test_encoded=y_test_enc,
        preprocessor=preprocessor,
        feature_names_out=feature_names,
        metadata=metadata,
    )

    saved_paths: dict[str, Path] = {}
    if save_outputs:
        saved_paths = save_processed_datasets(dataset, output_dir=processed_data_dir)
    return dataset, saved_paths
