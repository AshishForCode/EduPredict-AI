"""Security, reliability, upload validation, and artifact integrity tests."""

from pathlib import Path

import joblib
import pandas as pd
import pytest

from pages.predictions import validate_uploaded_csv
from src.predict import (
    InputValidationError,
    ModelArtifactError,
    load_prediction_artifacts,
    sanitize_dataframe_for_csv_export,
)


def test_csv_upload_validation_limits_and_safety() -> None:
    """Verify extension, size, row limit, empty, and UTF-8 CSV upload guards."""
    with pytest.raises(InputValidationError, match="Only .csv files"):
        validate_uploaded_csv("payload.exe", b"a,b\n1,2\n")

    with pytest.raises(InputValidationError, match="empty"):
        validate_uploaded_csv("empty.csv", b"")

    with pytest.raises(InputValidationError, match="maximum allowed size"):
        validate_uploaded_csv(
            "large.csv", b"x" * 2048, max_size_mb=0.001
        )

    with pytest.raises(InputValidationError, match="UTF-8"):
        validate_uploaded_csv("bad_encoding.csv", b"\xff\xfe\x00\x00")

    with pytest.raises(InputValidationError, match="zero data rows"):
        validate_uploaded_csv("headers_only.csv", b"col1,col2\n")

    with pytest.raises(InputValidationError, match="exceeding the batch limit"):
        validate_uploaded_csv(
            "too_many_rows.csv",
            b"col1\n1\n2\n3\n4\n",
            max_rows=2,
        )

    ok_df = validate_uploaded_csv("valid.csv", b"col1,col2\n1,2\n")
    assert len(ok_df) == 1


def test_csv_formula_injection_sanitization() -> None:
    """Verify dangerous formula prefixes are neutralized while numeric negatives stay numeric."""
    df = pd.DataFrame(
        {
            "text_col": ["=CMD|' /C calc'!A0", "+SUM(A1)", "@evil", "-cmd", "normal", "-12.5"],
            "num_col": [-30.0, 42.5, 0.0, 1.0, 2.0, -5.0],
        }
    )
    safe = sanitize_dataframe_for_csv_export(df)
    assert safe.loc[0, "text_col"] == "'=CMD|' /C calc'!A0"
    assert safe.loc[1, "text_col"] == "'+SUM(A1)"
    assert safe.loc[2, "text_col"] == "'@evil"
    assert safe.loc[3, "text_col"] == "'-cmd"
    assert safe.loc[4, "text_col"] == "normal"
    assert safe.loc[5, "text_col"] == "-12.5"
    assert safe.loc[0, "num_col"] == -30.0


def test_corrupted_and_invalid_model_artifact_handling(tmp_path: Path) -> None:
    """Verify ModelArtifactError is raised on corrupted or non-estimator joblib files."""
    corrupt_model = tmp_path / "corrupt_model.joblib"
    corrupt_model.write_bytes(b"not-a-valid-joblib-pickle")

    valid_prep = tmp_path / "valid_prep.joblib"
    joblib.dump({"not": "a_transformer"}, valid_prep)

    with pytest.raises(ModelArtifactError, match="corrupted or unreadable"):
        load_prediction_artifacts(model_path=corrupt_model, preprocessor_path=valid_prep)

    invalid_model = tmp_path / "invalid_model.joblib"
    joblib.dump({"not": "a_classifier"}, invalid_model)

    with pytest.raises(ModelArtifactError, match="valid scikit-learn transformer"):
        load_prediction_artifacts(model_path=invalid_model, preprocessor_path=valid_prep)
