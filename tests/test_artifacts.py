import json

import joblib
import lightgbm
import numpy as np
import pandas as pd
import pytest
import sklearn
from churn_ml.artifacts import load_verified_artifact
from churn_ml.export import build_pipeline, compute_file_sha256
from churn_ml.features import FEATURE_COLUMNS
from churn_ml.predictor import ChurnPredictor


def _make_synthetic_data(n_rows: int = 60):
    rng = np.random.default_rng(42)
    x = pd.DataFrame({col: rng.uniform(0, 10, size=n_rows) for col in FEATURE_COLUMNS})[
        FEATURE_COLUMNS
    ]
    x["is_ghost"] = rng.integers(0, 2, size=n_rows)
    x["no_transactions"] = rng.integers(0, 2, size=n_rows)
    x["last_auto_renew"] = rng.integers(0, 2, size=n_rows)
    x.loc[0, "days_to_expire"] = np.nan
    y = pd.Series(rng.integers(0, 2, size=n_rows))
    return x, y


def _write_valid_artifacts(tmp_path):
    x, y = _make_synthetic_data()
    pipeline = build_pipeline()
    pipeline.fit(x, y)

    predictor = ChurnPredictor(
        pipeline=pipeline,
        threshold=0.6135,
        feature_names=FEATURE_COLUMNS,
    )

    model_path = tmp_path / "churn_model.joblib"
    joblib.dump(predictor, model_path)

    metadata = {
        "threshold": 0.6135,
        "feature_names": list(FEATURE_COLUMNS),
        "sklearn_version": sklearn.__version__,
        "lightgbm_version": lightgbm.__version__,
        "model_sha256": compute_file_sha256(model_path),
    }
    (tmp_path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    return metadata


def test_load_verified_artifact_success(tmp_path):
    expected_meta = _write_valid_artifacts(tmp_path)
    predictor, metadata = load_verified_artifact(tmp_path)

    assert isinstance(predictor, ChurnPredictor)
    assert metadata["model_sha256"] == expected_meta["model_sha256"]


def test_load_verified_artifact_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_verified_artifact(tmp_path)


def test_load_verified_artifact_sha_mismatch_blocks_unpickle(tmp_path, monkeypatch):
    _write_valid_artifacts(tmp_path)
    (tmp_path / "churn_model.joblib").write_bytes(b"tampered-bytes")

    called = False

    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("joblib.load must not be called on SHA mismatch")

    monkeypatch.setattr("churn_ml.artifacts.joblib.load", fail_if_called)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_verified_artifact(tmp_path)
    assert called is False


def test_load_verified_artifact_version_mismatch(tmp_path, monkeypatch):
    _write_valid_artifacts(tmp_path)
    meta_path = tmp_path / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["sklearn_version"] = "0.0.0"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    monkeypatch.setattr(
        "churn_ml.artifacts.joblib.load",
        lambda *a, **kw: pytest.fail(
            "joblib.load must not be called on version mismatch"
        ),
    )

    with pytest.raises(ValueError, match="scikit-learn version mismatch"):
        load_verified_artifact(tmp_path)


def test_load_verified_artifact_schema_mismatch(tmp_path, monkeypatch):
    _write_valid_artifacts(tmp_path)
    meta_path = tmp_path / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["feature_names"] = ["wrong_col"]
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    monkeypatch.setattr(
        "churn_ml.artifacts.joblib.load",
        lambda *a, **kw: pytest.fail(
            "joblib.load must not be called on schema mismatch"
        ),
    )

    with pytest.raises(ValueError, match="Feature schema mismatch"):
        load_verified_artifact(tmp_path)
