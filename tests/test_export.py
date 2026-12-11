import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from churn_ml.export import build_pipeline, compute_file_sha256, export_model
from churn_ml.features import FEATURE_COLUMNS
from churn_ml.predictor import ChurnPredictor


def _make_synthetic_data(n_rows: int = 120):
    rng = np.random.default_rng(42)
    x = pd.DataFrame(
        {
            "active_days": rng.integers(0, 30, size=n_rows).astype(float),
            "total_secs_sum": rng.uniform(0, 50000, size=n_rows),
            "total_secs_mean": rng.uniform(0, 50000, size=n_rows),
            "total_unique_songs": rng.integers(0, 200, size=n_rows).astype(float),
            "num_25_sum": rng.integers(0, 50, size=n_rows).astype(float),
            "num_100_sum": rng.integers(0, 150, size=n_rows).astype(float),
            "days_since_last_active": rng.integers(0, 32, size=n_rows).astype(float),
            "skip_ratio": rng.uniform(0, 1, size=n_rows),
            "completion_ratio": rng.uniform(0, 1, size=n_rows),
            "is_ghost": rng.integers(0, 2, size=n_rows),
            "cancel_count": rng.integers(0, 3, size=n_rows).astype(float),
            "avg_discount": rng.uniform(0, 50, size=n_rows),
            "num_transactions": rng.integers(0, 5, size=n_rows).astype(float),
            "last_auto_renew": rng.integers(0, 2, size=n_rows),
            "days_to_expire": rng.uniform(-10, 60, size=n_rows),
            "no_transactions": rng.integers(0, 2, size=n_rows),
        }
    )[FEATURE_COLUMNS]

    x.loc[0, "days_to_expire"] = np.nan
    y = pd.Series(rng.integers(0, 2, size=n_rows))

    return x, y


def test_build_pipeline_fit_and_predict():
    x, y = _make_synthetic_data()
    pipeline = build_pipeline()
    pipeline.fit(x, y)

    probs = pipeline.predict_proba(x)[:, 1]
    assert len(probs) == len(x)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_churn_predictor_joblib_round_trip(tmp_path):
    x, y = _make_synthetic_data()
    pipeline = build_pipeline()
    pipeline.fit(x, y)

    metadata = {"threshold": 0.5, "feature_names": FEATURE_COLUMNS}

    predictor = ChurnPredictor(
        pipeline=pipeline,
        threshold=0.5,
        feature_names=FEATURE_COLUMNS,
        metadata=metadata,
    )

    model_path = tmp_path / "churn_model.joblib"
    joblib.dump(predictor, model_path)
    loaded = joblib.load(model_path)

    assert isinstance(loaded, ChurnPredictor)
    assert loaded.__class__.__module__ == "churn_ml.predictor"
    assert loaded.metadata == metadata
    assert np.allclose(loaded.predict_proba(x), predictor.predict_proba(x))
    assert np.array_equal(loaded.predict(x), predictor.predict(x))


def test_compute_file_sha256(tmp_path):
    target = tmp_path / "sample.bin"
    payload = b"churn-model-bytes"
    target.write_bytes(payload)

    assert compute_file_sha256(target) == hashlib.sha256(payload).hexdigest()


def test_export_model_writes_model_sha256_to_metadata(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    n_users = 240
    users = [f"u_{i}" for i in range(n_users)]
    labels = [1] * 120 + [0] * (n_users - 120)
    rng.shuffle(labels)

    data_dir = tmp_path / "data"
    (data_dir / "processed").mkdir(parents=True)
    pd.DataFrame({"msno": users, "is_churn": labels}).to_csv(
        data_dir / "train_v2.csv", index=False
    )

    log_rows = []
    trans_rows = []

    for msno, y_val in zip(users, labels, strict=True):
        n_days = 2 if y_val == 1 else 15
        for d in range(n_days):
            log_rows.append(
                {
                    "msno": msno,
                    "date": 20170301 + d,
                    "total_secs": 100.0 if y_val == 1 else 3000.0,
                    "num_unq": 2 if y_val == 1 else 25,
                    "num_25": 10 if y_val == 1 else 1,
                    "num_100": 1 if y_val == 1 else 20,
                }
            )
        trans_rows.append(
            {
                "msno": msno,
                "transaction_date": 20170310,
                "membership_expire_date": 20170410,
                "plan_list_price": 149,
                "actual_amount_paid": 149,
                "is_cancel": 1 if y_val == 1 else 0,
                "is_auto_renew": 0 if y_val == 1 else 1,
            }
        )

    pd.DataFrame(log_rows).to_csv(
        data_dir / "processed" / "sampled_logs.csv", index=False
    )
    pd.DataFrame(trans_rows).to_csv(data_dir / "transactions_v2.csv", index=False)
    monkeypatch.setattr("churn_ml.export.TARGET_PRECISION", 0.6)
    artifacts_dir = tmp_path / "artifacts"
    metadata = export_model(
        data_dir=data_dir, artifacts_dir=artifacts_dir, sample_size=None
    )

    model_path = artifacts_dir / "churn_model.joblib"
    meta_path = artifacts_dir / "metadata.json"
    assert model_path.exists()
    assert meta_path.exists()

    saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    expected_sha = compute_file_sha256(model_path)
    assert metadata["model_sha256"] == expected_sha
    assert saved_meta["model_sha256"] == expected_sha
    assert len(saved_meta["model_sha256"]) == 64
