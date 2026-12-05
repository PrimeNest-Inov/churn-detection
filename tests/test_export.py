import joblib
import numpy as np
import pandas as pd
from churn_ml.export import build_pipeline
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
