import json
import os
from datetime import date
from pathlib import Path

import joblib
import lightgbm
import numpy as np
import pandas as pd
import pytest
import sklearn
from alembic import command
from alembic.config import Config
from churn_db.models import ChurnPrediction, Customer, ScoringRun
from churn_db.session import make_engine, make_session_factory
from churn_ml.export import build_pipeline, compute_file_sha256
from churn_ml.features import FEATURE_COLUMNS
from churn_ml.predictor import ChurnPredictor
from churn_ml.score import (
    _to_json_value,
    compute_top_reasons,
    generate_synthetic_contact,
    map_risk_tier,
    run_scoring,
)
from sqlalchemy import func, select, text

DB_DIR = Path(__file__).resolve().parents[1] / "packages" / "db"

requires_postgres = pytest.mark.skipif(
    not os.environ.get("DATABASE_URL"),
    reason="DATABASE_URL not set (requires running PostgreSQL)",
)


@pytest.fixture
def pg_session_factory():
    cfg = Config(str(DB_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(DB_DIR / "alembic"))
    command.upgrade(cfg, "head")

    engine = make_engine()
    session_factory = make_session_factory(engine)
    with session_factory() as session:
        session.execute(
            text(
                "TRUNCATE TABLE churn_predictions, scoring_runs, customers "
                "RESTART IDENTITY CASCADE"
            )
        )
        session.commit()

    try:
        yield session_factory
    finally:
        engine.dispose()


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


def _write_valid_artifacts(artifacts_dir: Path) -> dict:
    x, y = _make_synthetic_data()
    pipeline = build_pipeline()
    pipeline.fit(x, y)

    predictor = ChurnPredictor(
        pipeline=pipeline,
        threshold=0.6135,
        feature_names=FEATURE_COLUMNS,
    )
    model_path = artifacts_dir / "churn_model.joblib"
    joblib.dump(predictor, model_path)

    metadata = {
        "threshold": 0.6135,
        "feature_names": list(FEATURE_COLUMNS),
        "sklearn_version": sklearn.__version__,
        "lightgbm_version": lightgbm.__version__,
        "model_sha256": compute_file_sha256(model_path),
    }
    (artifacts_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return metadata


def _write_tiny_csvs(data_dir: Path, n_users: int = 5) -> list[str]:
    (data_dir / "processed").mkdir(parents=True, exist_ok=True)
    users = [f"user_{i}" for i in range(n_users)]
    pd.DataFrame({"msno": users, "is_churn": [0] * n_users}).to_csv(
        data_dir / "train_v2.csv", index=False
    )

    log_rows = [
        {
            "msno": msno,
            "date": 20170315,
            "total_secs": 1200.0,
            "num_unq": 10,
            "num_25": 2,
            "num_100": 8,
        }
        for msno in users[:-1]  # last user is a ghost user
    ]
    pd.DataFrame(log_rows).to_csv(
        data_dir / "processed" / "sampled_logs.csv", index=False
    )

    trans_rows = [
        {
            "msno": msno,
            "transaction_date": 20170310,
            "membership_expire_date": 20170410,
            "plan_list_price": 149,
            "actual_amount_paid": 149,
            "is_cancel": 0,
            "is_auto_renew": 1,
        }
        for msno in users[:-1]  # last user has no transactions (days_to_expire=NaN)
    ]
    pd.DataFrame(trans_rows).to_csv(data_dir / "transactions_v2.csv", index=False)
    return users


def test_generate_synthetic_contact_is_deterministic():
    c1 = generate_synthetic_contact("abc_123")
    c2 = generate_synthetic_contact("abc_123")
    c3 = generate_synthetic_contact("xyz_999")

    assert c1 == c2
    assert c1["msno"] == "abc_123"
    assert "@" in c1["email"]
    assert c1 != c3


def test_map_risk_tier_cutoffs_and_guard():
    assert map_risk_tier(0.6135, 0.6135) == "high"
    assert map_risk_tier(0.90, 0.6135) == "high"
    assert map_risk_tier(0.35, 0.6135) == "medium"
    assert map_risk_tier(0.50, 0.6135) == "medium"
    assert map_risk_tier(0.3499, 0.6135) == "low"

    with pytest.raises(ValueError):
        map_risk_tier(0.5, 0.30)


def test_compute_top_reasons_strips_prefixes_and_preserves_nan():
    x, y = _make_synthetic_data()
    pipeline = build_pipeline()
    pipeline.fit(x, y)
    predictor = ChurnPredictor(
        pipeline=pipeline, threshold=0.6135, feature_names=FEATURE_COLUMNS
    )

    sample = x.head(5).copy()
    reasons_batch = compute_top_reasons(predictor, sample, top_k=3)

    assert len(reasons_batch) == 5
    for reasons in reasons_batch:
        assert len(reasons) == 3
        impacts = [abs(r["impact"]) for r in reasons]
        assert impacts == sorted(impacts, reverse=True)
        for r in reasons:
            assert "__" not in r["feature"]
            assert r["feature"] in FEATURE_COLUMNS

    all_row0_reasons = compute_top_reasons(
        predictor, sample.iloc[[0]], top_k=len(FEATURE_COLUMNS)
    )[0]
    days_to_expire_entry = next(
        r for r in all_row0_reasons if r["feature"] == "days_to_expire"
    )
    assert days_to_expire_entry["value"] is None

    assert _to_json_value(np.nan) is None
    assert _to_json_value(np.inf) is None
    assert _to_json_value(-np.inf) is None


@requires_postgres
def test_run_scoring_end_to_end_and_append_only_runs(tmp_path, pg_session_factory):
    data_dir = tmp_path / "data"
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    _write_tiny_csvs(data_dir, n_users=5)
    _write_valid_artifacts(artifacts_dir)

    run_id_1 = run_scoring(
        ref_date="2017-03-31",
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
        session_factory=pg_session_factory,
        batch_size=2,
    )
    run_id_2 = run_scoring(
        ref_date="2017-03-31",
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
        session_factory=pg_session_factory,
        batch_size=2,
    )

    assert run_id_2 > run_id_1
    with pg_session_factory() as session:
        runs = session.scalars(select(ScoringRun).order_by(ScoringRun.id)).all()
        assert len(runs) == 2
        assert all(r.status == "success" and r.total_scored == 5 for r in runs)

        customer_count = session.scalar(select(func.count()).select_from(Customer))
        pred_count = session.scalar(select(func.count()).select_from(ChurnPrediction))
        assert customer_count == 5
        assert pred_count == 10

        sample_pred = session.scalars(
            select(ChurnPrediction).where(ChurnPrediction.run_id == run_id_1)
        ).first()
        assert len(sample_pred.top_reasons) == 3


@requires_postgres
def test_run_scoring_failure_rolls_back_predictions_and_marks_failed(
    tmp_path, pg_session_factory, monkeypatch
):
    data_dir = tmp_path / "data"
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    _write_tiny_csvs(data_dir, n_users=4)
    _write_valid_artifacts(artifacts_dir)

    def boom(*args, **kwargs):
        raise RuntimeError("simulated DB failure")

    monkeypatch.setattr("churn_ml.score._upsert_predictions", boom)

    with pytest.raises(RuntimeError, match="simulated DB failure"):
        run_scoring(
            ref_date="2017-03-31",
            data_dir=data_dir,
            artifacts_dir=artifacts_dir,
            session_factory=pg_session_factory,
        )

    with pg_session_factory() as session:
        run = session.scalars(select(ScoringRun)).one()
        assert run.status == "failed"
        assert "simulated DB failure" in (run.error_message or "")
        assert session.scalar(select(func.count()).select_from(ChurnPrediction)) == 0
        assert session.scalar(select(func.count()).select_from(Customer)) == 0


@requires_postgres
def test_run_scoring_overlap_does_not_overwrite_running_job(
    tmp_path, pg_session_factory
):
    data_dir = tmp_path / "data"
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    _write_tiny_csvs(data_dir, n_users=3)
    meta = _write_valid_artifacts(artifacts_dir)

    with pg_session_factory() as session:
        existing = ScoringRun(
            run_date=date(2017, 3, 31),
            status="running",
            model_version=meta["model_sha256"][:12],
            threshold=float(meta["threshold"]),
        )
        session.add(existing)
        session.commit()
        existing_id = existing.id

    with pytest.raises(RuntimeError, match="already in 'running' state"):
        run_scoring(
            ref_date="2017-03-31",
            data_dir=data_dir,
            artifacts_dir=artifacts_dir,
            session_factory=pg_session_factory,
        )

    with pg_session_factory() as session:
        run = session.get(ScoringRun, existing_id)
        assert run.status == "running"
