import os
from datetime import date
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from churn_db.models import ChurnPrediction, Customer, ScoringRun
from churn_db.session import make_engine, make_session_factory
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError

pytestmark = pytest.mark.skipif(
    not os.environ.get("DATABASE_URL"),
    reason="DATABASE_URL not set (requires running PostgreSQL)",
)

DB_DIR = Path(__file__).resolve().parents[1] / "packages" / "db"


def _alembic_config() -> Config:
    cfg = Config(str(DB_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(DB_DIR / "alembic"))
    return cfg


@pytest.fixture
def db_session():
    cfg = _alembic_config()
    command.upgrade(cfg, "head")
    engine = make_engine()
    SessionLocal = make_session_factory(engine)

    with SessionLocal() as session:
        session.execute(
            text(
                "TRUNCATE TABLE churn_predictions, scoring_runs, customers RESTART IDENTITY CASCADE"
            )
        )
        session.commit()
        yield session
    engine.dispose()


def test_alembic_upgrade_downgrade_round_trip():
    cfg = _alembic_config()
    engine = make_engine()
    try:
        command.upgrade(cfg, "head")
        command.downgrade(cfg, "base")
        tables_after_down = set(inspect(engine).get_table_names())
        assert {"customers", "scoring_runs", "churn_predictions"}.isdisjoint(
            tables_after_down
        )

        command.upgrade(cfg, "head")
        insp = inspect(engine)
        assert {"customers", "scoring_runs", "churn_predictions"}.issubset(
            set(insp.get_table_names())
        )
        sr_indexes = {idx["name"] for idx in insp.get_indexes("scoring_runs")}
        cp_indexes = {idx["name"] for idx in insp.get_indexes("churn_predictions")}
        assert {
            "uq_scoring_runs_running_date",
            "ix_scoring_runs_status_date_id",
        }.issubset(sr_indexes)
        assert "ix_churn_predictions_run_prob_high_risk" in cp_indexes
    finally:
        engine.dispose()


def test_scoring_runs_partial_unique_and_status_check(db_session):
    d1 = date(2026, 12, 9)
    run1 = ScoringRun(
        run_date=d1, status="running", model_version="v1", threshold=0.6135
    )
    db_session.add(run1)
    db_session.commit()

    # Second concurrent 'running' row on the same run_date must fail
    run2 = ScoringRun(
        run_date=d1, status="running", model_version="v1", threshold=0.6135
    )
    db_session.add(run2)

    with pytest.raises(IntegrityError):
        db_session.commit()

    db_session.rollback()

    # After finishing run1 as 'success', another 'running' row on d1 is allowed
    run1.status = "success"
    db_session.commit()
    db_session.add(
        ScoringRun(run_date=d1, status="running", model_version="v1", threshold=0.6135)
    )
    db_session.commit()

    # Multiple 'failed' rows on the same date are allowed
    d2 = date(2026, 12, 10)
    db_session.add_all(
        [
            ScoringRun(
                run_date=d2, status="failed", model_version="v1", threshold=0.6135
            ),
            ScoringRun(
                run_date=d2, status="failed", model_version="v1", threshold=0.6135
            ),
        ]
    )

    db_session.commit()

    # Invalid status must fail CHECK constraint
    db_session.add(
        ScoringRun(
            run_date=d2, status="completed", model_version="v1", threshold=0.6135
        )
    )

    with pytest.raises(IntegrityError):
        db_session.commit()

    db_session.rollback()

    # Out-of-range threshold and negative total_scored must fail CHECK constraints
    for bad_run in [
        ScoringRun(run_date=d2, status="failed", model_version="v1", threshold=1.5),
        ScoringRun(
            run_date=d2,
            status="failed",
            model_version="v1",
            threshold=0.5,
            total_scored=-1,
        ),
    ]:
        db_session.add(bad_run)
        with pytest.raises(IntegrityError):
            db_session.commit()
        db_session.rollback()


def test_churn_prediction_constraints_and_fks(db_session):
    customer = Customer(
        msno="u1", full_name="Ali", email="ali@example.com", phone="03001234567"
    )

    run = ScoringRun(
        run_date=date(2026, 12, 9),
        status="success",
        model_version="v1",
        threshold=0.6135,
    )
    db_session.add_all([customer, run])
    db_session.commit()

    reasons = [{"feature": "last_auto_renew", "value": 0, "impact": 0.42}]

    db_session.add(
        ChurnPrediction(
            run_id=run.id,
            msno="u1",
            churn_probability=0.85,
            is_high_risk=True,
            risk_tier="high",
            top_reasons=reasons,
        )
    )
    db_session.commit()

    # Duplicate (run_id, msno)
    db_session.add(
        ChurnPrediction(
            run_id=run.id,
            msno="u1",
            churn_probability=0.85,
            is_high_risk=True,
            risk_tier="high",
            top_reasons=reasons,
        )
    )

    with pytest.raises(IntegrityError):
        db_session.commit()

    db_session.rollback()

    # Invalid msno FK
    db_session.add(
        ChurnPrediction(
            run_id=run.id,
            msno="missing_user",
            churn_probability=0.5,
            is_high_risk=False,
            risk_tier="medium",
            top_reasons=reasons,
        )
    )

    with pytest.raises(IntegrityError):
        db_session.commit()

    db_session.rollback()

    # Invalid run_id FK
    db_session.add(
        ChurnPrediction(
            run_id=999999,
            msno="u1",
            churn_probability=0.5,
            is_high_risk=False,
            risk_tier="medium",
            top_reasons=reasons,
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # Out-of-range probability (> 1.0 and < 0.0)
    customer2 = Customer(
        msno="u2", full_name="Sara", email="sara@example.com", phone="03007654321"
    )
    db_session.add(customer2)
    db_session.commit()

    for bad_prob in (1.5, -0.01):
        db_session.add(
            ChurnPrediction(
                run_id=run.id,
                msno="u2",
                churn_probability=bad_prob,
                is_high_risk=True,
                risk_tier="high",
                top_reasons=reasons,
            )
        )
        with pytest.raises(IntegrityError):
            db_session.commit()
        db_session.rollback()

    # Invalid risk_tier
    db_session.add(
        ChurnPrediction(
            run_id=run.id,
            msno="u2",
            churn_probability=0.9,
            is_high_risk=True,
            risk_tier="extreme",
            top_reasons=reasons,
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_top_reasons_jsonb_allows_null_value(db_session):
    customer = Customer(
        msno="u_null", full_name="Zain", email="zain@email.com", phone="03110000000"
    )

    run = ScoringRun(
        run_date=date(2026, 12, 9),
        status="success",
        model_version="v1",
        threshold=0.6135,
    )
    db_session.add_all([customer, run])
    db_session.commit()

    reasons = [
        {"feature": "last_auto_renew", "value": 0, "impact": 0.42},
        {"feature": "days_to_expire", "value": None, "impact": 0.31},
        {"feature": "is_ghost", "value": 1, "impact": 0.25},
    ]

    pred = ChurnPrediction(
        run_id=run.id,
        msno="u_null",
        churn_probability=0.88,
        is_high_risk=True,
        risk_tier="high",
        top_reasons=reasons,
    )
    db_session.add(pred)
    db_session.commit()

    db_session.expire_all()
    loaded = db_session.get(ChurnPrediction, pred.id)
    assert loaded.top_reasons == reasons
