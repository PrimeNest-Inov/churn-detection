import argparse
import hashlib
import logging
import math
import random
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from churn_db.models import ChurnPrediction, Customer, ScoringRun
from churn_db.session import make_engine, make_session_factory
from sklearn.model_selection import train_test_split
from sqlalchemy import update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError

from churn_ml.artifacts import load_verified_artifact
from churn_ml.features import DEFAULT_REF_DATE, FEATURE_COLUMNS, build_features

ROOT_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "ml" / "artifacts"

logger = logging.getLogger(__name__)

MEDIUM_RISK_CUTOFF = 0.35
BATCH_SIZE = 2000

_FIRST_NAMES = (
    "Aarav",
    "Amina",
    "Bilal",
    "Fatima",
    "Hamza",
    "Hira",
    "Imran",
    "Nadia",
    "Omar",
    "Sana",
    "Tariq",
    "Zainab",
)
_LAST_NAMES = (
    "Ahmed",
    "Ali",
    "Farooq",
    "Hassan",
    "Iqbal",
    "Khan",
    "Malik",
    "Qureshi",
    "Raza",
    "Siddiqui",
)


def generate_synthetic_contact(msno: str) -> dict[str, str]:
    """Generate a deterministic synthetic contact from msno using SHA-256."""
    digest = hashlib.sha256(msno.encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    first = rng.choice(_FIRST_NAMES)
    last = rng.choice(_LAST_NAMES)
    tag = digest[:3].hex()
    phone_num = int.from_bytes(digest[3:7], "big") % 10_000_000
    return {
        "msno": msno,
        "full_name": f"{first} {last}",
        "email": f"{first.lower()}.{last.lower()}.{tag}@example.com",
        "phone": f"+92-300-{phone_num:07d}",
    }


def map_risk_tier(prob: float, threshold: float) -> str:
    """Map churn probability to 'high', 'medium', or 'low'."""
    if MEDIUM_RISK_CUTOFF >= threshold:
        raise ValueError(
            f"MEDIUM_RISK_CUTOFF ({MEDIUM_RISK_CUTOFF}) must be < threshold ({threshold})"
        )
    if prob >= threshold:
        return "high"
    if prob >= MEDIUM_RISK_CUTOFF:
        return "medium"
    return "low"


def _to_json_value(val) -> int | float | None:
    if pd.isna(val):
        return None
    if isinstance(val, (int, np.integer)):
        return int(val)
    num = float(val)
    if not math.isfinite(num):
        return None
    return round(num, 4)


def compute_top_reasons(predictor, X: pd.DataFrame, top_k: int = 3) -> list[list[dict]]:
    """Compute top-k SHAP reasons using LightGBM pred_contrib=True and raw X values."""
    X_prepared = predictor._prepare(X)
    preprocess = predictor.pipeline.named_steps["columntransformer"]
    lgbm = predictor.pipeline.named_steps["lgbmclassifier"]

    X_transformed = preprocess.transform(X_prepared)
    clean_names = [
        name.split("__", 1)[1] for name in preprocess.get_feature_names_out()
    ]

    contrib = lgbm.booster_.predict(X_transformed, pred_contrib=True)
    if contrib.shape != (len(X_prepared), len(clean_names) + 1):
        raise ValueError(f"Unexpected pred_contrib shape {contrib.shape}")

    shap_values = contrib[:, :-1]
    col_arrays = {col: X_prepared[col].to_numpy() for col in clean_names}
    reasons_all: list[list[dict]] = []

    for row_idx in range(len(X_prepared)):
        row_shap = shap_values[row_idx]
        top_indices = np.argsort(np.abs(row_shap))[::-1][:top_k]
        reasons_all.append(
            [
                {
                    "feature": clean_names[col_idx],
                    "value": _to_json_value(col_arrays[clean_names[col_idx]][row_idx]),
                    "impact": round(float(row_shap[col_idx]), 6),
                }
                for col_idx in top_indices
            ]
        )

    return reasons_all


def _upsert_customers(session, customer_rows: list[dict], batch_size: int) -> None:
    for start in range(0, len(customer_rows), batch_size):
        chunk = customer_rows[start : start + batch_size]
        stmt = (
            pg_insert(Customer)
            .values(chunk)
            .on_conflict_do_nothing(index_elements=["msno"])
        )
        session.execute(stmt)


def _upsert_predictions(session, prediction_rows: list[dict], batch_size: int) -> None:
    for start in range(0, len(prediction_rows), batch_size):
        chunk = prediction_rows[start : start + batch_size]
        stmt = pg_insert(ChurnPrediction).values(chunk)
        stmt = stmt.on_conflict_do_update(
            index_elements=["run_id", "msno"],
            set_={
                "churn_probability": stmt.excluded.churn_probability,
                "is_high_risk": stmt.excluded.is_high_risk,
                "risk_tier": stmt.excluded.risk_tier,
                "top_reasons": stmt.excluded.top_reasons,
            },
        )
        session.execute(stmt)


def _read_filtered_csv(
    path: Path, target_msnos: set[str], chunksize: int = 200_000
) -> pd.DataFrame:
    """Stream a large CSV in chunks and retain only rows for target_msnos."""
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, chunksize=chunksize):
        filtered = chunk[chunk["msno"].isin(target_msnos)]
        if not filtered.empty:
            chunks.append(filtered)
    if not chunks:
        return pd.read_csv(path, nrows=0)
    return pd.concat(chunks, ignore_index=True)


def run_scoring(
    ref_date: str = DEFAULT_REF_DATE,
    data_dir: Path = DATA_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    session_factory=None,
    limit: int | None = None,
    batch_size: int = BATCH_SIZE,
) -> int:
    """Verify artifact, score subscribers, and persist results to PostgreSQL."""
    # Verify artifact metadata, SHA-256, and versions BEFORE Tx 1 and unpickling.
    predictor, metadata = load_verified_artifact(artifacts_dir)
    threshold = float(metadata["threshold"])
    model_version = str(metadata["model_sha256"])[:12]
    if MEDIUM_RISK_CUTOFF >= threshold:
        raise ValueError(
            f"MEDIUM_RISK_CUTOFF ({MEDIUM_RISK_CUTOFF}) must be < threshold ({threshold})"
        )

    owned_engine = None
    if session_factory is None:
        owned_engine = make_engine()
        session_factory = make_session_factory(owned_engine)

    try:
        return _execute_scoring(
            predictor=predictor,
            threshold=threshold,
            model_version=model_version,
            ref_date=ref_date,
            data_dir=data_dir,
            session_factory=session_factory,
            limit=limit,
            batch_size=batch_size,
        )
    finally:
        if owned_engine is not None:
            owned_engine.dispose()


def _execute_scoring(
    predictor,
    threshold: float,
    model_version: str,
    ref_date: str,
    data_dir: Path,
    session_factory,
    limit: int | None,
    batch_size: int,
) -> int:
    run_date = date.fromisoformat(ref_date)

    # Tx 1: Create 'running' row and commit immediately.
    # If another run is already 'running' for run_date, fail fast without Tx 3.
    with session_factory() as session:
        run = ScoringRun(
            run_date=run_date,
            status="running",
            model_version=model_version,
            threshold=threshold,
        )
        session.add(run)
        try:
            session.commit()
        except IntegrityError as exc:
            session.rollback()
            raise RuntimeError(
                f"A scoring run is already in 'running' state for {run_date}"
            ) from exc
        run_id = run.id

    # Tx 2: Feature engineering, scoring, SHAP reasons, and bulk Postgres upsert.
    try:
        sampled_logs_path = data_dir / "processed" / "sampled_logs.csv"
        if sampled_logs_path.exists():
            logs_path = sampled_logs_path
            train_df = pd.read_csv(
                data_dir / "train_v2.csv", usecols=["msno", "is_churn"]
            )
            if len(train_df) > 50_000:
                users_df, _ = train_test_split(
                    train_df[["msno"]],
                    train_size=50_000,
                    stratify=train_df["is_churn"],
                    random_state=42,
                )
            else:
                users_df = train_df[["msno"]]
        else:
            logs_path = data_dir / "user_logs_v2.csv"
            users_df = pd.read_csv(data_dir / "train_v2.csv", usecols=["msno"])

        if limit is not None:
            users_df = users_df.head(limit)

        target_msnos = set(users_df["msno"])
        logs_df = _read_filtered_csv(logs_path, target_msnos)
        trans_df = _read_filtered_csv(data_dir / "transactions_v2.csv", target_msnos)

        fm = build_features(users_df, logs_df, trans_df, ref_date=ref_date)
        X = fm[FEATURE_COLUMNS]
        probs = predictor.predict_proba(X)
        reasons_list = compute_top_reasons(predictor, X)

        customer_rows = [
            generate_synthetic_contact(msno) for msno in fm["msno"].tolist()
        ]
        prediction_rows = [
            {
                "run_id": run_id,
                "msno": msno,
                "churn_probability": float(prob),
                "is_high_risk": bool(prob >= threshold),
                "risk_tier": map_risk_tier(float(prob), threshold),
                "top_reasons": reasons,
            }
            for msno, prob, reasons in zip(
                fm["msno"].tolist(), probs, reasons_list, strict=True
            )
        ]

        with session_factory() as session, session.begin():
            _upsert_customers(session, customer_rows, batch_size)
            _upsert_predictions(session, prediction_rows, batch_size)
            session.execute(
                update(ScoringRun)
                .where(ScoringRun.id == run_id)
                .values(
                    status="success",
                    total_scored=len(prediction_rows),
                    finished_at=datetime.now(UTC),
                )
            )

        logger.info(
            "Run %s succeeded: scored %d subscribers (ref_date=%s)",
            run_id,
            len(prediction_rows),
            ref_date,
        )
        return run_id

    except Exception as exc:
        # Tx 3: Record failure in a fresh session so it is never rolled back with Tx 2.
        with session_factory() as session, session.begin():
            session.execute(
                update(ScoringRun)
                .where(ScoringRun.id == run_id)
                .values(
                    status="failed",
                    error_message=str(exc)[:2000],
                    finished_at=datetime.now(UTC),
                )
            )
        raise


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run weekly churn batch scoring.")
    parser.add_argument("--ref-date", default=DEFAULT_REF_DATE)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    run_scoring(
        ref_date=args.ref_date,
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
