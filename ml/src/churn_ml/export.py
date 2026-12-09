import hashlib
import json
import platform
from pathlib import Path

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from churn_ml.features import (
    DEFAULT_REF_DATE,
    FEATURE_COLUMNS,
    build_features,
)
from churn_ml.predictor import ChurnPredictor

ROOT_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "ml" / "artifacts"

TARGET_PRECISION = 0.75
BEST_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "max_depth": 6,
    "num_leaves": 10,
    "min_child_samples": 50,
    "class_weight": "balanced",
    "random_state": 42,
    "verbose": -1,
}


def compute_file_sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of a file read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)

    return digest.hexdigest()


def build_pipeline():
    """Create the preprocessing + LightGBM classification pipeline."""
    num_cols = [
        "active_days",
        "total_secs_sum",
        "total_secs_mean",
        "total_unique_songs",
        "num_25_sum",
        "num_100_sum",
        "days_since_last_active",
        "skip_ratio",
        "completion_ratio",
        "cancel_count",
        "avg_discount",
        "num_transactions",
        "days_to_expire",
    ]
    bin_cols = ["is_ghost", "no_transactions", "last_auto_renew"]
    assert set(num_cols + bin_cols) == set(FEATURE_COLUMNS), (
        "Pipeline columns drifted from FEATURE_COLUMNS"
    )

    num_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    preprocess = ColumnTransformer(
        [
            ("num", num_pipe, num_cols),
            ("bin", "passthrough", bin_cols),
        ]
    )

    return make_pipeline(preprocess, LGBMClassifier(**BEST_PARAMS))


def export_model(
    data_dir: Path = DATA_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    sample_size: int | None = 50000,
) -> dict:
    """Train the final LightGBM pipeline, calibrate threshold, and save artifacts."""
    train_df = pd.read_csv(data_dir / "train_v2.csv")
    logs_df = pd.read_csv(data_dir / "processed" / "sampled_logs.csv")
    trans_df = pd.read_csv(data_dir / "transactions_v2.csv")

    if sample_size is not None and len(train_df) > sample_size:
        sample_df, _ = train_test_split(
            train_df,
            train_size=sample_size,
            stratify=train_df["is_churn"],
            random_state=42,
        )
    else:
        sample_df = train_df.copy()

    fm = build_features(
        sample_df,
        logs_df,
        trans_df,
        ref_date=DEFAULT_REF_DATE,
    )

    assert (fm["msno"].to_numpy() == sample_df["msno"].to_numpy()).all(), (
        "Feature matrix msno order drifted from sample_df"
    )
    X = fm[FEATURE_COLUMNS]
    y = sample_df["is_churn"].reset_index(drop=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.2, random_state=42
    )

    pipeline = build_pipeline()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = cross_val_predict(
        pipeline, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]

    precision, _, thresholds = precision_recall_curve(y_train, oof_probs)
    matches = np.flatnonzero(precision[:-1] >= TARGET_PRECISION)
    if len(matches) == 0:
        raise ValueError(
            f"Model did not reach TARGET_PRECISION= {TARGET_PRECISION}"
            f"(max cv precision= {precision[:-1].max():.4f})"
        )
    threshold = round(float(thresholds[matches[0]]), 6)

    pipeline.fit(X_train, y_train)
    test_probs = pipeline.predict_proba(X_test)[:, 1]
    test_pr_auc = float(average_precision_score(y_test, test_probs))

    metadata = {
        "threshold": threshold,
        "feature_names": FEATURE_COLUMNS,
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "lightgbm_version": lightgbm.__version__,
        "best_params": BEST_PARAMS,
        "ref_date": DEFAULT_REF_DATE,
        "test_pr_auc": round(test_pr_auc, 6),
    }

    predictor = ChurnPredictor(
        pipeline=pipeline,
        threshold=threshold,
        feature_names=FEATURE_COLUMNS,
        metadata=metadata,
    )

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifacts_dir / "churn_model.joblib"
    joblib.dump(predictor, model_path)

    metadata["model_sha256"] = compute_file_sha256(model_path)

    with open(artifacts_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved model & metadata to {artifacts_dir}")
    print(f"Threshold: {threshold:.4f} | test PR-AUC: {test_pr_auc:.4f}")

    return metadata


if __name__ == "__main__":
    export_model()
