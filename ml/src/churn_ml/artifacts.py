import hmac
import json
from pathlib import Path

import joblib
import lightgbm
import sklearn

from churn_ml.export import compute_file_sha256
from churn_ml.features import FEATURE_COLUMNS
from churn_ml.predictor import ChurnPredictor

REQUIRED_METADATA_KEYS = {
    "threshold",
    "feature_names",
    "sklearn_version",
    "lightgbm_version",
    "model_sha256",
}


def load_verified_artifact(artifacts_dir: Path) -> tuple[ChurnPredictor, dict]:
    """Verify metadata, SHA-256, versions, and schema before loading the joblib model."""

    meta_path = artifacts_dir / "metadata.json"
    model_path = artifacts_dir / "churn_model.joblib"

    if not meta_path.exists():
        raise FileNotFoundError(f"Missing metadata file: {meta_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model file: {model_path}")

    with open(meta_path, encoding="utf-8") as f:
        metadata = json.load(f)

    missing_keys = REQUIRED_METADATA_KEYS - set(metadata.keys())

    if missing_keys:
        raise ValueError(f"Missing required metadata keys: {sorted(missing_keys)}")

    actual_sha = compute_file_sha256(model_path)
    if not hmac.compare_digest(actual_sha, str(metadata["model_sha256"])):
        raise ValueError(
            "Model SHA-256 mismatch: refusing to unpickle untrusted artifact."
        )

    if metadata["sklearn_version"] != sklearn.__version__:
        raise ValueError(
            f"scikit-learn version mismatch: expected {metadata['sklearn_version']}, "
            f"got {sklearn.__version__}"
        )

    if metadata["lightgbm_version"] != lightgbm.__version__:
        raise ValueError(
            f"LightGBM version mismatch: expected {metadata['lightgbm_version']}, "
            f"got {lightgbm.__version__}"
        )

    if list(metadata["feature_names"]) != list(FEATURE_COLUMNS):
        raise ValueError(
            "Feature schema mismatch between metadata.json and features.py"
        )

    threshold = float(metadata["threshold"])

    if not (0.0 < threshold < 1.0):
        raise ValueError(f"Invalid threshold in metadata.json: {threshold}")

    predictor = joblib.load(model_path)

    if not isinstance(predictor, ChurnPredictor):
        raise TypeError("Loaded artifact is not a ChurnPredictor instance")

    return predictor, metadata
