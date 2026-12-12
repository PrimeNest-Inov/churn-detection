import pandas as pd


class ChurnPredictor:
    """Bundles preprocessing pipeline, decision threshold, and feature schema."""

    def __init__(self, pipeline, threshold, feature_names, metadata=None):
        self.pipeline = pipeline
        self.threshold = float(threshold)
        self.feature_names = list(feature_names)
        self.metadata = metadata or {}

    def _prepare(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")

        missing = set(self.feature_names) - set(X.columns)
        if missing:
            raise ValueError(f"Missing required feature columns: {sorted(missing)}")

        return X[self.feature_names]

    def predict_proba(self, X):
        return self.pipeline.predict_proba(self._prepare(X))[:, 1]

    def predict(self, X):
        return (self.predict_proba(X) >= self.threshold).astype(int)
