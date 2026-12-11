"""Optional return calibration for a frozen, order-aware DNN scorer."""

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder

from ..config import file_sha256
from ..data.features import tabular_features
from .scorer import FrozenFutureValueScorer


def calibration_context(features):
    """Request-side metadata and statistics invariant to permutations of the slate."""
    table = tabular_features(features)
    prefix = "hist_exposed_"
    ages = features[prefix + "age_seconds"].tolist()
    effective = features[prefix + "effective_view"].tolist()
    for hours in (6, 24, 72):
        masks = [np.asarray(age) < hours * 3600 for age in ages]
        counts = np.array([mask.sum() for mask in masks])
        good = np.array([np.asarray(values)[mask].sum()
                         for values, mask in zip(effective, masks, strict=True)])
        table[f"past_log_count_{hours}h"] = np.log1p(counts)
        table[f"past_effective_rate_{hours}h"] = (good + 1.) / (counts + 2.)
    return table


class ContextReturnModels:
    """Complementary mean estimators using observable state and item-set statistics."""

    def fit(self, table, target):
        features = table.select_dtypes(include="number").columns.tolist()
        categories = table.select_dtypes(exclude="number").columns.tolist()
        self.transformer = ColumnTransformer([
            ("numeric", "passthrough", features),
            ("profile", OneHotEncoder(min_frequency=20, handle_unknown="ignore",
                                      sparse_output=False), categories),
        ])
        x = self.transformer.fit_transform(table)
        y = np.asarray(target, dtype=float)
        positive = y > 0
        self.tail_threshold = float(np.quantile(y[positive], .8))
        settings = dict(max_iter=160, max_leaf_nodes=15, min_samples_leaf=80,
                        l2_regularization=2., early_stopping=False, random_state=42)

        self.mean = HistGradientBoostingRegressor(**settings).fit(x, y)
        self.poisson = HistGradientBoostingRegressor(loss="poisson", **settings).fit(x, y)
        self.prob_positive = HistGradientBoostingClassifier(**settings).fit(x, positive)
        self.positive_mean = HistGradientBoostingRegressor(**settings).fit(x[positive], y[positive])
        self.capped_mean = HistGradientBoostingRegressor(**settings).fit(x, np.minimum(y, self.tail_threshold))
        self.excess_mean = HistGradientBoostingRegressor(loss="poisson", **settings).fit(
            x, np.maximum(y - self.tail_threshold, 0.))
        return self

    def predict(self, table, names=None):
        available = {"tree_mean", "tree_poisson", "hurdle_mean", "tail_mean", "positive_prob"}
        requested = available if names is None else available.intersection(names)
        if not requested:
            return {}
        x = self.transformer.transform(table)
        result = {}
        if "tree_mean" in requested:
            result["tree_mean"] = np.maximum(self.mean.predict(x), 0.)
        if "tree_poisson" in requested:
            result["tree_poisson"] = self.poisson.predict(x)
        if {"positive_prob", "hurdle_mean"}.intersection(requested):
            probability = self.prob_positive.predict_proba(x)[:, 1]
            if "positive_prob" in requested:
                result["positive_prob"] = probability
            if "hurdle_mean" in requested:
                result["hurdle_mean"] = probability * np.maximum(self.positive_mean.predict(x), 0.)
        if "tail_mean" in requested:
            result["tail_mean"] = np.maximum(self.capped_mean.predict(x), 0.) + self.excess_mean.predict(x)
        return result


class CalibratedFutureValueScorer:
    """Preserve within-request order preferences while calibrating return magnitudes."""

    def __init__(self, frozen, companion, calibration):
        self.frozen = frozen
        self.companion = companion
        self.calibration = calibration
        names = calibration["inputs"]
        if len(set(names)) != len(names) or len(names) != len(calibration["coefficients"]):
            raise ValueError("Invalid calibration input dimensions")
        if "dnn" not in names or calibration["coefficients"][names.index("dnn")] <= 0:
            raise ValueError("Calibration must give the order-aware DNN a positive coefficient")

    @classmethod
    def load(cls, run_dir, calibration_dir, device="cpu", target=None):
        """Load model files from a trusted local calibration directory."""
        directory = Path(calibration_dir)
        frozen = FrozenFutureValueScorer.load(run_dir, device=device, target=target)
        specification = json.loads((directory / "calibration.json").read_text())
        if specification["dnn_fingerprint"] != frozen.fingerprint:
            raise ValueError("Calibration was fitted against another DNN")
        model_file = directory / "context.joblib"
        if specification["context_sha256"] != file_sha256(model_file):
            raise ValueError("Context model checksum differs")
        return cls(frozen, joblib.load(model_file), specification)

    def combine(self, context, raw, components=None):
        if components is None:
            components = self.companion.predict(context, self.calibration["inputs"])
        inputs = {**components, "dnn": np.asarray(raw, dtype=float)}
        for name in self.calibration["inputs"]:
            if name not in inputs:
                inputs[name] = context[name].to_numpy(dtype=float)
        matrix = np.column_stack([inputs[name] for name in self.calibration["inputs"]])
        x = matrix @ np.asarray(self.calibration["coefficients"]) + self.calibration["intercept"]
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite calibrated future value")
        return np.maximum(0., x)

    def score(self, features, slates, batch_size=128):
        raw = self.frozen.score(features, slates, batch_size=batch_size)
        values = self.combine(calibration_context(features), raw.numpy())
        return raw.new_tensor(values)
