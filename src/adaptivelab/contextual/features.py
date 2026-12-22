"""Context preprocessing shared by training and inference."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

SENSITIVE_FEATURES = {"age_group", "country", "gender", "customer_age_group"}

MAX_Z = 10.0


@dataclass
class FeaturePipeline:
    numeric_features: list[str]
    categorical_features: list[str]
    version: str = "features_v1"
    use_sensitive: bool = False
    medians: dict[str, float] = field(default_factory=dict)
    means: dict[str, float] = field(default_factory=dict)
    stds: dict[str, float] = field(default_factory=dict)
    categories: dict[str, list[str]] = field(default_factory=dict)
    fitted: bool = False

    def allowed_features(self) -> tuple[list[str], list[str]]:
        numeric = list(self.numeric_features)
        categorical = list(self.categorical_features)
        if not self.use_sensitive:
            numeric = [name for name in numeric if name not in SENSITIVE_FEATURES]
            categorical = [name for name in categorical if name not in SENSITIVE_FEATURES]
        return numeric, categorical

    def fit(self, frame: pd.DataFrame) -> FeaturePipeline:
        numeric, categorical = self.allowed_features()
        for name in numeric:
            series = pd.to_numeric(frame.get(name), errors="coerce")
            self.medians[name] = float(series.median()) if series.notna().any() else 0.0
            filled = series.fillna(self.medians[name])
            self.means[name] = float(filled.mean())
            std = float(filled.std(ddof=0))
            self.stds[name] = std if std > 1e-8 else 1.0
        for name in categorical:
            values = frame.get(name, pd.Series(dtype=str)).fillna("missing").astype(str)
            cats = sorted(values.unique().tolist())
            if "missing" not in cats:
                cats.append("missing")
            if "unknown" not in cats:
                cats.append("unknown")
            self.categories[name] = cats
        self.fitted = True
        return self

    def transform_row(self, context: dict[str, Any]) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("feature pipeline is not fitted")
        numeric, categorical = self.allowed_features()
        values: list[float] = [1.0]
        for name in numeric:
            raw = context.get(name)
            if raw is None or (isinstance(raw, float) and np.isnan(raw)):
                number = self.medians[name]
            else:
                try:
                    number = float(raw)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"invalid numeric feature {name}") from exc
            if not np.isfinite(number):
                raise ValueError(f"invalid numeric feature {name}")
            # One absurd value must not swamp the learned model for every later customer.
            values.append(float(np.clip((number - self.means[name]) / self.stds[name], -MAX_Z, MAX_Z)))
        for name in categorical:
            raw = context.get(name)
            token = "missing" if raw is None else str(raw)
            cats = self.categories[name]
            if token not in cats:
                token = "unknown"
            values.extend(1.0 if token == cat else 0.0 for cat in cats)
        return np.asarray(values, dtype=float)

    def state_dict(self) -> dict[str, Any]:
        return {
            "numeric_features": self.numeric_features,
            "categorical_features": self.categorical_features,
            "version": self.version,
            "use_sensitive": self.use_sensitive,
            "medians": self.medians,
            "means": self.means,
            "stds": self.stds,
            "categories": self.categories,
            "fitted": self.fitted,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> FeaturePipeline:
        pipe = cls(
            numeric_features=list(state["numeric_features"]),
            categorical_features=list(state["categorical_features"]),
            version=state.get("version", "features_v1"),
            use_sensitive=bool(state.get("use_sensitive", False)),
        )
        pipe.medians = dict(state["medians"])
        pipe.means = dict(state["means"])
        pipe.stds = dict(state["stds"])
        pipe.categories = {k: list(v) for k, v in state["categories"].items()}
        pipe.fitted = bool(state["fitted"])
        return pipe


def default_ecommerce_pipeline() -> FeaturePipeline:
    return FeaturePipeline(
        numeric_features=[
            "customer_tenure_days",
            "purchase_frequency",
            "historical_spending",
            "cart_value",
            "previous_campaign_response",
            "session_activity",
        ],
        categorical_features=["device_type", "customer_segment", "country", "customer_age_group"],
    )
