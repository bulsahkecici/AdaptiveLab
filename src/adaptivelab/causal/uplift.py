"""Uplift learners for binary and one-vs-control multi-treatment settings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


def _propensity_model() -> Pipeline:
    """Scaled features, because raw spend and recency stop the solver from converging."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))


def _as_2d(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 1:
        return arr.reshape(-1, 1)
    return arr


class TwoModelUplift:
    def __init__(self) -> None:
        self.treat = Ridge(alpha=1.0)
        self.control = Ridge(alpha=1.0)

    def fit(self, x: np.ndarray, treatment: np.ndarray, y: np.ndarray) -> TwoModelUplift:
        x = _as_2d(x)
        self.treat.fit(x[treatment == 1], y[treatment == 1])
        self.control.fit(x[treatment == 0], y[treatment == 0])
        return self

    def predict_uplift(self, x: np.ndarray) -> np.ndarray:
        x = _as_2d(x)
        return self.treat.predict(x) - self.control.predict(x)


class SLearner:
    """One model for both groups. Interactions let the linear effect vary with x."""

    def __init__(self) -> None:
        self.model = Ridge(alpha=1.0)

    def fit(self, x: np.ndarray, treatment: np.ndarray, y: np.ndarray) -> SLearner:
        x = _as_2d(x)
        self.model.fit(self._design(x, np.asarray(treatment, dtype=float)), y)
        return self

    @staticmethod
    def _design(x: np.ndarray, treatment: np.ndarray) -> np.ndarray:
        return np.column_stack([x, treatment, x * treatment[:, None]])

    def predict_uplift(self, x: np.ndarray) -> np.ndarray:
        x = _as_2d(x)
        treated = self.model.predict(self._design(x, np.ones(len(x))))
        control = self.model.predict(self._design(x, np.zeros(len(x))))
        return treated - control


class TLearner(TwoModelUplift):
    pass


class XLearner:
    def __init__(self) -> None:
        self.mu1 = Ridge(alpha=1.0)
        self.mu0 = Ridge(alpha=1.0)
        self.tau1 = Ridge(alpha=1.0)
        self.tau0 = Ridge(alpha=1.0)
        self.propensity = _propensity_model()

    def fit(self, x: np.ndarray, treatment: np.ndarray, y: np.ndarray) -> XLearner:
        x = _as_2d(x)
        self.mu1.fit(x[treatment == 1], y[treatment == 1])
        self.mu0.fit(x[treatment == 0], y[treatment == 0])
        d1 = y[treatment == 1] - self.mu0.predict(x[treatment == 1])
        d0 = self.mu1.predict(x[treatment == 0]) - y[treatment == 0]
        self.tau1.fit(x[treatment == 1], d1)
        self.tau0.fit(x[treatment == 0], d0)
        if len(np.unique(treatment)) == 2:
            self.propensity.fit(x, treatment)
        return self

    def predict_uplift(self, x: np.ndarray) -> np.ndarray:
        x = _as_2d(x)
        g = self.propensity.predict_proba(x)[:, 1]
        return g * self.tau0.predict(x) + (1.0 - g) * self.tau1.predict(x)


class DoublyRobustLearner:
    """Regress a doubly robust pseudo-outcome on x.

    The outcome and propensity models are cross-fitted. If they were scored on their own
    training rows, their residuals would be too small and overfitting would leak into the effect.
    """

    def __init__(self, folds: int = 3) -> None:
        self.folds = folds
        self.tau = Ridge(alpha=1.0)

    def fit(self, x: np.ndarray, treatment: np.ndarray, y: np.ndarray) -> DoublyRobustLearner:
        x = _as_2d(x)
        treatment, y = np.asarray(treatment), np.asarray(y, dtype=float)
        m1, m0, e = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
        for train, test in StratifiedKFold(self.folds, shuffle=True, random_state=0).split(x, treatment):
            treated, control = train[treatment[train] == 1], train[treatment[train] == 0]
            m1[test] = GradientBoostingRegressor(random_state=0).fit(x[treated], y[treated]).predict(x[test])
            m0[test] = GradientBoostingRegressor(random_state=0).fit(x[control], y[control]).predict(x[test])
            e[test] = _propensity_model().fit(x[train], treatment[train]).predict_proba(x[test])[:, 1]
        e = np.clip(e, 0.05, 0.95)
        pseudo = m1 - m0 + treatment * (y - m1) / e - (1 - treatment) * (y - m0) / (1 - e)
        self.tau.fit(x, pseudo)
        return self

    def predict_uplift(self, x: np.ndarray) -> np.ndarray:
        return self.tau.predict(_as_2d(x))


class CausalForestProxy:
    """Random-forest CATE proxy. EconML CausalForestDML is used when installed."""

    def __init__(self) -> None:
        self.model: Any = RandomForestRegressor(n_estimators=80, min_samples_leaf=8, random_state=0)
        self.backend = "sklearn_proxy"

    def fit(self, x: np.ndarray, treatment: np.ndarray, y: np.ndarray) -> CausalForestProxy:
        x = _as_2d(x)
        try:
            from econml.dml import CausalForestDML
        except ImportError:
            self.model.fit(np.column_stack([x, treatment]), y)
            self.backend = "sklearn_proxy"
            return self
        # One thread each: trees averaged across threads are summed in a varying order,
        # and that last-digit noise is enough to change the splits between runs.
        self.model = CausalForestDML(
            model_y=RandomForestRegressor(n_estimators=40, min_samples_leaf=20, random_state=0, n_jobs=1),
            model_t=_propensity_model(),
            discrete_treatment=True,
            n_estimators=80,
            random_state=0,
            n_jobs=1,
        )
        self.model.fit(y, treatment, X=x)
        self.backend = "econml_causal_forest_dml"
        return self

    def predict_uplift(self, x: np.ndarray) -> np.ndarray:
        x = _as_2d(x)
        if self.backend == "econml_causal_forest_dml":
            return np.asarray(self.model.effect(x)).reshape(-1)
        treated = self.model.predict(np.column_stack([x, np.ones(len(x))]))
        control = self.model.predict(np.column_stack([x, np.zeros(len(x))]))
        return treated - control


def _qini_gain(treatment: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Incremental outcomes after targeting the first k rows, for every k."""
    t = np.asarray(treatment, dtype=float)
    outcome = np.asarray(y, dtype=float)
    n_t = np.cumsum(t)
    n_c = np.cumsum(1.0 - t)
    ratio = np.divide(n_t, n_c, out=np.zeros_like(n_t), where=n_c > 0)
    return np.cumsum(outcome * t) - np.cumsum(outcome * (1.0 - t)) * ratio


def qini_curve(uplift: np.ndarray, treatment: np.ndarray, y: np.ndarray) -> dict:
    """Qini curve, its raw area, and the area above random targeting.

    The raw area (`auuc`) grows with sample size and with the average effect, so even
    random scores get a large value. Compare models with `qini_coefficient`: the area
    between the curve and the random-targeting line, per customer. Random scores give
    about zero. Score rows the model was not trained on.
    """
    treatment = np.asarray(treatment)
    if treatment.sum() == 0 or (1 - treatment).sum() == 0:
        raise ValueError("a Qini curve needs both treated and control rows")
    order = np.argsort(-np.asarray(uplift), kind="stable")
    gain = _qini_gain(treatment[order], np.asarray(y)[order])
    n = len(gain)
    fraction = np.arange(1, n + 1) / n
    area = float(np.trapezoid(gain, fraction))
    random_area = float(np.trapezoid(gain[-1] * fraction, fraction))
    keep = np.unique(np.append(np.arange(0, n, max(1, n // 50)), n - 1))
    return {
        "fraction": fraction[keep].tolist(),
        "qini": gain[keep].tolist(),
        "random": (gain[-1] * fraction[keep]).tolist(),
        "auuc": area,
        "random_auuc": random_area,
        "qini_coefficient": (area - random_area) / n,
    }


def qini_interval(
    uplift: np.ndarray, treatment: np.ndarray, y: np.ndarray, seed: int = 0, n_boot: int = 200
) -> tuple[float, float]:
    """Percentile bootstrap over customers for the Qini coefficient."""
    rng = np.random.default_rng(seed)
    n = len(y)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        stats.append(qini_curve(uplift[idx], treatment[idx], y[idx])["qini_coefficient"])
    lo, hi = np.quantile(stats, [0.025, 0.975])
    return float(lo), float(hi)


def split_half(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Random train and held-out index halves."""
    order = np.random.default_rng(seed).permutation(n)
    return order[: n // 2], order[n // 2 :]


def uplift_calibration(uplift: np.ndarray, treatment: np.ndarray, y: np.ndarray, bins: int = 8) -> list[dict]:
    order = np.argsort(uplift)
    rows = []
    for chunk in np.array_split(order, bins):
        if len(chunk) == 0:
            continue
        t = treatment[chunk]
        outcome = y[chunk]
        observed = None
        if t.sum() > 0 and (1 - t).sum() > 0:
            observed = float(outcome[t == 1].mean() - outcome[t == 0].mean())
        rows.append({"predicted": float(uplift[chunk].mean()), "observed": observed, "n": int(len(chunk))})
    return rows


@dataclass
class OfferEconomics:
    conversion_value: float
    cost: float


def cost_sensitive_action(uplifts: dict[str, float], economics: dict[str, OfferEconomics]) -> str:
    best = "no_discount"
    best_value = 0.0
    for action, uplift in uplifts.items():
        econ = economics[action]
        value = uplift * econ.conversion_value - econ.cost
        if value > best_value:
            best = action
            best_value = value
    return best


def one_vs_control_effects(
    x: np.ndarray,
    actions: np.ndarray,
    y: np.ndarray,
    control: int = 0,
) -> dict[int, np.ndarray]:
    effects = {}
    for arm in sorted(set(actions.tolist())):
        if arm == control:
            continue
        mask = (actions == arm) | (actions == control)
        treatment = (actions[mask] == arm).astype(int)
        learner = TLearner().fit(x[mask], treatment, y[mask])
        effects[int(arm)] = learner.predict_uplift(x)
    return effects
