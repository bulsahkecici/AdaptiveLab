"""Off-policy estimators and support diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold


@dataclass
class LoggedBanditData:
    contexts: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    propensities: np.ndarray
    n_arms: int

    def validate(self) -> None:
        n = len(self.actions)
        if not (len(self.rewards) == len(self.propensities) == len(self.contexts) == n):
            raise ValueError("logged arrays must have equal length")
        if np.any(self.propensities <= 0) or np.any(self.propensities > 1):
            raise ValueError("propensities must lie in (0, 1]")
        if np.any((self.actions < 0) | (self.actions >= self.n_arms)):
            raise ValueError("unknown action in logs")


def _target_probs(target_prob_fn, contexts: np.ndarray, n_arms: int) -> np.ndarray:
    """Target probabilities per row. Accepts a function of the context or a ready matrix."""
    if callable(target_prob_fn):
        probs = np.vstack([np.asarray(target_prob_fn(ctx), dtype=float) for ctx in contexts])
    else:
        probs = np.asarray(target_prob_fn, dtype=float)
    if probs.shape != (len(contexts), n_arms):
        raise ValueError("unsupported target policy probability shape")
    if np.any(probs < -1e-12) or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("invalid probability distribution")
    return np.clip(probs, 0.0, 1.0)


def importance_weights(
    data: LoggedBanditData,
    target_prob_fn,
    clip: float | None = None,
) -> np.ndarray:
    data.validate()
    target = _target_probs(target_prob_fn, data.contexts, data.n_arms)
    pi = target[np.arange(len(data.actions)), data.actions]
    weights = pi / data.propensities
    if clip is not None:
        weights = np.minimum(weights, clip)
    return weights


def direct_method(data: LoggedBanditData, target_prob_fn, reward_hat: np.ndarray) -> float:
    target = _target_probs(target_prob_fn, data.contexts, data.n_arms)
    return float(np.mean(np.sum(target * reward_hat, axis=1)))


def ips(data: LoggedBanditData, target_prob_fn, clip: float | None = None) -> float:
    weights = importance_weights(data, target_prob_fn, clip)
    return float(np.mean(weights * data.rewards))


def snips(data: LoggedBanditData, target_prob_fn, clip: float | None = None) -> float:
    weights = importance_weights(data, target_prob_fn, clip)
    denom = float(weights.sum())
    if denom <= 0:
        raise ValueError("SNIPS denominator is zero")
    return float(np.sum(weights * data.rewards) / denom)


def fit_reward_model(data: LoggedBanditData) -> np.ndarray:
    """Cross-fitted ridge reward model, one model per arm."""
    n, d = data.contexts.shape
    preds = np.zeros((n, data.n_arms))
    splitter = KFold(n_splits=min(5, n), shuffle=True, random_state=0)
    for train_idx, test_idx in splitter.split(data.contexts):
        for arm in range(data.n_arms):
            mask = data.actions[train_idx] == arm
            model = Ridge(alpha=1.0)
            if mask.sum() >= 2:
                model.fit(data.contexts[train_idx][mask], data.rewards[train_idx][mask])
                preds[test_idx, arm] = model.predict(data.contexts[test_idx])
            else:
                preds[test_idx, arm] = float(data.rewards[train_idx].mean()) if len(train_idx) else 0.0
    return preds


def doubly_robust(
    data: LoggedBanditData,
    target_prob_fn,
    reward_hat: np.ndarray | None = None,
    clip: float | None = None,
) -> float:
    if reward_hat is None:
        reward_hat = fit_reward_model(data)
    target = _target_probs(target_prob_fn, data.contexts, data.n_arms)
    dm = np.sum(target * reward_hat, axis=1)
    q_logged = reward_hat[np.arange(len(data.actions)), data.actions]
    weights = importance_weights(data, target_prob_fn, clip)
    return float(np.mean(dm + weights * (data.rewards - q_logged)))


def switch_dr(
    data: LoggedBanditData,
    target_prob_fn,
    tau: float = 10.0,
    reward_hat: np.ndarray | None = None,
) -> float:
    if reward_hat is None:
        reward_hat = fit_reward_model(data)
    target = _target_probs(target_prob_fn, data.contexts, data.n_arms)
    dm = np.sum(target * reward_hat, axis=1)
    q_logged = reward_hat[np.arange(len(data.actions)), data.actions]
    weights = importance_weights(data, target_prob_fn, clip=None)
    correction = np.where(weights <= tau, weights * (data.rewards - q_logged), 0.0)
    return float(np.mean(dm + correction))


def diagnostics(data: LoggedBanditData, target_prob_fn, clip: float | None = 20.0) -> dict:
    data.validate()
    weights = importance_weights(data, target_prob_fn, clip=None)
    clipped = importance_weights(data, target_prob_fn, clip=clip)
    squared = float(np.sum(weights**2))
    ess = float(weights.sum() ** 2) / squared if squared > 0 else 0.0
    target = _target_probs(target_prob_fn, data.contexts, data.n_arms)
    support = float(np.mean(target[np.arange(len(data.actions)), data.actions] > 0))
    return {
        "n": int(len(data.actions)),
        "min_logging_propensity": float(data.propensities.min()),
        "max_importance_weight": float(weights.max()),
        "effective_sample_size": ess,
        "ess_ratio": ess / len(weights),
        "support_rate": support,
        "clipped_max_weight": float(clipped.max()),
        "extreme_weight_rate": float(np.mean(weights > (20.0 if clip is None else clip))),
    }


def bootstrap_interval(values: np.ndarray, seed: int = 0, n_boot: int = 200) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    stats = []
    n = len(values)
    for _ in range(n_boot):
        sample = values[rng.integers(0, n, size=n)]
        stats.append(float(sample.mean()))
    lo, hi = np.quantile(stats, [0.025, 0.975])
    return float(lo), float(hi)


def standard_error(values: np.ndarray, groups: np.ndarray | None = None) -> float:
    """Standard error of a mean. With `groups`, rows in one group may be correlated."""
    n = len(values)
    if n < 2:
        return 0.0
    if groups is None:
        return float(values.std(ddof=1) / np.sqrt(n))
    labels, index = np.unique(groups, return_inverse=True)
    if len(labels) < 2:
        raise ValueError("clustered errors need at least two groups")
    sums = np.bincount(index, weights=values - values.mean())
    return float(np.sqrt(np.sum(sums**2) * len(labels) / (len(labels) - 1)) / n)


def intervals_from_terms(
    rewards: np.ndarray,
    weights: np.ndarray,
    model_value: np.ndarray,
    model_logged: np.ndarray,
    clip: float | None = None,
    tau: float = 10.0,
    groups: np.ndarray | None = None,
) -> dict[str, dict[str, float]]:
    """Point estimate and 95% normal interval for every estimator.

    `model_value` is the reward model averaged over the target policy, and `model_logged`
    is its prediction for the logged action. Each estimator is an average of per-row terms
    (SNIPS through its linearization), so the standard error is the spread of those terms.
    The interval covers sampling noise only. It cannot see bias from a wrong reward model,
    clipping, or missing support, and it treats the reward model as fixed, which makes the
    direct method's interval too narrow.

    Rows are treated as independent unless `groups` labels the ones that belong together.
    """
    clipped = weights if clip is None else np.minimum(weights, clip)
    if clipped.sum() <= 0:
        raise ValueError("the target policy never takes a logged action")
    residual = rewards - model_logged
    snips_value = float(np.sum(clipped * rewards) / clipped.sum())
    terms = {
        "dm": model_value,
        "ips": clipped * rewards,
        "snips": snips_value + clipped * (rewards - snips_value) / clipped.mean(),
        "dr": model_value + clipped * residual,
        "switch_dr": model_value + np.where(weights <= tau, weights * residual, 0.0),
    }
    result = {}
    for name, values in terms.items():
        value = float(values.mean())
        half = 1.96 * standard_error(values, groups)
        result[name] = {"value": value, "low": value - half, "high": value + half}
    return result


def estimate_with_intervals(
    data: LoggedBanditData,
    target_prob_fn,
    reward_hat: np.ndarray | None = None,
    clip: float | None = None,
    tau: float = 10.0,
) -> dict[str, dict[str, float]]:
    """Every estimator with its interval, for a log and a target policy."""
    data.validate()
    if reward_hat is None:
        reward_hat = fit_reward_model(data)
    target = _target_probs(target_prob_fn, data.contexts, data.n_arms)
    rows = np.arange(len(data.actions))
    return intervals_from_terms(
        rewards=data.rewards,
        weights=target[rows, data.actions] / data.propensities,
        model_value=np.sum(target * reward_hat, axis=1),
        model_logged=reward_hat[rows, data.actions],
        clip=clip,
        tau=tau,
    )


def evaluate_all(data: LoggedBanditData, target_prob_fn, clip: float | None = 20.0) -> dict:
    # Evaluate the target once. Sampling policies would otherwise answer differently per call.
    target = _target_probs(target_prob_fn, data.contexts, data.n_arms)
    estimates = estimate_with_intervals(data, target, clip=clip)
    lo, hi = bootstrap_interval(importance_weights(data, target, clip) * data.rewards)
    return {
        **{name: row["value"] for name, row in estimates.items()},
        "intervals": {name: [row["low"], row["high"]] for name, row in estimates.items()},
        "diagnostics": diagnostics(data, target, clip),
        "ips_bootstrap_interval": [lo, hi],
        "interval_note": "95% intervals under an IID working assumption. They do not cover model bias.",
    }
