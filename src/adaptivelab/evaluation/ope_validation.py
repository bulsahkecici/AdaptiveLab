"""Check the off-policy estimators against values only the simulator knows.

Each replication draws a new contextual problem, trains a logging and a target policy,
logs traffic with the logging policy frozen, and estimates the target's value from that
log. The simulator then gives the target's true value, so bias, RMSE, and interval
coverage are measured instead of assumed.
"""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from adaptivelab.contextual.policies import ContextualSoftmax
from adaptivelab.environments.bandits import ContextualBandit
from adaptivelab.off_policy.estimators import (
    LoggedBanditData,
    diagnostics,
    estimate_with_intervals,
    evaluate_all,
)
from adaptivelab.policies.base import Policy
from adaptivelab.policies.registry import make_policy

ESTIMATORS = ("dm", "ips", "snips", "dr", "switch_dr")
SAMPLE_SIZES = (250, 1000, 4000)

# Temperature of the target softmax. The logging policy uses 0.5, so a colder target
# concentrates on arms the log rarely shows, and importance weights grow.
OVERLAP = {"good": 0.25, "poor": 0.05}


def _problem_seeds(seed: int) -> list[int]:
    return [int(s) for s in np.random.SeedSequence(seed).generate_state(3)]


def _warm_up(env: ContextualBandit, logging: Policy, target: Policy, rounds: int) -> None:
    for _ in range(rounds):
        context = env.context()
        action = logging.select(context).action
        reward = env.step(action, context=context).reward
        logging.update(action, reward, context)
        target.update(action, reward, context)


def _collect(env: ContextualBandit, logging: Policy, n: int) -> LoggedBanditData:
    """Log n rounds with a frozen policy, so rows are independent."""
    contexts, actions, rewards, propensities = [], [], [], []
    for _ in range(n):
        context = env.context()
        assert context is not None
        decision = logging.select(context)
        contexts.append(context)
        actions.append(decision.action)
        rewards.append(env.step(decision.action, context=context).reward)
        propensities.append(decision.probability)
    return LoggedBanditData(
        np.vstack(contexts), np.asarray(actions), np.asarray(rewards), np.asarray(propensities), env.n_arms
    )


def true_value(env: ContextualBandit, target: Policy, n: int = 40_000) -> float:
    """Value of the target policy from the simulator's hidden expected rewards."""
    contexts = env.sample_contexts(n)
    if isinstance(target, ContextualSoftmax):
        probabilities = target.probability_matrix(contexts)
    else:
        probabilities = np.vstack([target.action_probabilities(context) for context in contexts])
    return float(np.mean(np.sum(probabilities * env.expected_rewards(contexts), axis=1)))


def evaluate_synthetic(n: int, seed: int, target_policy: str, clip: float | None, warmup: int = 500) -> dict[str, Any]:
    """One synthetic evaluation with its true value. The API endpoint uses this."""
    env_seed, logging_seed, target_seed = _problem_seeds(seed)
    env = ContextualBandit(seed=env_seed)
    logging = make_policy("contextual_softmax", env.n_arms, seed=logging_seed, context_dim=env.context_dim)
    target = make_policy(target_policy, env.n_arms, seed=target_seed, context_dim=env.context_dim)
    _warm_up(env, logging, target, warmup)
    data = _collect(env, logging, n)
    result = evaluate_all(data, target.action_probabilities, clip=clip)
    result["true_value"] = true_value(env, target, n=2000)
    result["ground_truth_note"] = (
        f"The target was trained on {warmup} earlier rounds, not on this log. "
        "The true value comes from the simulator's expected rewards."
    )
    return result


def _replicate(seed: int) -> list[dict[str, Any]]:
    """All conditions for one random problem, so conditions are compared on the same draws."""
    rows = []
    for overlap, temperature in OVERLAP.items():
        env_seed, logging_seed, target_seed = _problem_seeds(seed)
        env = ContextualBandit(seed=env_seed)
        logging = ContextualSoftmax(env.n_arms, env.context_dim, seed=logging_seed, temperature=0.5)
        target = ContextualSoftmax(env.n_arms, env.context_dim, seed=target_seed, temperature=temperature)
        _warm_up(env, logging, target, 500)
        truth = true_value(env, target)
        log = _collect(env, logging, max(SAMPLE_SIZES))
        for n in SAMPLE_SIZES:
            data = LoggedBanditData(
                log.contexts[:n], log.actions[:n], log.rewards[:n], log.propensities[:n], log.n_arms
            )
            rows.append(_score(data, target, truth, seed, overlap, n, "held_out"))
            # The common mistake: keep training the target on the log that then scores it.
            leaked = ContextualSoftmax(env.n_arms, env.context_dim, seed=target_seed, temperature=temperature)
            for context, action, reward in zip(data.contexts, data.actions, data.rewards, strict=True):
                leaked.update(int(action), float(reward), context)
            rows.append(_score(data, leaked, true_value(env, leaked), seed, overlap, n, "same_log"))
    return rows


def _score(
    data: LoggedBanditData, target: ContextualSoftmax, truth: float, seed: int, overlap: str, n: int, training: str
) -> dict[str, Any]:
    probabilities = target.probability_matrix(data.contexts)
    return {
        "seed": seed,
        "overlap": overlap,
        "n": n,
        "training": training,
        "truth": truth,
        "ess_ratio": diagnostics(data, probabilities)["ess_ratio"],
        "estimates": estimate_with_intervals(data, probabilities),
    }


def run_ope_validation(replications: int = 300, workers: int = 1, seeds: Iterable[int] | None = None) -> dict[str, Any]:
    seed_list = list(seeds) if seeds is not None else list(range(replications))
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            batches = list(pool.map(_replicate, seed_list, chunksize=4))
    else:
        batches = [_replicate(seed) for seed in seed_list]
    rows = [row for batch in batches for row in batch]
    return {
        "replications": len(seed_list),
        "logging_policy": "contextual_softmax, temperature 0.5, frozen after 500 warm-up rounds",
        "target_temperature": OVERLAP,
        "importance_weight_clipping": None,
        "switch_threshold": 10.0,
        "summary": summarise(rows),
    }


def summarise(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary = []
    keys = sorted({(row["training"], row["overlap"], row["n"]) for row in rows})
    for training, overlap, n in keys:
        group = [r for r in rows if (r["training"], r["overlap"], r["n"]) == (training, overlap, n)]
        truth = np.asarray([row["truth"] for row in group])
        for name in ESTIMATORS:
            value, low, high = (
                np.asarray([row["estimates"][name][key] for row in group]) for key in ("value", "low", "high")
            )
            error = value - truth
            summary.append(
                {
                    "training": training,
                    "overlap": overlap,
                    "n": n,
                    "estimator": name,
                    "bias": float(error.mean()),
                    "bias_se": float(error.std(ddof=1) / np.sqrt(len(error))) if len(error) > 1 else 0.0,
                    "rmse": float(np.sqrt(np.mean(error**2))),
                    "coverage": float(np.mean((low <= truth) & (truth <= high))),
                    "mean_interval_width": float(np.mean(high - low)),
                    "mean_true_value": float(truth.mean()),
                    "mean_ess_ratio": float(np.mean([row["ess_ratio"] for row in group])),
                }
            )
    return summary
