"""Compare a policy that learns from profit with one that learns from conversions.

Two copies of the same policy serve the same simulated customers. One is rewarded for a
sale, the other for the net profit of the order. Both are then judged on both measures,
using the simulator's expected values.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from adaptivelab.environments.bandits import EcommerceOfferEnv
from adaptivelab.evaluation.benchmark import mean_interval
from adaptivelab.policies.registry import make_policy

HORIZONS = (1000, 5000)
OBJECTIVES = ("conversion", "net_profit")
# Puts profit on the scale of a conversion, so both learners explore about equally.
PROFIT_SCALE = 100.0


def _replicate(job: tuple[int, str]) -> dict[str, Any]:
    """Average expected profit and conversion per customer for every policy, on one stream."""
    seed, policy_name = job
    env = EcommerceOfferEnv(seed=seed, reward_type="net_profit")
    env.reset(seed)
    luck = np.random.default_rng([seed, 2])
    learners = {
        objective: make_policy(policy_name, env.n_arms, seed=seed, context_dim=env.context_dim)
        for objective in OBJECTIVES
    }
    names = ("random", *OBJECTIVES, "best_conversion", "best_net_profit")
    totals = {name: np.zeros(2) for name in names}
    result: dict[str, Any] = {}
    for t in range(1, max(HORIZONS) + 1):
        context = env.context()
        assert context is not None
        conversion, profit = env.conversion_probs(context), env.expected_rewards(context)
        value = np.column_stack([profit, conversion])
        # One draw per customer: every policy meets the same person in the same mood.
        draw = luck.random()
        for objective, learner in learners.items():
            action = learner.select(context).action
            sold = bool(draw < conversion[action])
            gain = float(profit[action] / conversion[action]) / PROFIT_SCALE if sold else 0.0
            learner.update(action, float(sold) if objective == "conversion" else gain, context)
            totals[objective] += value[action]
        totals["random"] += value.mean(axis=0)
        totals["best_conversion"] += value[int(np.argmax(conversion))]
        totals["best_net_profit"] += value[int(np.argmax(profit))]
        if t in HORIZONS:
            result[str(t)] = {name: (total / t).tolist() for name, total in totals.items()}
    return result


def run_objective_study(replications: int = 50, workers: int = 1, policy_name: str = "linucb_epsilon") -> dict[str, Any]:
    jobs = [(seed, policy_name) for seed in range(replications)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            runs = list(pool.map(_replicate, jobs))
    else:
        runs = [_replicate(job) for job in jobs]
    rows, differences = [], []
    for horizon in HORIZONS:
        values = {name: np.array([run[str(horizon)][name] for run in runs]) for name in runs[0][str(horizon)]}
        for name, value in values.items():
            rows.append(
                {
                    "horizon": horizon,
                    "policy": name,
                    "profit": mean_interval(value[:, 0]),
                    "conversion": mean_interval(value[:, 1]),
                }
            )
        gap = values["net_profit"] - values["conversion"]
        differences.append(
            {"horizon": horizon, "profit": mean_interval(gap[:, 0]), "conversion": mean_interval(gap[:, 1])}
        )
    return {"replications": replications, "policy": policy_name, "rows": rows, "profit_minus_conversion_learner": differences}
