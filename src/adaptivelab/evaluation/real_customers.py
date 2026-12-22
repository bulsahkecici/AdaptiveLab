"""The policy comparison on generated customers, repeated with real ones.

The same policies serve the offer simulator twice: with its generated customers, and with the
real orders of `RetailOfferEnv`. Only the customers differ, not how they respond to an offer.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from adaptivelab.environments.bandits import EcommerceOfferEnv
from adaptivelab.environments.retail import Orders, RetailOfferEnv
from adaptivelab.evaluation.benchmark import (
    _limit_threads,
    _mark_ties,
    _policies_for,
    mean_interval,
)
from adaptivelab.policies.registry import POLICY_CATALOG, make_policy
from adaptivelab.simulation.runner import run_simulation

HORIZONS = (1000, 5000)
CUSTOMERS = ("generated", "real")
REWARDS = ("conversion", "net_profit")
_orders: Orders | None = None


def _start_worker(orders: Orders) -> None:
    global _orders
    _orders = orders
    _limit_threads()


def _make_env(customers: str, reward_type: str, seed: int) -> EcommerceOfferEnv:
    horizon = max(HORIZONS)
    if customers == "generated":
        return EcommerceOfferEnv(seed=seed, horizon=horizon, reward_type=reward_type)
    assert _orders is not None
    return RetailOfferEnv(_orders, seed=seed, horizon=horizon, reward_type=reward_type)


def _run_policy(job: tuple[str, str, int, str]) -> dict[str, Any] | None:
    customers, reward_type, seed, name = job
    env = _make_env(customers, reward_type, seed)
    contextual = POLICY_CATALOG[name]["contextual"]
    try:
        policy = make_policy(name, env.n_arms, seed=seed, context_dim=env.context_dim if contextual else None)
    except ImportError:
        return None  # PyTorch is optional
    trace = run_simulation(env, policy, horizon=max(HORIZONS), seed=seed)
    earned = np.cumsum(trace.expected)
    return {"job": job, "earned": {horizon: float(earned[horizon - 1] / horizon) for horizon in HORIZONS}}


def _run_references(job: tuple[str, str, int]) -> dict[str, Any]:
    """Exact values per customer of choices that need no learning, on one stream."""
    customers, reward_type, seed = job
    env = _make_env(customers, reward_type, seed)
    env.reset(seed)
    values = []
    for _ in range(max(HORIZONS)):
        context = env.context()
        values.append(env.expected_rewards(context))
        env.sample_reward(0, context)  # keeps the stream in step with the policy runs
    table = np.array(values)
    return {
        "job": job,
        "earned": {
            horizon: {
                "random": float(table[:horizon].mean()),
                "best_single_offer": float(table[:horizon].mean(axis=0).max()),
                "best_offer_per_customer": float(table[:horizon].max(axis=1).mean()),
            }
            for horizon in HORIZONS
        },
    }


def run_real_customer_study(
    orders: Orders, replications: int = 50, workers: int = 1, policies: list[str] | None = None
) -> dict[str, Any]:
    worlds = [(customers, reward) for customers in CUSTOMERS for reward in REWARDS]
    reference_jobs = [(*world, seed) for world in worlds for seed in range(replications)]
    policy_jobs = []
    for customers, reward in worlds:
        names = policies or _policies_for({"kind": "ecommerce", "reward_type": reward})
        policy_jobs += [(customers, reward, seed, name) for name in names if name != "random" for seed in range(replications)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_start_worker, initargs=(orders,)) as pool:
            references = list(pool.map(_run_references, reference_jobs))
            runs = list(pool.map(_run_policy, policy_jobs, chunksize=2))
    else:
        _start_worker(orders)
        references = [_run_references(job) for job in reference_jobs]
        runs = [_run_policy(job) for job in policy_jobs]

    earned: dict[tuple[str, str, int], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for reference in references:
        customers, reward, _ = reference["job"]
        for horizon, values in reference["earned"].items():
            for name, value in values.items():
                earned[(customers, reward, horizon)][name].append(value)
    for run in runs:
        if run is not None:
            customers, reward, _, name = run["job"]
            for horizon, value in run["earned"].items():
                earned[(customers, reward, horizon)][name].append(value)

    rows, baselines = [], []
    for (customers, reward, horizon), by_name in earned.items():
        world = {"customers": customers, "reward": reward, "horizon": horizon}
        values = {name: np.array(value) for name, value in by_name.items()}
        random, single, best = (values.pop(name) for name in ("random", "best_single_offer", "best_offer_per_customer"))
        baselines.append(
            {
                **world,
                "random": mean_interval(random),
                "best_single_offer": mean_interval(single),
                "best_offer_per_customer": mean_interval(best),
                "single_offer_share": float((single - random).mean() / (best - random).mean()),
            }
        )
        group = []
        for name, value in values.items():
            # Regret of the whole run, paired by seed, decides which policies are tied.
            regret = (best - value) * horizon
            share = (value - random) / (best - random).mean()
            group.append(
                {
                    **world,
                    "policy": name,
                    "per_customer": mean_interval(value),
                    "gain_share": mean_interval(share),
                    "mean_regret": float(regret.mean()),
                    "regret_by_seed": regret.tolist(),
                }
            )
        _mark_ties(group)
        for row in group:
            del row["regret_by_seed"]
        rows += group
    return {
        "replications": replications,
        "orders": len(orders),
        "median_order": float(np.median(orders.value)),
        "returning_share": float(np.mean(orders.previous_orders > 0)),
        "baselines": baselines,
        "rows": rows,
    }
