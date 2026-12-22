"""Reproducible multi-seed benchmark runner."""

from __future__ import annotations

import hashlib
import json
import platform
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from adaptivelab.environments.bandits import (
    BernoulliBandit,
    ContextualBandit,
    DelayedRewardBandit,
    DriftSchedule,
    EcommerceOfferEnv,
    HeavyTailedBandit,
    InteractionBandit,
    NewsRecommendationEnv,
    NonStationaryBandit,
)
from adaptivelab.policies.registry import POLICY_CATALOG, make_policy, requires_unit_rewards
from adaptivelab.simulation.runner import run_simulation

SCENARIOS: dict[str, dict[str, Any]] = {
    "S1": {"label": "Stationary Bernoulli", "kind": "bernoulli", "means": [0.2, 0.35, 0.5, 0.4, 0.3]},
    "S2": {"label": "Small gaps", "kind": "bernoulli", "means": [0.48, 0.50, 0.49, 0.47, 0.46]},
    "S3": {"label": "Large gaps", "kind": "bernoulli", "means": [0.1, 0.15, 0.8, 0.2, 0.25]},
    "S4": {"label": "Linear context", "kind": "contextual", "nonlinear": False},
    "S5": {"label": "Mildly nonlinear context", "kind": "contextual", "nonlinear": True},
    "S6": {
        "label": "Abrupt drift at t=400",
        "kind": "abrupt",
        "means": [0.7, 0.3, 0.4, 0.2, 0.25],
        "change_points": [400],
        "means_after": [[0.2, 0.75, 0.3, 0.25, 0.2]],
    },
    "S7": {
        "label": "Gradual common decline",
        "kind": "gradual",
        "means": [0.55, 0.5, 0.45, 0.4, 0.35],
        "slope": -0.0004,
    },
    "S8": {"label": "Delayed rewards", "kind": "delayed", "means": [0.2, 0.45, 0.35, 0.3, 0.25]},
    "S9": {"label": "One clear winner", "kind": "bernoulli", "means": [0.3, 0.4, 0.35, 0.25, 0.55]},
    "S10": {"label": "Offers, net profit", "kind": "ecommerce", "reward_type": "net_profit"},
    "S11": {"label": "Heavy-tailed rewards", "kind": "heavy", "scales": [1.0, 1.2, 1.8, 1.1, 0.9]},
    "S12": {"label": "Offers, conversion", "kind": "ecommerce", "reward_type": "conversion"},
    "S13": {"label": "Larger context", "kind": "news"},
    "S14": {"label": "Feature interaction", "kind": "interaction"},
}

CONTEXTUAL_KINDS = {"contextual", "ecommerce", "news", "interaction"}
DEFAULT_SEEDS = list(range(100, 150))
DEFAULT_HORIZON = 1000


def _make_env(scenario: dict[str, Any], seed: int, horizon: int):
    kind = scenario["kind"]
    if kind == "bernoulli":
        return BernoulliBandit(scenario["means"], seed=seed, horizon=horizon)
    if kind == "contextual":
        return ContextualBandit(seed=seed, horizon=horizon, nonlinear=scenario["nonlinear"])
    if kind == "abrupt":
        return NonStationaryBandit(
            scenario["means"],
            DriftSchedule(
                kind="abrupt",
                change_points=scenario["change_points"],
                means_after=scenario["means_after"],
            ),
            seed=seed,
            horizon=horizon,
        )
    if kind == "gradual":
        return NonStationaryBandit(
            scenario["means"],
            DriftSchedule(kind="gradual", gradual_slope=scenario["slope"]),
            seed=seed,
            horizon=horizon,
        )
    if kind == "delayed":
        return DelayedRewardBandit(scenario["means"], seed=seed, horizon=horizon)
    if kind == "ecommerce":
        return EcommerceOfferEnv(seed=seed, horizon=horizon, reward_type=scenario["reward_type"])
    if kind == "heavy":
        return HeavyTailedBandit(scenario["scales"], seed=seed, horizon=horizon)
    if kind == "news":
        return NewsRecommendationEnv(seed=seed, horizon=horizon)
    if kind == "interaction":
        return InteractionBandit(seed=seed, horizon=horizon)
    raise ValueError(kind)


def _unit_rewards(scenario: dict[str, Any]) -> bool:
    return scenario["kind"] != "heavy" and scenario.get("reward_type") != "net_profit"


def _policies_for(scenario: dict[str, Any]) -> list[str]:
    names = ["random", "explore_then_commit", "epsilon_greedy", "ucb1", "kl_ucb"]
    names.append("thompson_bernoulli" if _unit_rewards(scenario) else "thompson_gaussian")
    if scenario["kind"] in {"abrupt", "gradual"}:
        names.extend(["sliding_window_ucb", "discounted_ucb", "discounted_thompson"])
    if scenario["kind"] in CONTEXTUAL_KINDS:
        names.extend(["linucb", "linucb_epsilon", "linear_thompson"])
        names.extend(["neural_epsilon_greedy", "neural_ucb", "neural_thompson"])
    return names


def _is_applicable(policy_name: str, scenario: dict[str, Any]) -> bool:
    if POLICY_CATALOG.get(policy_name, {}).get("contextual", False):
        if scenario["kind"] not in CONTEXTUAL_KINDS:
            return False
    return _unit_rewards(scenario) or not requires_unit_rewards(policy_name)


def _run_one(job: tuple[str, str, int, int]) -> dict[str, Any] | None:
    scenario_id, policy_name, seed, horizon = job
    env = _make_env(SCENARIOS[scenario_id], seed, horizon)
    contextual = POLICY_CATALOG.get(policy_name, {}).get("contextual", False)
    try:
        policy = make_policy(
            policy_name,
            env.n_arms,
            seed=seed,
            context_dim=getattr(env, "context_dim", None) if contextual else None,
        )
    except ImportError:
        return None  # PyTorch is optional
    start = time.perf_counter()
    summary = run_simulation(env, policy, horizon=horizon, seed=seed).summary()
    return {
        "scenario": scenario_id,
        "policy": policy_name,
        "seed": seed,
        "regret": summary["cumulative_pseudo_regret"],
        "reward": summary["cumulative_reward"],
        "runtime": time.perf_counter() - start,
    }


def _config_hash() -> str:
    """Changes when a scenario or the list of policies that play it changes."""
    config = {name: [scenario, _policies_for(scenario)] for name, scenario in SCENARIOS.items()}
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]


def _limit_threads() -> None:
    try:
        import torch
    except ImportError:
        return
    torch.set_num_threads(1)


def mean_interval(values: np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    """Mean with a t interval over seeds."""
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    if len(values) < 2:
        return mean, mean, mean
    half = float(stats.t.ppf(0.5 + level / 2, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))
    return mean, mean - half, mean + half


def _mark_ties(rows: list[dict[str, Any]]) -> None:
    """Flag policies whose regret is not separable from the lowest mean regret.

    Every policy sees the same seeds, so the comparison uses per-seed differences and a
    Holm correction across the policies in the scenario.
    """
    best = min(rows, key=lambda row: row["mean_regret"])
    others = [row for row in rows if row is not best]
    p_values = []
    for row in others:
        difference = np.asarray(row["regret_by_seed"]) - np.asarray(best["regret_by_seed"])
        if len(difference) < 2:
            p_values.append(1.0)
        elif np.allclose(difference, difference[0]):
            p_values.append(1.0 if np.isclose(difference[0], 0.0) else 0.0)
        else:
            p_values.append(float(stats.ttest_1samp(difference, 0.0).pvalue))
    best["best"], best["tied_with_best"] = True, True
    rejected = True
    for rank, index in enumerate(np.argsort(p_values, kind="stable")):
        rejected = rejected and p_values[index] <= 0.05 / (len(others) - rank)
        others[index]["best"], others[index]["tied_with_best"] = False, not rejected


def run_benchmark(
    scenario_ids: list[str] | None = None,
    policies: list[str] | None = None,
    seeds: list[int] | None = None,
    horizon: int = DEFAULT_HORIZON,
    output_dir: str | Path | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    """Run every policy on every scenario and seed.

    Files are written only when `output_dir` is given. Tests and the dashboard share this
    function and must not overwrite the published results.
    """
    scenario_ids = scenario_ids or list(SCENARIOS)
    unknown = [name for name in scenario_ids if name not in SCENARIOS]
    if unknown:
        raise ValueError(f"unknown scenarios: {', '.join(unknown)}")
    seeds = seeds or DEFAULT_SEEDS
    jobs = [
        (scenario_id, policy_name, seed, horizon)
        for scenario_id in scenario_ids
        for policy_name in policies or _policies_for(SCENARIOS[scenario_id])
        if _is_applicable(policy_name, SCENARIOS[scenario_id])
        for seed in seeds
    ]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_limit_threads) as pool:
            results = list(pool.map(_run_one, jobs, chunksize=2))
    else:
        results = [_run_one(job) for job in jobs]
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        if result is not None:
            grouped[(result["scenario"], result["policy"])].append(result)

    rows = []
    for (scenario_id, policy_name), runs in grouped.items():
        regrets = np.asarray([run["regret"] for run in runs])
        rewards = np.asarray([run["reward"] for run in runs])
        mean, low, high = mean_interval(regrets)
        rows.append(
            {
                "scenario": scenario_id,
                "label": SCENARIOS[scenario_id]["label"],
                "policy": policy_name,
                "n_seeds": len(runs),
                "mean_regret": mean,
                "regret_ci_low": low,
                "regret_ci_high": high,
                "std_regret": float(regrets.std(ddof=1)) if len(runs) > 1 else 0.0,
                "mean_reward": float(rewards.mean()),
                "std_reward": float(rewards.std(ddof=1)) if len(runs) > 1 else 0.0,
                "mean_runtime_sec": float(np.mean([run["runtime"] for run in runs])),
                "horizon": horizon,
                "regret_by_seed": regrets.tolist(),
            }
        )
    for scenario_id in scenario_ids:
        _mark_ties([row for row in rows if row["scenario"] == scenario_id])

    payload = {
        "hardware": {"platform": platform.platform(), "machine": platform.machine()},
        "horizon": horizon,
        "seeds": seeds,
        "config_hash": _config_hash(),
        "rows": rows,
    }
    if output_dir is not None:
        _write(payload, Path(output_dir))
    return payload


def _write(payload: dict[str, Any], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "benchmark_results.json").write_text(json.dumps(payload, indent=2) + "\n")
    columns = [
        "scenario", "policy", "n_seeds", "mean_regret", "regret_ci_low", "regret_ci_high",
        "std_regret", "mean_reward", "std_reward", "tied_with_best", "mean_runtime_sec",
    ]  # fmt: skip
    lines = [",".join(columns)]
    lines += [",".join(str(row[column]) for column in columns) for row in payload["rows"]]
    (output / "benchmark_results.csv").write_text("\n".join(lines) + "\n")
