"""How often the live reward monitor alarms, with and without a real change."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from adaptivelab.environments.bandits import EcommerceOfferEnv
from adaptivelab.monitoring.drift import RewardDriftMonitor
from adaptivelab.policies.registry import make_policy
from adaptivelab.simulation.runner import run_simulation

STABLE = 500
AFTER = 1000
DROPS = (0.0, 0.3, 0.5, 0.7)


def _alarm_times(rewards: np.ndarray, direction: str) -> list[int]:
    monitor = RewardDriftMonitor()
    for value in rewards:
        monitor.update(float(value))
    return [alarm["t"] for alarm in monitor.alarms if alarm["direction"] == direction]


def _replicate(job: tuple[str, str, int]) -> dict[str, Any]:
    policy_name, reward_type, seed = job
    env = EcommerceOfferEnv(seed=seed, reward_type=reward_type)
    policy = make_policy(
        policy_name, env.n_arms, seed=seed, context_dim=env.context_dim if policy_name != "random" else None
    )
    rewards = np.asarray(run_simulation(env, policy, STABLE + AFTER, seed).rewards)
    # A drop makes that share of buyers walk away. The reward stream is otherwise unchanged,
    # so the policy does not get to react to the drop.
    lost = np.random.default_rng([seed, 1]).random(AFTER)
    outcome: dict[str, Any] = {"rise_alarm": bool(_alarm_times(rewards, "rise"))}
    for drop in DROPS:
        stream = rewards.copy()
        stream[STABLE:][lost < drop] = 0.0
        times = _alarm_times(stream, "drop")
        after = [t - STABLE for t in times if t > STABLE]
        outcome[f"early_{drop}"] = any(t <= STABLE for t in times)
        outcome[f"delay_{drop}"] = after[0] if after else None
    return outcome


def run_drift_validation(replications: int = 300, workers: int = 1) -> dict[str, Any]:
    rows = []
    for policy_name in ("random", "linucb"):
        for reward_type in ("conversion", "net_profit"):
            jobs = [(policy_name, reward_type, seed) for seed in range(replications)]
            if workers > 1:
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    runs = list(pool.map(_replicate, jobs, chunksize=8))
            else:
                runs = [_replicate(job) for job in jobs]
            for drop in DROPS:
                delays = [run[f"delay_{drop}"] for run in runs if run[f"delay_{drop}"] is not None]
                rows.append(
                    {
                        "policy": policy_name,
                        "reward_type": reward_type,
                        "drop": drop,
                        "alarm_rate": len(delays) / len(runs),
                        "early_alarm_rate": float(np.mean([run[f"early_{drop}"] for run in runs])),
                        "median_delay": float(np.median(delays)) if delays else None,
                        "rise_alarm_rate": float(np.mean([run["rise_alarm"] for run in runs])),
                    }
                )
    monitor = RewardDriftMonitor()
    return {
        "replications": replications,
        "stable_rewards": STABLE,
        "rewards_after_change": AFTER,
        "monitor": {"warmup": monitor.warmup, "delta": monitor.delta, "threshold": monitor.threshold},
        "rows": rows,
    }
