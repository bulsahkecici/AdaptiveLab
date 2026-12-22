"""Error rates of the rollout and guardrail rules.

Both look at the data again after every outcome, so their real error rates cannot be read off
a table. This study feeds them outcomes with a known truth and counts.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from adaptivelab.safety.guardrails import GuardrailConfig, GuardrailEngine
from adaptivelab.serving.rollout import CANDIDATE, StagedRollout

CONVERSION = 0.24
EFFECTS = (0.1, 0.0, -0.1, -0.2, -0.5)
MAX_CUSTOMERS = 30_000
CHECK_EVERY = 100
# True rate as a multiple of the limit.
GUARDRAIL_RATES = (2.0, 1.5, 1.0, 0.5, 0.25)
GUARDRAIL_OUTCOMES = 5000


def _outcomes(rng: np.random.Generator, reward: str, size: int) -> tuple[np.ndarray, np.ndarray]:
    """A uniform draw that decides on the sale, and what a sale is worth."""
    value = np.ones(size) if reward == "conversion" else rng.lognormal(3.5, 0.6, size)
    return rng.random(size), value


def _rollout(job: tuple[str, float, int]) -> tuple[str, int, int]:
    reward, effect, seed = job
    rng = np.random.default_rng([seed, 11])
    rollout = StagedRollout(f"study-{seed}")
    rollout._start_stage("canary")
    draw, value = _outcomes(rng, reward, MAX_CUSTOMERS)
    exposed = 0
    for i in range(MAX_CUSTOMERS):
        variant = rollout.assign(str(i))
        exposed += variant == CANDIDATE
        rate = CONVERSION * (1 + effect if variant == CANDIDATE else 1.0)
        if rollout.record_outcome(variant, float(value[i]) if draw[i] < rate else 0.0):
            return "rolled_back", i + 1, exposed
        if (i + 1) % CHECK_EVERY == 0 and rollout.gate()["passed"] and rollout.advance() == "completed":
            return "completed", i + 1, exposed
    return "undecided", MAX_CUSTOMERS, exposed


def _guardrail(job: tuple[float, int]) -> int | None:
    multiple, seed = job
    engine = GuardrailEngine(GuardrailConfig())
    sales = np.random.default_rng([seed, 12]).random(GUARDRAIL_OUTCOMES) < multiple * engine.config.min_conversion
    for i, sold in enumerate(sales):
        if engine.record_reward(bool(sold), None):
            return i + 1
    return None


def run_rollout_validation(replications: int = 400, workers: int = 1) -> dict[str, Any]:
    settings = [(reward, effect) for reward in ("conversion", "net_profit") for effect in EFFECTS]
    rollout_jobs = [(reward, effect, seed) for reward, effect in settings for seed in range(replications)]
    guard_jobs = [(multiple, seed) for multiple in GUARDRAIL_RATES for seed in range(replications)]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            rollouts = list(pool.map(_rollout, rollout_jobs, chunksize=10))
            trips = list(pool.map(_guardrail, guard_jobs, chunksize=10))
    else:
        rollouts, trips = [_rollout(job) for job in rollout_jobs], [_guardrail(job) for job in guard_jobs]
    rows = []
    for i, (reward, effect) in enumerate(settings):
        runs = rollouts[i * replications : (i + 1) * replications]
        rows.append(
            {
                "reward": reward,
                "effect": effect,
                **{end: sum(run[0] == end for run in runs) / replications for end in ("completed", "rolled_back", "undecided")},
                "median_customers": float(np.median([run[1] for run in runs])),
                "median_exposed": float(np.median([run[2] for run in runs])),
            }
        )
    guardrails = []
    for i, multiple in enumerate(GUARDRAIL_RATES):
        found = trips[i * replications : (i + 1) * replications]
        delays = [t for t in found if t is not None]
        guardrails.append(
            {
                "rate_over_limit": multiple,
                "trip_rate": len(delays) / replications,
                "median_outcomes": float(np.median(delays)) if delays else None,
            }
        )
    return {
        "replications": replications,
        "baseline_conversion": CONVERSION,
        "max_customers": MAX_CUSTOMERS,
        "check_every": CHECK_EVERY,
        "guardrail_outcomes": GUARDRAIL_OUTCOMES,
        "conversion_limit": GuardrailConfig().min_conversion,
        "rollout": rows,
        "guardrail": guardrails,
    }
