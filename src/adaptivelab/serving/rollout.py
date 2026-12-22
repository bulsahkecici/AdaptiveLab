"""Validation and staged rollout of a policy that should replace the serving one.

The API and the rehearsal use the same code. A candidate first has to pass `validate_policy`
in the simulator and `offline_evaluation` on the log of the experiment. It then goes through
three live stages:

- shadow: it decides for every customer, but nothing it picks is served
- canary: it serves 10% of customers. This stage is there to catch a bad policy early
- ramp: it serves half. This stage measures whether it is good enough

Customers are assigned by a hash of their id, so a returning customer keeps the same policy.
Both policies learn from every outcome. The comparison is therefore about how they decide,
not about how much data each has seen.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import stats

from adaptivelab.environments.bandits import OFFERS, EcommerceOfferEnv
from adaptivelab.evaluation.benchmark import mean_interval
from adaptivelab.monitoring.drift import RewardDriftMonitor
from adaptivelab.off_policy.estimators import LoggedBanditData, estimate_with_intervals
from adaptivelab.policies.base import Policy
from adaptivelab.policies.registry import POLICY_CATALOG, make_policy
from adaptivelab.rewards.engine import MONEY_REWARD_TYPES
from adaptivelab.safety.guardrails import GuardrailConfig, GuardrailEngine, executed_probabilities

SHARES = {"shadow": 0.0, "canary": 0.1, "ramp": 0.5}
STAGES = tuple(SHARES)
FINISHED = ("completed", "rolled_back")
CHAMPION, CANDIDATE = "champion", "candidate"
MIN_LOG = 200
MIN_EFFECTIVE_ROWS = 50
# Rejecting on past data alone needs strong evidence: 1 in 200 for an equal policy.
OFFLINE_Z = 2.58
# Automatic rollback looks after every outcome, so one look has to be strict.
ROLLBACK_Z = float(stats.norm.isf(0.0005))
ROLLBACK_MIN = 50


class GateClosed(ValueError):
    """The rollout may not move on yet."""


@dataclass
class Tally:
    n: int = 0
    total: float = 0.0
    squares: float = 0.0

    def add(self, value: float) -> None:
        self.n += 1
        self.total += value
        self.squares += value**2

    @property
    def mean(self) -> float:
        return self.total / self.n if self.n else 0.0

    @property
    def squared_error(self) -> float:
        """Squared standard error of the mean."""
        if self.n < 2:
            return float("inf")
        return max(self.squares / self.n - self.mean**2, 0.0) / (self.n - 1)


class StagedRollout:
    """State machine of one rollout. It holds counts and rules, never the policies."""

    def __init__(self, key: str, margin: float = 0.2, min_outcomes: int = 200, max_latency_ms: float = 250.0) -> None:
        self.key = key
        self.margin = margin
        self.min_outcomes = min_outcomes
        self.max_latency_ms = max_latency_ms
        self.stage = "shadow"
        self.reason: str | None = None
        self.history: list[dict[str, Any]] = []
        self._start_stage("shadow")

    def _start_stage(self, stage: str) -> None:
        self.stage = stage
        self.tallies = {CHAMPION: Tally(), CANDIDATE: Tally()}
        self.latencies_ms: list[float] = []

    @property
    def active(self) -> bool:
        return self.stage not in FINISHED

    def assign(self, user_id: str) -> str:
        digest = hashlib.sha256(f"{self.key}:{user_id}".encode()).digest()
        return CANDIDATE if int.from_bytes(digest[:8]) / 2**64 < SHARES.get(self.stage, 0.0) else CHAMPION

    def record_latency(self, latency_ms: float) -> None:
        self.latencies_ms = [*self.latencies_ms[-499:], latency_ms]

    def record_outcome(self, variant: str, reward: float) -> bool:
        """Count an outcome. True means the candidate is clearly worse and was rolled back."""
        self.tallies[variant].add(reward)
        if self.stage == "shadow" or min(t.n for t in self.tallies.values()) < ROLLBACK_MIN:
            return False
        # The pooled variance. A small group with few sales would understate its own.
        a, b = self.tallies[CANDIDATE], self.tallies[CHAMPION]
        n = a.n + b.n
        variance = max((a.squares + b.squares) / n - ((a.total + b.total) / n) ** 2, 0.0)
        if a.mean - b.mean + ROLLBACK_Z * np.sqrt(variance * (1 / a.n + 1 / b.n)) < 0:
            self.roll_back("the candidate earns clearly less than the current policy")
            return True
        return False

    def difference(self) -> tuple[float, float]:
        """Mean reward of the candidate minus the current policy, with its standard error."""
        a, b = self.tallies[CANDIDATE], self.tallies[CHAMPION]
        return a.mean - b.mean, float(np.sqrt(a.squared_error + b.squared_error))

    def gate(self) -> dict[str, Any]:
        """What the current stage has measured, and why it may or may not move on."""
        candidate, champion = self.tallies[CANDIDATE], self.tallies[CHAMPION]
        measured: dict[str, Any] = {"candidate_outcomes": candidate.n, "champion_outcomes": champion.n}
        blockers = []
        if not self.active:
            blockers.append(f"the rollout is {self.stage}")
        elif self.stage == "shadow":
            p95 = float(np.percentile(self.latencies_ms, 95)) if self.latencies_ms else 0.0
            measured |= {"p95_latency_ms": p95}
            if champion.n < self.min_outcomes:
                blockers.append(f"{champion.n} of {self.min_outcomes} outcomes observed")
            if p95 > self.max_latency_ms:
                blockers.append(f"p95 latency is {p95:.0f} ms, the limit is {self.max_latency_ms:.0f} ms")
        else:
            seen = min(candidate.n, champion.n)
            if seen < self.min_outcomes:
                blockers.append(f"{seen} of {self.min_outcomes} outcomes observed for the smaller group")
            else:
                difference, error = self.difference()
                low, high = difference - 1.96 * error, difference + 1.96 * error
                allowed = -self.margin * abs(champion.mean)
                measured |= {
                    "candidate_mean": candidate.mean, "champion_mean": champion.mean,
                    "difference": [difference, low, high], "largest_allowed_loss": allowed,
                }  # fmt: skip
                if self.stage == "canary" and high < 0:
                    blockers.append("the candidate earns less than the current policy")
                if self.stage == "ramp" and low < allowed:
                    blockers.append(f"a loss of more than {self.margin:.0%} cannot be ruled out yet")
        return {"stage": self.stage, "passed": not blockers, "blockers": blockers, "measured": measured}

    def advance(self) -> str:
        """Move to the next stage, or raise GateClosed with the reasons."""
        gate = self.gate()
        if not gate["passed"]:
            raise GateClosed("; ".join(gate["blockers"]))
        self.history.append(gate)
        following = STAGES.index(self.stage) + 1
        self._start_stage(STAGES[following] if following < len(STAGES) else "completed")
        return self.stage

    def roll_back(self, reason: str) -> None:
        self.history.append(self.gate())
        self.stage, self.reason = "rolled_back", reason

    def state_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "tallies": {name: asdict(tally) for name, tally in self.tallies.items()}}

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> StagedRollout:
        rollout = cls(state["key"])
        rollout.__dict__.update(state)
        rollout.tallies = {name: Tally(**tally) for name, tally in state["tallies"].items()}
        return rollout


# --- checks before any customer is involved -------------------------------------


def _new_policy(name: str, context_dim: int, seed: int) -> Policy:
    return make_policy(name, len(OFFERS), seed=seed, context_dim=context_dim if _contextual(name) else None)


def _contextual(name: str) -> bool:
    return bool(POLICY_CATALOG[name].get("contextual", False))


def simulator_reward(reward_type: str) -> str:
    """The offer simulator pays in sales or in net profit. Other money rewards use the latter."""
    return "net_profit" if reward_type in MONEY_REWARD_TYPES else "conversion"


def synthetic_validation(name: str, reward_type: str, seeds: int = 20, customers: int = 3000) -> dict[str, Any]:
    """The policy has to beat random offers on simulated customers."""
    gains = []
    for seed in range(seeds):
        env = EcommerceOfferEnv(seed=seed, horizon=customers, reward_type=simulator_reward(reward_type))
        env.reset(seed)
        policy = _new_policy(name, env.context_dim, seed)
        gain = 0.0
        for _ in range(customers):
            context = env.context()
            action = policy.select(context).action
            step = env.step(action, context=context)
            policy.update(action, step.reward, context)
            gain += step.expected_reward - float(env.expected_rewards(context).mean())
        gains.append(gain / customers)
    mean, low, high = mean_interval(np.array(gains))
    return {
        "passed": low > 0,
        "gain_over_random": [mean, low, high],
        "runs": seeds,
        "customers": customers,
        "simulated_reward": simulator_reward(reward_type),
    }


def guardrail_validation(name: str, reward_type: str, customers: int = 300) -> dict[str, Any]:
    """The policy has to keep working while offers are blocked, and after its state is reloaded."""
    env = EcommerceOfferEnv(seed=1, horizon=customers, reward_type=simulator_reward(reward_type))
    env.reset(1)
    policy = _new_policy(name, env.context_dim, 1)
    engine = GuardrailEngine(GuardrailConfig(max_discount_budget=10.0))
    fallback = OFFERS.index(engine.config.fallback_action)
    valid, blocked_served = True, 0
    for i in range(customers):
        engine.config.kill_switch = i >= customers * 2 // 3
        context = env.context()
        decision = policy.select(context)
        allowed = np.array([engine.check_action(offer, 0.0 if offer == OFFERS[fallback] else 5.0)[0] for offer in OFFERS])
        action = decision.action if allowed[decision.action] else fallback
        executed = executed_probabilities(decision.probabilities, allowed, fallback)
        valid = valid and bool(np.isfinite(executed).all() and np.isclose(executed.sum(), 1.0) and executed[action] > 0)
        blocked_served += int(action != fallback and engine.config.kill_switch)
        engine.record_decision(OFFERS[action], decision.exploration, 1.0, 0.0 if action == fallback else 5.0)
        policy.update(action, env.step(action, context=context).reward, context)
    copy = _new_policy(name, env.context_dim, 1)
    copy.load_state_dict(policy.state_dict())
    contexts = [env.context() for _ in range(20)]
    same = all(policy.select(c).action == copy.select(c).action for c in contexts)
    within_budget = engine.state.spent <= engine.config.max_discount_budget
    return {
        "passed": bool(valid and same and within_budget and blocked_served == 0),
        "valid_probabilities": valid,
        "stayed_within_budget": within_budget,
        "offers_served_after_kill_switch": blocked_served,
        "same_decisions_after_reload": same,
    }


def validate_policy(name: str, reward_type: str) -> dict[str, Any]:
    checks = {
        "synthetic_validation": synthetic_validation(name, reward_type),
        "guardrail_validation": guardrail_validation(name, reward_type),
    }
    return {"passed": all(check["passed"] for check in checks.values()), "reward_type": reward_type, "checks": checks}


@dataclass
class LoggedDecision:
    context: np.ndarray | None
    action: int
    reward: float
    probability: float


def train_on_log(policy: Policy, log: list[LoggedDecision]) -> None:
    for row in log:
        policy.update(row.action, row.reward, row.context)


def offline_evaluation(build: Callable[[], Policy], log: list[LoggedDecision]) -> dict[str, Any]:
    """Estimate the candidate's reward from decisions the current policy already made.

    The candidate learns from the first half of the log and is scored on the second. This check
    can only reject. It does so when the candidate looks clearly worse than what was served.
    When the log holds too few of the offers the candidate would pick, the result is
    inconclusive and the live stages have to decide.
    """
    if len(log) < MIN_LOG:
        return {"passed": False, "conclusive": False, "reason": f"{len(log)} of {MIN_LOG} logged outcomes available"}
    half = len(log) // 2
    policy = build()
    train_on_log(policy, log[:half])
    scored = log[half:]
    target = np.vstack([policy.action_probabilities(row.context) for row in scored])
    data = LoggedBanditData(
        np.zeros((len(scored), 1)),
        np.array([row.action for row in scored]),
        np.array([row.reward for row in scored]),
        np.array([row.probability for row in scored]),
        len(OFFERS),
    )
    weights = target[np.arange(len(scored)), data.actions] / data.propensities
    too_few = {"passed": True, "conclusive": False, "reason": "the log holds too few of the offers this policy would pick"}
    if not weights.any():
        return {**too_few, "rows": len(scored), "effective_rows": 0.0}
    estimate = estimate_with_intervals(data, target)["snips"]
    effective = float(weights.sum() ** 2 / max((weights**2).sum(), 1e-12))
    served = float(data.rewards.mean())
    # With few effective rows the usual interval is too narrow, so the larger error counts.
    error = max((estimate["high"] - estimate["low"]) / 3.92, float(data.rewards.std()) / np.sqrt(max(effective, 1e-12)))
    result = {
        "estimate": [float(estimate["value"] + z * error) for z in (0.0, -1.96, 1.96)],
        "served_mean": served,
        "rows": len(scored),
        "effective_rows": effective,
    }
    if effective < MIN_EFFECTIVE_ROWS:
        return {**result, **too_few}
    if estimate["value"] + OFFLINE_Z * error < served:
        return {**result, "passed": False, "conclusive": True, "reason": "it looks clearly worse than the current policy"}
    return {**result, "passed": True, "conclusive": True}


# --- rehearsal --------------------------------------------------------------------


def rehearse(
    candidate: str, champion: str = "linucb_epsilon", reward_type: str = "net_profit", seed: int = 0, max_customers: int = 20_000
) -> dict[str, Any]:
    """Run the whole path on simulated customers. A failed stage stops it."""
    names = [
        "offline_evaluation", "synthetic_validation", "guardrail_validation",
        "shadow_mode", "canary", "controlled_rollout", "monitoring",
    ]  # fmt: skip
    results: dict[str, dict[str, Any]] = {}

    def report(completed: bool) -> dict[str, Any]:
        stages = [{"name": name, "status": "not_run", **results.get(name, {})} for name in names]
        return {
            "mode": "local_simulator", "production_deployment": False, "candidate": candidate,
            "champion": champion, "reward_type": reward_type, "completed": completed, "stages": stages,
        }  # fmt: skip

    def finish(name: str, result: dict[str, Any]) -> bool:
        status = "failed" if not result["passed"] else "passed" if result.get("conclusive", True) else "inconclusive"
        results[name] = {**result, "status": status}
        return bool(result["passed"])

    env = EcommerceOfferEnv(seed=seed, reward_type=simulator_reward(reward_type))
    env.reset(seed)
    luck = np.random.default_rng([seed, 5])
    policies = {CHAMPION: _new_policy(champion, env.context_dim, seed), CANDIDATE: _new_policy(candidate, env.context_dim, seed + 1)}
    monitor = RewardDriftMonitor()
    customer = 0

    def serve(rollout: StagedRollout | None, lost_sales: float = 0.0) -> LoggedDecision:
        nonlocal customer
        customer += 1
        context = env.context()
        variant = rollout.assign(str(customer)) if rollout is not None else CHAMPION
        decision = policies[variant].select(context)
        reward = env.step(decision.action, context=context).reward
        reward = 0.0 if luck.random() < lost_sales else reward
        for policy in policies.values():
            policy.update(decision.action, reward, context)
        if rollout is not None and rollout.active:
            rollout.record_latency(0.0)
            rollout.record_outcome(variant, reward)
        return LoggedDecision(context, decision.action, reward, decision.probability)

    log = [serve(None) for _ in range(1000)]
    if not finish("offline_evaluation", offline_evaluation(lambda: _new_policy(candidate, env.context_dim, seed + 1), log)):
        return report(False)
    if not finish("synthetic_validation", synthetic_validation(candidate, reward_type)):
        return report(False)
    if not finish("guardrail_validation", guardrail_validation(candidate, reward_type)):
        return report(False)
    rollout = StagedRollout(f"rehearsal-{seed}")
    for name in ("shadow_mode", "canary", "controlled_rollout"):
        start = customer
        gate = rollout.gate()
        while rollout.active and not gate["passed"] and customer - start < max_customers:
            for _ in range(500):
                serve(rollout)
            gate = rollout.gate()
        outcome = {"passed": rollout.active and gate["passed"], "customers": customer - start, **gate["measured"]}
        if not outcome["passed"]:
            outcome["reason"] = rollout.reason or "; ".join(gate["blockers"])
        if not finish(name, outcome):
            return report(False)
        rollout.advance()
    policies[CHAMPION] = policies[CANDIDATE]
    del policies[CANDIDATE]
    for _ in range(500):
        monitor.update(serve(None).reward)
    early = sum(alarm["direction"] == "drop" for alarm in monitor.alarms)
    delay = None
    for i in range(1, 1001):
        alert = monitor.update(serve(None, lost_sales=0.7).reward)
        if alert.detected and alert.direction == "drop":
            delay = i
            break
    finish("monitoring", {"passed": delay is not None and early == 0, "false_drop_alarms": early, "customers_until_70_percent_drop_was_noticed": delay})
    return report(bool(results["monitoring"]["passed"]))
