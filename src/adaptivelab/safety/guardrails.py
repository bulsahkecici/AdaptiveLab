"""Runtime guardrails. Each one changes what is served.

- Kill switch: everyone gets the fallback offer.
- Budget: an offer that no longer fits is replaced by the fallback.
- Exploration: every allowed offer keeps a minimum probability.
- Conversion and net profit: an experiment that is clearly below its limit is tripped.
- Latency: slow decisions trip all experiments, because they share one process.

A tripped experiment serves the fallback until someone resets it.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field, fields
from typing import Any

import numpy as np
from scipy import stats

# Rates from a handful of customers say nothing, so rate checks wait for this many.
MIN_SAMPLE = 50
# The check runs after every outcome, so one look has to be much stricter than 5%.
TRIP_LEVEL = 0.001
ALL_EXPERIMENTS = "*"
# Reasons that replace the policy altogether. A budget block only removes some offers.
STOP_REASONS = ("kill_switch", "conversion", "net_profit", "latency")


@dataclass
class GuardrailConfig:
    max_discount_budget: float = 5000.0
    min_exploration_rate: float = 0.05
    min_conversion: float = 0.02
    min_net_profit: float = -1.0
    max_latency_ms: float = 250.0
    kill_switch: bool = False
    fallback_action: str = "no_discount"


@dataclass
class OutcomeStats:
    conversions: int = 0
    conversions_known: int = 0
    profit: float = 0.0
    profit_squares: float = 0.0
    profits_known: int = 0

    def breach(self, config: GuardrailConfig) -> str | None:
        """The limit this experiment is clearly below, if any."""
        n = self.conversions_known
        if n >= MIN_SAMPLE and stats.binom.cdf(self.conversions, n, config.min_conversion) < TRIP_LEVEL:
            return "conversion"
        n = self.profits_known
        if n >= MIN_SAMPLE:
            mean = self.profit / n
            variance = max(self.profit_squares / n - mean**2, 0.0) * n / (n - 1)
            if mean + stats.norm.isf(TRIP_LEVEL) * np.sqrt(variance / n) < config.min_net_profit:
                return "net_profit"
        return None


@dataclass
class GuardrailState:
    spent: float = 0.0
    decisions: int = 0
    explorations: int = 0
    budget_short: bool = False
    latencies_ms: deque[float] = field(default_factory=lambda: deque(maxlen=1000))
    exposures: dict[str, int] = field(default_factory=dict)
    outcomes: dict[str, OutcomeStats] = field(default_factory=dict)
    tripped: dict[str, str] = field(default_factory=dict)

    def total(self, name: str) -> float:
        return sum(getattr(row, name) for row in self.outcomes.values())


class GuardrailEngine:
    def __init__(self, config: GuardrailConfig | None = None) -> None:
        self.config = config or GuardrailConfig()
        self.state = GuardrailState()

    def stopped(self, experiment: str = "") -> str | None:
        """Why the policy may not serve at all, or None."""
        if self.config.kill_switch:
            return "kill_switch"
        return self.state.tripped.get(ALL_EXPERIMENTS) or self.state.tripped.get(experiment)

    def check_action(self, action: str, cost: float, experiment: str = "") -> tuple[bool, str]:
        reason = self.stopped(experiment)
        if reason is not None:
            return False, reason
        if self.state.spent + cost > self.config.max_discount_budget:
            return False, "budget"
        return True, "ok"

    def record_decision(self, action: str, exploration: bool, latency_ms: float, cost: float) -> str | None:
        """Count a served decision. Returns "latency" when this one trips the limit."""
        self.state.decisions += 1
        self.state.explorations += int(exploration)
        self.state.spent += cost
        self.state.latencies_ms.append(latency_ms)
        self.state.exposures[action] = self.state.exposures.get(action, 0) + 1
        if len(self.state.latencies_ms) < MIN_SAMPLE or self.p95_latency() <= self.config.max_latency_ms:
            return None
        return self._trip(ALL_EXPERIMENTS, "latency")

    def record_reward(self, conversion: bool | None, profit: float | None, experiment: str = "") -> str | None:
        """Count an outcome. None means the experiment does not measure it, which is not a zero.

        Returns the reason when this outcome trips the experiment.
        """
        row = self.state.outcomes.setdefault(experiment, OutcomeStats())
        if conversion is not None:
            row.conversions_known += 1
            row.conversions += int(conversion)
        if profit is not None:
            row.profits_known += 1
            row.profit += profit
            row.profit_squares += profit**2
        reason = row.breach(self.config)
        return self._trip(experiment, reason) if reason else None

    def _trip(self, scope: str, reason: str) -> str | None:
        if scope in self.state.tripped:
            return None
        self.state.tripped[scope] = reason
        return reason

    def reset(self, scope: str) -> None:
        """Let an experiment serve again. Its counters start over, or it would trip at once."""
        self.state.tripped.pop(scope, None)
        self.state.outcomes.pop(scope, None)
        if scope == ALL_EXPERIMENTS:
            self.state.latencies_ms.clear()

    def p95_latency(self) -> float:
        if not self.state.latencies_ms:
            return 0.0
        ordered = sorted(self.state.latencies_ms)
        return ordered[int(0.95 * (len(ordered) - 1))]

    def status(self) -> dict[str, Any]:
        state = self.state
        known = state.total("conversions_known")
        breaches = {*state.tripped.values()}
        if self.config.kill_switch:
            breaches.add("kill_switch")
        if state.budget_short:
            breaches.add("budget")
        return {
            "ok": not breaches,
            "breaches": sorted(breaches),
            "tripped": dict(state.tripped),
            "spent": state.spent,
            "budget_left": max(self.config.max_discount_budget - state.spent, 0.0),
            "exploration_rate": state.explorations / max(state.decisions, 1),
            "conversion": state.total("conversions") / known if known else None,
            "p95_latency_ms": self.p95_latency(),
            "fallback_action": self.config.fallback_action,
            "limits": asdict(self.config),
        }

    def state_dict(self) -> dict[str, Any]:
        state = asdict(self.state)
        state["latencies_ms"] = list(self.state.latencies_ms)
        return {"config": asdict(self.config), "state": state}

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        self.config = GuardrailConfig(**payload["config"])
        values = {f.name: payload["state"][f.name] for f in fields(GuardrailState)}
        values["latencies_ms"] = deque(values["latencies_ms"], maxlen=1000)
        values["outcomes"] = {name: OutcomeStats(**row) for name, row in values["outcomes"].items()}
        self.state = GuardrailState(**values)


def executed_probabilities(probabilities: np.ndarray, allowed: np.ndarray, fallback: int) -> np.ndarray:
    """Action distribution after blocked offers are replaced by the fallback.

    The fallback is served when the policy picks it and also whenever a blocked offer
    is picked, so its logged propensity has to include that mass.
    """
    allowed = np.asarray(allowed, dtype=bool)
    executed = np.where(allowed, probabilities, 0.0)
    executed[fallback] = float(probabilities[fallback]) + float(
        sum(p for i, p in enumerate(probabilities) if not allowed[i] and i != fallback)
    )
    return executed / executed.sum()


def with_exploration_floor(
    action: int, probabilities: np.ndarray, allowed: np.ndarray, rate: float, rng: np.random.Generator
) -> tuple[int, np.ndarray, bool]:
    """Give every allowed offer at least probability ``rate / k``.

    A policy that already explores that much is left alone. Otherwise a share ``rate`` of
    decisions is drawn uniformly. The returned probabilities describe the mixture, so the
    log supports off-policy evaluation even when the policy itself is deterministic.
    """
    allowed = np.asarray(allowed, dtype=bool)
    k = int(allowed.sum())
    if k < 2 or probabilities[allowed].min() >= rate / k - 1e-12:
        return action, probabilities, False
    mixed = (1.0 - rate) * probabilities + rate * allowed / k
    if rng.random() < rate:
        return int(rng.choice(np.flatnonzero(allowed))), mixed, True
    return action, mixed, False
