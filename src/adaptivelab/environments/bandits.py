"""Configurable synthetic bandit environments."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from adaptivelab.environments.base import BanditEnvironment
from adaptivelab.rewards.engine import OFFER_COSTS, PRODUCT_COST_RATE
from adaptivelab.types import StepResult


class BernoulliBandit(BanditEnvironment):
    def __init__(
        self,
        means: list[float] | np.ndarray,
        seed: int = 0,
        horizon: int = 1000,
    ) -> None:
        means_arr = np.asarray(means, dtype=float)
        if np.any((means_arr < 0) | (means_arr > 1)):
            raise ValueError("Bernoulli means must lie in [0, 1]")
        super().__init__(n_arms=len(means_arr), seed=seed, horizon=horizon)
        self.means = means_arr

    def expected_rewards(self, context: np.ndarray | None = None) -> np.ndarray:
        return self.means.copy()

    def sample_reward(self, action: int, context: np.ndarray | None = None) -> float:
        return float(self.rng.random() < self.means[action])


class GaussianBandit(BanditEnvironment):
    def __init__(
        self,
        means: list[float] | np.ndarray,
        std: float = 1.0,
        seed: int = 0,
        horizon: int = 1000,
    ) -> None:
        means_arr = np.asarray(means, dtype=float)
        super().__init__(n_arms=len(means_arr), seed=seed, horizon=horizon)
        self.means = means_arr
        self.std = float(std)

    def expected_rewards(self, context: np.ndarray | None = None) -> np.ndarray:
        return self.means.copy()

    def sample_reward(self, action: int, context: np.ndarray | None = None) -> float:
        return float(self.rng.normal(self.means[action], self.std))


class HeavyTailedBandit(BanditEnvironment):
    """Pareto rewards with configurable tail index."""

    def __init__(
        self,
        scales: list[float] | np.ndarray,
        alpha: float = 1.5,
        seed: int = 0,
        horizon: int = 1000,
    ) -> None:
        scales_arr = np.asarray(scales, dtype=float)
        if alpha <= 1:
            raise ValueError("Pareto alpha must be > 1 for a finite mean")
        super().__init__(n_arms=len(scales_arr), seed=seed, horizon=horizon)
        self.scales = scales_arr
        self.alpha = float(alpha)

    def expected_rewards(self, context: np.ndarray | None = None) -> np.ndarray:
        return self.scales * self.alpha / (self.alpha - 1.0)

    def sample_reward(self, action: int, context: np.ndarray | None = None) -> float:
        return float(self.scales[action] * (1.0 + self.rng.pareto(self.alpha)))


@dataclass
class DriftSchedule:
    kind: str = "stationary"
    change_points: list[int] = field(default_factory=list)
    means_after: list[list[float]] = field(default_factory=list)
    seasonal_period: int = 200
    seasonal_amplitude: float = 0.15
    gradual_slope: float = 0.0


class NonStationaryBandit(BernoulliBandit):
    def __init__(
        self,
        means: list[float] | np.ndarray,
        schedule: DriftSchedule | None = None,
        seed: int = 0,
        horizon: int = 1000,
    ) -> None:
        super().__init__(means=means, seed=seed, horizon=horizon)
        self.base_means = np.asarray(means, dtype=float)
        self.schedule = schedule or DriftSchedule()
        self._change_index = 0

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed)
        self.means = self.base_means.copy()
        self._change_index = 0

    def expected_rewards(self, context: np.ndarray | None = None) -> np.ndarray:
        means = self.means.copy()
        if self.schedule.kind == "seasonal":
            phase = 2 * np.pi * self.t / max(self.schedule.seasonal_period, 1)
            means = np.clip(means + self.schedule.seasonal_amplitude * np.sin(phase), 0.01, 0.99)
        elif self.schedule.kind == "gradual":
            means = np.clip(means + self.schedule.gradual_slope * self.t, 0.01, 0.99)
        return means

    def step(self, action: int, context: np.ndarray | None = None) -> StepResult:
        if (
            self.schedule.kind == "abrupt"
            and self._change_index < len(self.schedule.change_points)
            and self.t >= self.schedule.change_points[self._change_index]
        ):
            self.means = np.asarray(self.schedule.means_after[self._change_index], dtype=float)
            self._change_index += 1
        return super().step(action, context=context)


class DelayedRewardBandit(BernoulliBandit):
    def __init__(
        self,
        means: list[float] | np.ndarray,
        max_delay: int = 5,
        seed: int = 0,
        horizon: int = 1000,
    ) -> None:
        super().__init__(means=means, seed=seed, horizon=horizon)
        self.max_delay = max_delay
        self.pending: deque[tuple[int, int, float, np.ndarray | None]] = deque()

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed)
        self.pending = deque()

    def step(self, action: int, context: np.ndarray | None = None) -> StepResult:
        result = super().step(action, context=context)
        delay = int(self.rng.integers(0, self.max_delay + 1))
        self.pending.append((self.t + delay, action, result.reward, result.context))
        result.info["delay"] = delay
        result.info["observed_reward"] = None
        return result

    def pop_ready_rewards(self) -> list[tuple[int, float, np.ndarray | None]]:
        ready: list[tuple[int, float, np.ndarray | None]] = []
        remaining: deque[tuple[int, int, float, np.ndarray | None]] = deque()
        while self.pending:
            due, action, reward, context = self.pending.popleft()
            if due <= self.t:
                ready.append((action, reward, context))
            else:
                remaining.append((due, action, reward, context))
        self.pending = remaining
        return ready


class BudgetExhausted(RuntimeError):
    """Raised when the next action no longer fits in the budget."""


class BudgetConstrainedBandit(BernoulliBandit):
    def __init__(
        self,
        means: list[float] | np.ndarray,
        costs: list[float] | np.ndarray,
        budget: float,
        seed: int = 0,
        horizon: int = 1000,
    ) -> None:
        super().__init__(means=means, seed=seed, horizon=horizon)
        self.costs = np.asarray(costs, dtype=float)
        self.budget = float(budget)
        self.spent = 0.0

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed)
        self.spent = 0.0

    def step(self, action: int, context: np.ndarray | None = None) -> StepResult:
        cost = float(self.costs[action])
        if self.spent + cost > self.budget + 1e-12:
            raise BudgetExhausted("budget exhausted")
        result = super().step(action, context=context)
        self.spent += cost
        result.info["cost"] = cost
        result.info["spent"] = self.spent
        result.info["remaining_budget"] = self.budget - self.spent
        return result


class ContextualBandit(BanditEnvironment):
    def __init__(
        self,
        n_arms: int = 5,
        context_dim: int = 6,
        seed: int = 0,
        horizon: int = 1000,
        nonlinear: bool = False,
    ) -> None:
        super().__init__(n_arms=n_arms, seed=seed, horizon=horizon)
        self.context_dim = context_dim
        self.nonlinear = nonlinear
        weight_rng = np.random.default_rng(seed + 17)
        self.weights = weight_rng.normal(0.0, 0.6, size=(n_arms, context_dim))
        self._context: np.ndarray | None = None

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed)
        self._context = None

    def context(self) -> np.ndarray | None:
        raw = self.rng.normal(0.0, 1.0, size=self.context_dim)
        raw[0] = 1.0
        self._context = raw
        self._last_context = raw
        return raw

    def expected_rewards(self, context: np.ndarray | None = None) -> np.ndarray:
        if context is None:
            context = self._context
        if context is None:
            raise RuntimeError("context is required")
        # Works for one context or a matrix with one context per row.
        logits = context @ self.weights.T
        if self.nonlinear:
            logits = logits + 0.35 * np.sin(context[..., 1:2] * np.arange(1, self.n_arms + 1))
        probs = 1.0 / (1.0 + np.exp(-logits))
        return np.clip(probs, 0.01, 0.99)

    def sample_reward(self, action: int, context: np.ndarray | None = None) -> float:
        return float(self.rng.random() < self.expected_rewards(context)[action])

    def sample_contexts(self, n: int) -> np.ndarray:
        """n contexts at once, from the same distribution as `context`."""
        contexts = self.rng.normal(0.0, 1.0, size=(n, self.context_dim))
        contexts[:, 0] = 1.0
        return contexts


class InteractionBandit(ContextualBandit):
    """The best arm depends on the sign of a product of two features.

    No linear function of the context can rank the arms, so this is the case where a
    neural reward model has something to gain over LinUCB.
    """

    def __init__(self, seed: int = 0, horizon: int = 1000) -> None:
        super().__init__(n_arms=4, context_dim=5, seed=seed, horizon=horizon)
        self.interaction = np.linspace(-1.5, 1.5, self.n_arms)

    def expected_rewards(self, context: np.ndarray | None = None) -> np.ndarray:
        if context is None:
            context = self._context
        if context is None:
            raise RuntimeError("context is required")
        logits = 0.3 * context @ self.weights.T + self.interaction * context[..., 1:2] * context[..., 2:3]
        return np.clip(1.0 / (1.0 + np.exp(-logits)), 0.01, 0.99)


OFFERS = list(OFFER_COSTS)


class EcommerceOfferEnv(ContextualBandit):
    """Personalised offers with conversion or net-profit rewards.

    Different customers respond to different offers: small carts react to free
    shipping, past campaign responders to a discount, returning frequent buyers to
    a loyalty reward, and recent sign-ups to a coupon. Highly engaged visitors would
    mostly buy anyway, so every offer lifts them less.

    Age and country are left out on purpose. They are not treatment features.
    """

    FEATURES = (
        "bias",
        "device_mobile",
        "tenure",
        "purchase_frequency",
        "historical_spending",
        "cart_value",
        "previous_response",
        "session_activity",
        "returning",
    )
    CART_SCALE = 400.0

    def __init__(
        self,
        seed: int = 0,
        horizon: int = 1000,
        reward_type: str = "net_profit",
    ) -> None:
        if reward_type not in {"conversion", "net_profit"}:
            raise ValueError("the offer simulator supports conversion and net_profit rewards")
        super().__init__(
            n_arms=len(OFFERS), context_dim=len(self.FEATURES), seed=seed, horizon=horizon, nonlinear=True
        )
        self.reward_type = reward_type
        self.feature_names = list(self.FEATURES)
        self.fixed_cost = np.array([OFFER_COSTS[offer]["fixed"] for offer in OFFERS])
        self.cost_rate = np.array([OFFER_COSTS[offer]["rate"] for offer in OFFERS])
        self.product_cost_rate = PRODUCT_COST_RATE

    def context(self) -> np.ndarray | None:
        returning = float(self.rng.random() < 0.62)
        cart = float(np.clip(self.rng.lognormal(4.4, 0.45), 20, self.CART_SCALE))
        ctx = np.array(
            [
                1.0,
                float(self.rng.random() < 0.7),
                float(self.rng.integers(1, 1200)) / 1200.0,
                float(self.rng.integers(0, 20)) / 20.0,
                float(np.clip(self.rng.lognormal(5.0, 0.6), 10, 4000) / 4000.0),
                cart / self.CART_SCALE,
                float(self.rng.random()),
                float(self.rng.random()),
                returning,
            ],
            dtype=float,
        )
        self._context = ctx
        self._last_context = ctx
        return ctx

    def conversion_probs(self, context: np.ndarray) -> np.ndarray:
        x = dict(zip(self.FEATURES, context, strict=True))
        base = 0.06 + 0.08 * x["returning"] + 0.08 * x["purchase_frequency"] + 0.10 * x["session_activity"]
        lifts = np.array(
            [
                0.0,
                0.16 - 0.40 * x["cart_value"],
                0.02 + 0.14 * x["previous_response"],
                0.01 + 0.06 * x["returning"] + 0.09 * x["purchase_frequency"],
                0.01 + 0.12 * (1.0 - x["tenure"]),
            ]
        )
        persuadable = 1.0 - 0.8 * x["session_activity"]
        return np.clip(base + lifts * persuadable, 0.01, 0.95)

    def _profit_if_converted(self, context: np.ndarray) -> np.ndarray:
        cart = float(context[self.FEATURES.index("cart_value")]) * self.CART_SCALE
        return cart * (1.0 - self.product_cost_rate) - (self.fixed_cost + self.cost_rate * cart)

    def _resolve(self, context: np.ndarray | None) -> np.ndarray:
        context = self._context if context is None else context
        if context is None:
            raise RuntimeError("context is required")
        return context

    def expected_rewards(self, context: np.ndarray | None = None) -> np.ndarray:
        context = self._resolve(context)
        conversion = self.conversion_probs(context)
        if self.reward_type == "conversion":
            return conversion
        return conversion * self._profit_if_converted(context)

    def sample_reward(self, action: int, context: np.ndarray | None = None) -> float:
        context = self._resolve(context)
        converted = bool(self.rng.random() < self.conversion_probs(context)[action])
        if self.reward_type == "conversion":
            return float(converted)
        return float(self._profit_if_converted(context)[action]) if converted else 0.0


class NewsRecommendationEnv(ContextualBandit):
    """A larger `ContextualBandit`: six arms and eight features. It does not use news data."""

    def __init__(self, seed: int = 0, horizon: int = 1000) -> None:
        super().__init__(n_arms=6, context_dim=8, seed=seed, horizon=horizon, nonlinear=True)
