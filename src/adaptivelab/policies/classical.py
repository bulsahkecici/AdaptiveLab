"""Classical multi-armed bandit policies."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import kl_div

from adaptivelab.policies.base import Policy, is_exploring
from adaptivelab.types import Decision


def monte_carlo_win_rates(rng: np.random.Generator, means: np.ndarray, stds: np.ndarray, samples: int) -> np.ndarray:
    """How often each arm has the largest of independent normal draws. Never exactly zero, unless no arm varies."""
    draws = rng.normal(means, stds, size=(samples, len(means)))
    if not np.any(stds):
        return tie_probabilities(means)
    wins = np.bincount(np.argmax(draws, axis=1), minlength=len(means)).astype(float)
    probs = (wins + 1e-6) / (wins.sum() + 1e-6 * len(means))
    return probs / probs.sum()


def _is_best(values: np.ndarray) -> np.ndarray:
    return np.isclose(values, np.max(values))


def _argmax_random_tie(values: np.ndarray, rng: np.random.Generator) -> int:
    return int(rng.choice(np.flatnonzero(_is_best(values))))


def tie_probabilities(values: np.ndarray, epsilon: float = 0.0) -> np.ndarray:
    """Action probabilities when `_argmax_random_tie` picks the arm, with optional epsilon exploration.

    Tied arms share the greedy probability. Logging 1 for the arm that won the draw would
    claim more certainty than the policy had.
    """
    best = _is_best(values)
    return epsilon / len(values) + (1.0 - epsilon) * best / best.sum()


def epsilon_draw(greedy: int, n_arms: int, epsilon: float, rng: np.random.Generator) -> int:
    """The greedy arm with probability 1 - epsilon, otherwise any arm."""
    probs = np.full(n_arms, epsilon / n_arms)
    probs[greedy] += 1.0 - epsilon
    return int(rng.choice(n_arms, p=probs))


class RandomAllocation(Policy):
    name = "random"

    def select(self, context: np.ndarray | None = None) -> Decision:
        probs = np.full(self.n_arms, 1.0 / self.n_arms)
        action = int(self.rng.choice(self.n_arms, p=probs))
        return Decision(action, float(probs[action]), 0.0, True, probs, np.zeros(self.n_arms), reason="random")

    def update(self, action: int, reward: float, context: np.ndarray | None = None) -> None:
        self._validate_action(action)
        self.t += 1


class FixedEqualAllocation(Policy):
    name = "equal"

    def __init__(self, n_arms: int, seed: int = 0) -> None:
        super().__init__(n_arms, seed)
        self.cursor = 0

    def select(self, context: np.ndarray | None = None) -> Decision:
        action = self.cursor % self.n_arms
        self.cursor += 1
        probs = self._one_hot_probs(action)
        return Decision(action, 1.0, 0.0, True, probs, np.zeros(self.n_arms), reason="round_robin")

    def update(self, action: int, reward: float, context: np.ndarray | None = None) -> None:
        self._validate_action(action)
        self.t += 1

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state["cursor"] = self.cursor
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        super().load_state_dict(state)
        self.cursor = int(state.get("cursor", 0))


class _SampleAveragePolicy(Policy):
    def __init__(self, n_arms: int, seed: int = 0) -> None:
        super().__init__(n_arms, seed)
        self.counts = np.zeros(n_arms, dtype=float)
        self.sums = np.zeros(n_arms, dtype=float)

    def means(self) -> np.ndarray:
        means = np.zeros(self.n_arms, dtype=float)
        seen = self.counts > 0
        means[seen] = self.sums[seen] / self.counts[seen]
        return means

    def update(self, action: int, reward: float, context: np.ndarray | None = None) -> None:
        self._validate_action(action)
        self.counts[action] += 1
        self.sums[action] += reward
        self.t += 1

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state["counts"] = self.counts.tolist()
        state["sums"] = self.sums.tolist()
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        super().load_state_dict(state)
        self.counts = np.asarray(state["counts"], dtype=float)
        self.sums = np.asarray(state["sums"], dtype=float)


class Greedy(_SampleAveragePolicy):
    name = "greedy"

    def select(self, context: np.ndarray | None = None) -> Decision:
        unseen = np.flatnonzero(self.counts == 0)
        if len(unseen):
            action = int(unseen[0])
            probs = self._one_hot_probs(action)
            return Decision(action, 1.0, float(self.means()[action]), True, probs, self.means(), reason="cold_start")
        means = self.means()
        action = _argmax_random_tie(means, self.rng)
        probs = tie_probabilities(means)
        return Decision(action, float(probs[action]), float(means[action]), False, probs, means)


class ExploreThenCommit(_SampleAveragePolicy):
    name = "explore_then_commit"

    def __init__(self, n_arms: int, seed: int = 0, explore_per_arm: int = 20) -> None:
        super().__init__(n_arms, seed)
        self.explore_per_arm = explore_per_arm
        self.committed: int | None = None

    def select(self, context: np.ndarray | None = None) -> Decision:
        if self.committed is None:
            unfinished = np.flatnonzero(self.counts < self.explore_per_arm)
            if len(unfinished):
                action = int(unfinished[0])
                return Decision(action, 1.0, float(self.means()[action]), True, self._one_hot_probs(action), self.means(), reason="explore")
            means = self.means()
            action = self.committed = _argmax_random_tie(means, self.rng)
            probs = tie_probabilities(means)
            return Decision(action, float(probs[action]), float(means[action]), False, probs, means)
        action = self.committed
        means = self.means()
        return Decision(action, 1.0, float(means[action]), False, self._one_hot_probs(action), means)

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state["committed"] = self.committed
        state["explore_per_arm"] = self.explore_per_arm
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        super().load_state_dict(state)
        self.committed = state.get("committed")
        self.explore_per_arm = int(state.get("explore_per_arm", self.explore_per_arm))


class EpsilonGreedy(_SampleAveragePolicy):
    name = "epsilon_greedy"

    def __init__(
        self,
        n_arms: int,
        seed: int = 0,
        epsilon: float = 0.1,
        decay: float | None = None,
    ) -> None:
        super().__init__(n_arms, seed)
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
        self.epsilon = epsilon
        self.decay = decay
        if decay is not None:
            self.name = "decaying_epsilon_greedy"

    def current_epsilon(self) -> float:
        if self.decay is None:
            return self.epsilon
        return float(self.epsilon / (1.0 + self.decay * self.t))

    def select(self, context: np.ndarray | None = None) -> Decision:
        eps = self.current_epsilon()
        means = self.means()
        greedy = _argmax_random_tie(means, self.rng) if self.t else int(self.rng.integers(self.n_arms))
        action = epsilon_draw(greedy, self.n_arms, eps, self.rng)
        probs = tie_probabilities(means, eps)
        return Decision(
            action,
            float(probs[action]),
            float(means[action]),
            action != greedy,
            probs,
            means,
            reason="explore" if action != greedy else "exploit",
        )


class UCB1(_SampleAveragePolicy):
    name = "ucb1"

    def __init__(self, n_arms: int, seed: int = 0, c: float = 1.0) -> None:
        super().__init__(n_arms, seed)
        self.c = c

    def scores(self) -> np.ndarray:
        means = self.means()
        scores = np.full(self.n_arms, np.inf)
        seen = self.counts > 0
        t = max(self.t, 1)
        bonus = np.sqrt(self.c * 2.0 * np.log(t) / self.counts[seen])
        scores[seen] = means[seen] + bonus
        return scores

    def select(self, context: np.ndarray | None = None) -> Decision:
        scores = self.scores()
        action = _argmax_random_tie(scores, self.rng)
        probs = tie_probabilities(scores)
        return Decision(action, float(probs[action]), float(self.means()[action]), is_exploring(self.means(), action), probs, self.means())


class SoftmaxPolicy(_SampleAveragePolicy):
    name = "softmax"

    def __init__(self, n_arms: int, seed: int = 0, temperature: float = 0.2) -> None:
        super().__init__(n_arms, seed)
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature

    def select(self, context: np.ndarray | None = None) -> Decision:
        means = self.means()
        logits = means / self.temperature
        logits = logits - np.max(logits)
        probs = np.exp(logits)
        probs = probs / probs.sum()
        action = int(self.rng.choice(self.n_arms, p=probs))
        return Decision(action, float(probs[action]), float(means[action]), is_exploring(means, action), probs, means)


class BernoulliThompsonSampling(Policy):
    name = "thompson_bernoulli"

    def __init__(
        self,
        n_arms: int,
        seed: int = 0,
        alpha0: float = 1.0,
        beta0: float = 1.0,
        propensity_samples: int = 2048,
    ) -> None:
        super().__init__(n_arms, seed)
        self.alpha = np.full(n_arms, alpha0, dtype=float)
        self.beta = np.full(n_arms, beta0, dtype=float)
        self.propensity_samples = propensity_samples

    def select(self, context: np.ndarray | None = None) -> Decision:
        samples = self.rng.beta(self.alpha, self.beta)
        action = _argmax_random_tie(samples, self.rng)
        probs = self._monte_carlo_probs()
        means = self.alpha / (self.alpha + self.beta)
        return Decision(
            action,
            float(probs[action]),
            float(means[action]),
            is_exploring(means, action),
            probs,
            means,
            propensity_status="monte_carlo",
            reason="posterior_sample",
        )

    def _monte_carlo_probs(self) -> np.ndarray:
        draws = self.rng.beta(self.alpha, self.beta, size=(self.propensity_samples, self.n_arms))
        winners = np.argmax(draws, axis=1)
        counts = np.bincount(winners, minlength=self.n_arms).astype(float)
        probs = (counts + 1e-6) / (counts.sum() + 1e-6 * self.n_arms)
        return probs / probs.sum()

    def update(self, action: int, reward: float, context: np.ndarray | None = None) -> None:
        self._validate_action(action)
        if reward not in (0.0, 1.0) and not (0.0 <= reward <= 1.0):
            raise ValueError("Bernoulli Thompson Sampling expects rewards in [0, 1]")
        success = 1.0 if reward >= 0.5 else 0.0
        self.alpha[action] += success
        self.beta[action] += 1.0 - success
        self.t += 1

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state["alpha"] = self.alpha.tolist()
        state["beta"] = self.beta.tolist()
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        super().load_state_dict(state)
        self.alpha = np.asarray(state["alpha"], dtype=float)
        self.beta = np.asarray(state["beta"], dtype=float)


class GaussianThompsonSampling(_SampleAveragePolicy):
    name = "thompson_gaussian"

    def __init__(
        self,
        n_arms: int,
        seed: int = 0,
        prior_mean: float = 0.0,
        prior_precision: float = 1.0,
        obs_variance: float = 1.0,
        propensity_samples: int = 2048,
    ) -> None:
        super().__init__(n_arms, seed)
        self.prior_mean = prior_mean
        self.prior_precision = prior_precision
        self.obs_variance = obs_variance
        self.propensity_samples = propensity_samples

    def _posterior(self) -> tuple[np.ndarray, np.ndarray]:
        precision = self.prior_precision + self.counts / self.obs_variance
        mean = (self.prior_precision * self.prior_mean + self.sums / self.obs_variance) / precision
        return mean, 1.0 / precision

    def select(self, context: np.ndarray | None = None) -> Decision:
        mean, var = self._posterior()
        samples = self.rng.normal(mean, np.sqrt(var))
        action = _argmax_random_tie(samples, self.rng)
        draws = self.rng.normal(mean, np.sqrt(var), size=(self.propensity_samples, self.n_arms))
        winners = np.argmax(draws, axis=1)
        counts = np.bincount(winners, minlength=self.n_arms).astype(float)
        probs = (counts + 1e-6) / (counts.sum() + 1e-6 * self.n_arms)
        probs = probs / probs.sum()
        return Decision(
            action,
            float(probs[action]),
            float(mean[action]),
            is_exploring(mean, action),
            probs,
            mean,
            propensity_status="monte_carlo",
        )


class BayesianUCB(_SampleAveragePolicy):
    name = "bayesian_ucb"

    def __init__(self, n_arms: int, seed: int = 0, quantile: float = 0.95) -> None:
        super().__init__(n_arms, seed)
        self.quantile = quantile
        self.alpha = np.ones(n_arms)
        self.beta = np.ones(n_arms)

    def select(self, context: np.ndarray | None = None) -> Decision:
        from scipy.stats import beta as beta_dist

        scores = beta_dist.ppf(self.quantile, self.alpha, self.beta)
        action = _argmax_random_tie(scores, self.rng)
        means = self.alpha / (self.alpha + self.beta)
        probs = tie_probabilities(scores)
        return Decision(action, float(probs[action]), float(means[action]), is_exploring(means, action), probs, means)

    def update(self, action: int, reward: float, context: np.ndarray | None = None) -> None:
        super().update(action, reward, context)
        success = 1.0 if reward >= 0.5 else 0.0
        self.alpha[action] += success
        self.beta[action] += 1.0 - success

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state["alpha"] = self.alpha.tolist()
        state["beta"] = self.beta.tolist()
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        super().load_state_dict(state)
        self.alpha = np.asarray(state.get("alpha", np.ones(self.n_arms)), dtype=float)
        self.beta = np.asarray(state.get("beta", np.ones(self.n_arms)), dtype=float)


def _bernoulli_kl(p: float, q: float) -> float:
    p = float(np.clip(p, 1e-12, 1 - 1e-12))
    q = float(np.clip(q, 1e-12, 1 - 1e-12))
    return float(kl_div(p, q) + kl_div(1 - p, 1 - q))


class KLUCB(Policy):
    name = "kl_ucb"

    def __init__(self, n_arms: int, seed: int = 0, c: float = 3.0) -> None:
        super().__init__(n_arms, seed)
        self.c = c
        self.counts = np.zeros(n_arms)
        self.sums = np.zeros(n_arms)

    def _index(self, mean: float, n: float, t: int) -> float:
        if n <= 0:
            return 1.0
        rhs = (np.log(max(t, 1)) + self.c * np.log(max(np.log(max(t, 2)), 1.0))) / n
        lo, hi = mean, 1.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if _bernoulli_kl(mean, mid) > rhs:
                hi = mid
            else:
                lo = mid
        return lo

    def select(self, context: np.ndarray | None = None) -> Decision:
        scores = np.ones(self.n_arms)
        means = np.zeros(self.n_arms)
        seen = self.counts > 0
        means[seen] = self.sums[seen] / self.counts[seen]
        for i in range(self.n_arms):
            if self.counts[i] == 0:
                scores[i] = 1.0
            else:
                scores[i] = self._index(float(means[i]), float(self.counts[i]), max(self.t, 1))
        action = _argmax_random_tie(scores, self.rng)
        probs = tie_probabilities(scores)
        return Decision(action, float(probs[action]), float(means[action]), is_exploring(means, action), probs, means)

    def update(self, action: int, reward: float, context: np.ndarray | None = None) -> None:
        self._validate_action(action)
        self.counts[action] += 1
        self.sums[action] += float(np.clip(reward, 0.0, 1.0))
        self.t += 1

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state["counts"] = self.counts.tolist()
        state["sums"] = self.sums.tolist()
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        super().load_state_dict(state)
        self.counts = np.asarray(state["counts"], dtype=float)
        self.sums = np.asarray(state["sums"], dtype=float)


class SlidingWindowUCB(Policy):
    name = "sliding_window_ucb"

    def __init__(self, n_arms: int, seed: int = 0, window: int = 100, xi: float = 0.6) -> None:
        super().__init__(n_arms, seed)
        self.window = window
        self.xi = xi
        self.history: list[tuple[int, float]] = []

    def select(self, context: np.ndarray | None = None) -> Decision:
        recent = self.history[-self.window :]
        counts = np.zeros(self.n_arms)
        sums = np.zeros(self.n_arms)
        for action, reward in recent:
            counts[action] += 1
            sums[action] += reward
        scores = np.full(self.n_arms, np.inf)
        means = np.zeros(self.n_arms)
        seen = counts > 0
        means[seen] = sums[seen] / counts[seen]
        horizon = min(max(self.t, 1), self.window)
        scores[seen] = means[seen] + np.sqrt(self.xi * np.log(max(horizon, 2)) / counts[seen])
        action = _argmax_random_tie(scores, self.rng)
        probs = tie_probabilities(scores)
        return Decision(action, float(probs[action]), float(means[action]), is_exploring(means, action), probs, means)

    def update(self, action: int, reward: float, context: np.ndarray | None = None) -> None:
        self._validate_action(action)
        self.history.append((action, reward))
        del self.history[: -self.window]
        self.t += 1

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state["history"] = self.history[-self.window :]
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        super().load_state_dict(state)
        self.history = [tuple(item) for item in state.get("history", [])]


class DiscountedUCB(Policy):
    name = "discounted_ucb"

    def __init__(self, n_arms: int, seed: int = 0, gamma: float = 0.99, xi: float = 0.6) -> None:
        super().__init__(n_arms, seed)
        self.gamma = gamma
        self.xi = xi
        self.counts = np.zeros(n_arms)
        self.sums = np.zeros(n_arms)

    def select(self, context: np.ndarray | None = None) -> Decision:
        scores = np.full(self.n_arms, np.inf)
        means = np.zeros(self.n_arms)
        seen = self.counts > 1e-12
        means[seen] = self.sums[seen] / self.counts[seen]
        n_total = max(float(self.counts.sum()), 1.0)
        scores[seen] = means[seen] + 2.0 * np.sqrt(self.xi * np.log(n_total) / self.counts[seen])
        action = _argmax_random_tie(scores, self.rng)
        probs = tie_probabilities(scores)
        return Decision(action, float(probs[action]), float(means[action]), is_exploring(means, action), probs, means)

    def update(self, action: int, reward: float, context: np.ndarray | None = None) -> None:
        self._validate_action(action)
        self.counts *= self.gamma
        self.sums *= self.gamma
        self.counts[action] += 1
        self.sums[action] += reward
        self.t += 1

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state["counts"] = self.counts.tolist()
        state["sums"] = self.sums.tolist()
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        super().load_state_dict(state)
        self.counts = np.asarray(state["counts"], dtype=float)
        self.sums = np.asarray(state["sums"], dtype=float)


class DiscountedThompsonSampling(BernoulliThompsonSampling):
    name = "discounted_thompson"

    def __init__(self, n_arms: int, seed: int = 0, gamma: float = 0.99) -> None:
        super().__init__(n_arms, seed)
        self.gamma = gamma

    def update(self, action: int, reward: float, context: np.ndarray | None = None) -> None:
        self.alpha = 1.0 + self.gamma * (self.alpha - 1.0)
        self.beta = 1.0 + self.gamma * (self.beta - 1.0)
        super().update(action, reward, context)


class OraclePolicy(Policy):
    """Benchmark policy that reads expected rewards from the evaluator."""

    name = "oracle"

    def __init__(self, n_arms: int, expected_fn, seed: int = 0) -> None:
        super().__init__(n_arms, seed)
        self.expected_fn = expected_fn

    def select(self, context: np.ndarray | None = None) -> Decision:
        expected = np.asarray(self.expected_fn(context), dtype=float)
        action = int(np.argmax(expected))
        return Decision(action, 1.0, float(expected[action]), False, self._one_hot_probs(action), expected)

    def update(self, action: int, reward: float, context: np.ndarray | None = None) -> None:
        self.t += 1
