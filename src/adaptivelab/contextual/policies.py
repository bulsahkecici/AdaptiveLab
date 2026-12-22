"""Contextual bandit policies."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge

from adaptivelab.policies.base import Policy, is_exploring
from adaptivelab.policies.classical import (
    _argmax_random_tie,
    epsilon_draw,
    monte_carlo_win_rates,
    tie_probabilities,
)
from adaptivelab.types import Decision


def _as_context(context: np.ndarray | None, dim: int) -> np.ndarray:
    if context is None:
        raise ValueError("contextual policy requires a context vector")
    vector = np.asarray(context, dtype=float).reshape(-1)
    if vector.shape[0] != dim:
        raise ValueError(f"expected context dim {dim}, got {vector.shape[0]}")
    if not np.all(np.isfinite(vector)):
        raise ValueError("context contains non-finite values")
    return vector


class LinUCB(Policy):
    name = "linucb"

    def __init__(self, n_arms: int, context_dim: int, seed: int = 0, alpha: float = 0.8) -> None:
        super().__init__(n_arms, seed)
        self.context_dim = context_dim
        self.alpha = alpha
        self.A = [np.eye(context_dim) for _ in range(n_arms)]
        self.b = [np.zeros(context_dim) for _ in range(n_arms)]

    def _theta(self, arm: int) -> np.ndarray:
        return np.linalg.solve(self.A[arm], self.b[arm])

    def scores(self, context: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = _as_context(context, self.context_dim)
        means = np.zeros(self.n_arms)
        scores = np.zeros(self.n_arms)
        for arm in range(self.n_arms):
            theta = self._theta(arm)
            inv_x = np.linalg.solve(self.A[arm], x)
            means[arm] = float(theta @ x)
            scores[arm] = means[arm] + self.alpha * float(np.sqrt(max(x @ inv_x, 0.0)))
        return scores, means

    def select(self, context: np.ndarray | None = None) -> Decision:
        scores, means = self.scores(context)  # type: ignore[arg-type]
        action = _argmax_random_tie(scores, self.rng)
        probs = tie_probabilities(scores)
        return Decision(action, float(probs[action]), float(means[action]), is_exploring(means, action), probs, means)

    def update(self, action: int, reward: float, context: np.ndarray | None = None) -> None:
        self._validate_action(action)
        x = _as_context(context, self.context_dim)
        self.A[action] += np.outer(x, x)
        self.b[action] += reward * x
        self.t += 1

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state["A"] = [mat.tolist() for mat in self.A]
        state["b"] = [vec.tolist() for vec in self.b]
        state["context_dim"] = self.context_dim
        state["alpha"] = self.alpha
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        super().load_state_dict(state)
        self.A = [np.asarray(mat, dtype=float) for mat in state["A"]]
        self.b = [np.asarray(vec, dtype=float) for vec in state["b"]]


class LinUCBEpsilon(LinUCB):
    """LinUCB with explicit epsilon exploration so action propensities are defined."""

    name = "linucb_epsilon"

    def __init__(
        self,
        n_arms: int,
        context_dim: int,
        seed: int = 0,
        alpha: float = 0.8,
        epsilon: float = 0.1,
    ) -> None:
        super().__init__(n_arms, context_dim, seed, alpha)
        self.epsilon = epsilon

    def action_probabilities(self, context: np.ndarray | None = None) -> np.ndarray:
        scores, _ = self.scores(context)  # type: ignore[arg-type]
        greedy = int(np.argmax(scores))
        probs = np.full(self.n_arms, self.epsilon / self.n_arms)
        probs[greedy] += 1.0 - self.epsilon
        return probs

    def select(self, context: np.ndarray | None = None) -> Decision:
        scores, means = self.scores(context)  # type: ignore[arg-type]
        probs = self.action_probabilities(context)
        action = int(self.rng.choice(self.n_arms, p=probs))
        greedy = int(np.argmax(scores))
        return Decision(action, float(probs[action]), float(means[action]), action != greedy, probs, means)


class LinearThompsonSampling(Policy):
    name = "linear_thompson"

    def __init__(
        self,
        n_arms: int,
        context_dim: int,
        seed: int = 0,
        v: float = 0.25,
        propensity_samples: int = 2048,
    ) -> None:
        super().__init__(n_arms, seed)
        self.context_dim = context_dim
        self.v = v
        self.propensity_samples = propensity_samples
        self.A = [np.eye(context_dim) for _ in range(n_arms)]
        self.b = [np.zeros(context_dim) for _ in range(n_arms)]

    def _score_posterior(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mean and standard deviation of theta_a^T x for each arm.

        theta_a is Gaussian, so its projection on x is a univariate Gaussian. Sampling
        that score directly is the same policy as sampling the full vector.
        """
        means = np.zeros(self.n_arms)
        stds = np.zeros(self.n_arms)
        for arm in range(self.n_arms):
            inv_x = np.linalg.solve(self.A[arm], x)
            means[arm] = float(self.b[arm] @ inv_x)
            stds[arm] = self.v * float(np.sqrt(max(x @ inv_x, 0.0)))
        return means, stds

    def select(self, context: np.ndarray | None = None) -> Decision:
        x = _as_context(context, self.context_dim)
        means, stds = self._score_posterior(x)
        action = _argmax_random_tie(self.rng.normal(means, stds), self.rng)
        probs = monte_carlo_win_rates(self.rng, means, stds, self.propensity_samples)
        return Decision(
            action,
            float(probs[action]),
            float(means[action]),
            is_exploring(means, action),
            probs,
            means,
            propensity_status="monte_carlo",
        )

    def update(self, action: int, reward: float, context: np.ndarray | None = None) -> None:
        self._validate_action(action)
        x = _as_context(context, self.context_dim)
        self.A[action] += np.outer(x, x)
        self.b[action] += reward * x
        self.t += 1

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state["A"] = [mat.tolist() for mat in self.A]
        state["b"] = [vec.tolist() for vec in self.b]
        state["context_dim"] = self.context_dim
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        super().load_state_dict(state)
        self.A = [np.asarray(mat, dtype=float) for mat in state["A"]]
        self.b = [np.asarray(vec, dtype=float) for vec in state["b"]]


class ContextualEpsilonGreedy(LinUCB):
    name = "contextual_epsilon_greedy"

    def __init__(
        self,
        n_arms: int,
        context_dim: int,
        seed: int = 0,
        epsilon: float = 0.1,
    ) -> None:
        super().__init__(n_arms, context_dim, seed, alpha=0.0)
        self.epsilon = epsilon

    def select(self, context: np.ndarray | None = None) -> Decision:
        _, means = self.scores(context)  # type: ignore[arg-type]
        greedy = _argmax_random_tie(means, self.rng)
        action = epsilon_draw(greedy, self.n_arms, self.epsilon, self.rng)
        probs = tie_probabilities(means, self.epsilon)
        return Decision(action, float(probs[action]), float(means[action]), action != greedy, probs, means)


class ContextualSoftmax(LinUCB):
    name = "contextual_softmax"

    def __init__(
        self,
        n_arms: int,
        context_dim: int,
        seed: int = 0,
        temperature: float = 0.25,
    ) -> None:
        super().__init__(n_arms, context_dim, seed, alpha=0.0)
        self.temperature = temperature

    def select(self, context: np.ndarray | None = None) -> Decision:
        _, means = self.scores(context)  # type: ignore[arg-type]
        probs = self.action_probabilities(context)
        action = int(self.rng.choice(self.n_arms, p=probs))
        return Decision(action, float(probs[action]), float(means[action]), is_exploring(means, action), probs, means)

    def action_probabilities(self, context: np.ndarray | None = None) -> np.ndarray:
        return self.probability_matrix(_as_context(context, self.context_dim)[None, :])[0]

    def probability_matrix(self, contexts: np.ndarray) -> np.ndarray:
        """Action probabilities for many contexts at once."""
        theta = np.column_stack([self._theta(arm) for arm in range(self.n_arms)])
        logits = contexts @ theta / self.temperature
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        return probs / probs.sum(axis=1, keepdims=True)


class _HistoryPolicy(Policy):
    """Per-arm models refit from stored (context, reward) pairs.

    The history is the learned state, so it is saved and the models are refit on load.
    """

    xs: list[list[np.ndarray]]
    ys: list[list[float]]

    def _refit(self, arm: int) -> None:
        raise NotImplementedError

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state["xs"] = [[x.tolist() for x in arm] for arm in self.xs]
        state["ys"] = [list(arm) for arm in self.ys]
        return state

    def compact_state(self) -> dict[str, Any]:
        return super().state_dict()

    def history_since(self, starts: Sequence[int] = ()) -> list[list[list[float]]]:
        starts = starts or [0] * self.n_arms
        return [
            [[*x.tolist(), y] for x, y in zip(xs[start:], ys[start:], strict=True)]
            for xs, ys, start in zip(self.xs, self.ys, starts, strict=True)
        ]

    def extend_history(self, streams: list[list[list[float]]]) -> None:
        for arm, rows in enumerate(streams):
            self.xs[arm] += [np.asarray(row[:-1], dtype=float) for row in rows]
            self.ys[arm] += [row[-1] for row in rows]
            if rows:
                self._refit(arm)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        super().load_state_dict(state)
        if "xs" not in state:
            return
        self.xs = [[np.asarray(x, dtype=float) for x in arm] for arm in state["xs"]]
        self.ys = [[float(y) for y in arm] for arm in state["ys"]]
        for arm in range(self.n_arms):
            self._refit(arm)


class LogisticContextualBandit(_HistoryPolicy):
    name = "logistic_contextual"

    def __init__(self, n_arms: int, context_dim: int, seed: int = 0, epsilon: float = 0.1) -> None:
        super().__init__(n_arms, seed)
        self.context_dim = context_dim
        self.epsilon = epsilon
        self.xs: list[list[np.ndarray]] = [[] for _ in range(n_arms)]
        self.ys: list[list[float]] = [[] for _ in range(n_arms)]
        self.models: list[LogisticRegression | None] = [None] * n_arms

    def _predict(self, x: np.ndarray) -> np.ndarray:
        means = np.full(self.n_arms, 0.5)
        for arm, model in enumerate(self.models):
            if model is not None:
                means[arm] = float(model.predict_proba(x.reshape(1, -1))[0, 1])
        return means

    def select(self, context: np.ndarray | None = None) -> Decision:
        x = _as_context(context, self.context_dim)
        means = self._predict(x)
        greedy = _argmax_random_tie(means, self.rng)
        action = epsilon_draw(greedy, self.n_arms, self.epsilon, self.rng)
        probs = tie_probabilities(means, self.epsilon)
        return Decision(action, float(probs[action]), float(means[action]), action != greedy, probs, means)

    def update(self, action: int, reward: float, context: np.ndarray | None = None) -> None:
        self._validate_action(action)
        x = _as_context(context, self.context_dim)
        self.xs[action].append(x)
        self.ys[action].append(1.0 if reward >= 0.5 else 0.0)
        self._refit(action)
        self.t += 1

    def _refit(self, arm: int) -> None:
        labels = np.asarray(self.ys[arm])
        if len(labels) >= 8 and len(np.unique(labels)) == 2:
            self.models[arm] = LogisticRegression(max_iter=200).fit(np.vstack(self.xs[arm]), labels)


class SupervisedRewardExplorer(_HistoryPolicy):
    name = "supervised_explorer"

    def __init__(self, n_arms: int, context_dim: int, seed: int = 0, epsilon: float = 0.1) -> None:
        super().__init__(n_arms, seed)
        self.context_dim = context_dim
        self.epsilon = epsilon
        self.xs: list[list[np.ndarray]] = [[] for _ in range(n_arms)]
        self.ys: list[list[float]] = [[] for _ in range(n_arms)]
        self.models: list[Ridge | None] = [None] * n_arms

    def select(self, context: np.ndarray | None = None) -> Decision:
        x = _as_context(context, self.context_dim)
        means = np.zeros(self.n_arms)
        for arm, model in enumerate(self.models):
            means[arm] = 0.0 if model is None else float(model.predict(x.reshape(1, -1))[0])
        greedy = _argmax_random_tie(means, self.rng)
        action = epsilon_draw(greedy, self.n_arms, self.epsilon, self.rng)
        probs = tie_probabilities(means, self.epsilon)
        return Decision(action, float(probs[action]), float(means[action]), action != greedy, probs, means)

    def update(self, action: int, reward: float, context: np.ndarray | None = None) -> None:
        self._validate_action(action)
        x = _as_context(context, self.context_dim)
        self.xs[action].append(x)
        self.ys[action].append(reward)
        self._refit(action)
        self.t += 1

    def _refit(self, arm: int) -> None:
        if len(self.ys[arm]) >= 6:
            self.models[arm] = Ridge(alpha=1.0).fit(np.vstack(self.xs[arm]), np.asarray(self.ys[arm]))
