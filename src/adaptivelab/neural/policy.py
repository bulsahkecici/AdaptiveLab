"""Small neural contextual policies. They run on CPU unless ADAPTIVELAB_DEVICE says otherwise."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import numpy as np

from adaptivelab.policies.base import MissingDependency, Policy, is_exploring
from adaptivelab.policies.classical import (
    _argmax_random_tie,
    epsilon_draw,
    monte_carlo_win_rates,
    tie_probabilities,
)
from adaptivelab.types import Decision

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


def resolve_device() -> str:
    """CPU by default: for nets this small, moving each row to a GPU costs more than it saves."""
    requested = os.environ.get("ADAPTIVELAB_DEVICE", "cpu")
    if torch is not None and requested == "mps" and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


if nn is not None:

    class RewardNet(nn.Module):
        def __init__(self, input_dim: int, hidden: int = 32) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, 1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x).squeeze(-1)

else:  # pragma: no cover

    class RewardNet:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise MissingDependency("neural policies need PyTorch, which is not installed here")


class NeuralEpsilonGreedy(Policy):
    """MLP reward model with epsilon-greedy exploration."""

    name = "neural_epsilon_greedy"

    def __init__(
        self,
        n_arms: int,
        context_dim: int,
        seed: int = 0,
        epsilon: float = 0.1,
        hidden: int = 32,
        lr: float = 1e-2,
    ) -> None:
        if torch is None:
            raise MissingDependency("neural policies need PyTorch, which is not installed here")
        super().__init__(n_arms, seed)
        torch.manual_seed(seed)
        self.context_dim = context_dim
        self.epsilon = epsilon
        self.device = resolve_device()
        self.model = RewardNet(context_dim + n_arms, hidden).to(self.device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.buffer_x: list[np.ndarray] = []
        self.buffer_y: list[float] = []

    def _features(self, context: np.ndarray, action: int) -> np.ndarray:
        one_hot = np.zeros(self.n_arms)
        one_hot[action] = 1.0
        return np.concatenate([np.asarray(context, dtype=float), one_hot])

    def predict_means(self, context: np.ndarray) -> np.ndarray:
        self.model.eval()
        feats = np.vstack([self._features(context, arm) for arm in range(self.n_arms)])
        with torch.no_grad():
            tensor = torch.tensor(feats, dtype=torch.float32, device=self.device)
            preds = self.model(tensor).detach().cpu().numpy()
        return preds

    def last_layer_features(self, context: np.ndarray, action: int) -> np.ndarray:
        self.model.eval()
        feats = torch.tensor(self._features(context, action), dtype=torch.float32, device=self.device)
        hidden = feats
        for layer in list(self.model.net.children())[:-1]:
            hidden = layer(hidden)
        return hidden.detach().cpu().numpy()

    def select(self, context: np.ndarray | None = None) -> Decision:
        if context is None:
            raise ValueError("neural policy requires context")
        means = self.predict_means(np.asarray(context, dtype=float))
        greedy = _argmax_random_tie(means, self.rng)
        action = epsilon_draw(greedy, self.n_arms, self.epsilon, self.rng)
        probs = tie_probabilities(means, self.epsilon)
        return Decision(action, float(probs[action]), float(means[action]), action != greedy, probs, means)

    def update(self, action: int, reward: float, context: np.ndarray | None = None) -> None:
        self._validate_action(action)
        if context is None:
            raise ValueError("neural policy requires context")
        self.buffer_x.append(self._features(np.asarray(context, dtype=float), action))
        self.buffer_y.append(float(reward))
        if len(self.buffer_y) >= 16:
            self._train_step()
        self.t += 1

    def _train_step(self) -> None:
        self.model.train()
        idx = self.rng.choice(len(self.buffer_y), size=min(64, len(self.buffer_y)), replace=False)
        x = torch.tensor(np.vstack([self.buffer_x[i] for i in idx]), dtype=torch.float32, device=self.device)
        y = torch.tensor([self.buffer_y[i] for i in idx], dtype=torch.float32, device=self.device)
        self.opt.zero_grad()
        loss = torch.mean((self.model(x) - y) ** 2)
        loss.backward()
        self.opt.step()

    def state_dict(self) -> dict[str, Any]:
        state = self.compact_state()
        state["buffer_x"] = [x.tolist() for x in self.buffer_x]
        state["buffer_y"] = list(self.buffer_y)
        return state

    def compact_state(self) -> dict[str, Any]:
        state = super().state_dict()
        state["weights"] = {k: v.detach().cpu().tolist() for k, v in self.model.state_dict().items()}
        state["context_dim"] = self.context_dim
        state["optimizer"] = {
            str(index): {key: value.tolist() for key, value in moments.items()}
            for index, moments in self.opt.state_dict()["state"].items()
        }
        return state

    def history_since(self, starts: Sequence[int] = ()) -> list[list[list[float]]]:
        start = starts[0] if starts else 0
        return [[[*x.tolist(), y] for x, y in zip(self.buffer_x[start:], self.buffer_y[start:], strict=True)]]

    def extend_history(self, streams: list[list[list[float]]]) -> None:
        self.buffer_x += [np.asarray(row[:-1], dtype=float) for row in streams[0]]
        self.buffer_y += [row[-1] for row in streams[0]]

    def load_state_dict(self, state: dict[str, Any]) -> None:
        super().load_state_dict(state)
        weights = {key: torch.tensor(value) for key, value in state["weights"].items()}
        self.model.load_state_dict(weights)
        # Without the replay buffer, training after a restart would fit a handful of rows.
        if "buffer_x" in state:
            self.buffer_x = [np.asarray(x, dtype=float) for x in state["buffer_x"]]
            self.buffer_y = [float(y) for y in state["buffer_y"]]
        # Adam's running moments. Without them the first steps after a restart are different.
        moments = {
            int(index): {key: torch.tensor(value) for key, value in entry.items()}
            for index, entry in state.get("optimizer", {}).items()
        }
        self.opt.load_state_dict({"state": moments, "param_groups": self.opt.state_dict()["param_groups"]})


class LastLayerNeuralUCB(NeuralEpsilonGreedy):
    """LinUCB-style bonus on the last hidden layer."""

    name = "last_layer_neural_ucb"

    def __init__(
        self,
        n_arms: int,
        context_dim: int,
        seed: int = 0,
        alpha: float = 0.6,
        hidden: int = 32,
    ) -> None:
        super().__init__(n_arms, context_dim, seed=seed, epsilon=0.0, hidden=hidden)
        self.alpha = alpha
        self.feature_dim = hidden
        self.A = [np.eye(self.feature_dim) for _ in range(n_arms)]

    def select(self, context: np.ndarray | None = None) -> Decision:
        if context is None:
            raise ValueError("neural policy requires context")
        context = np.asarray(context, dtype=float)
        means = self.predict_means(context)
        scores = np.zeros(self.n_arms)
        for arm in range(self.n_arms):
            phi = self.last_layer_features(context, arm)
            inv_phi = np.linalg.solve(self.A[arm], phi)
            scores[arm] = means[arm] + self.alpha * float(np.sqrt(max(phi @ inv_phi, 0.0)))
        action = _argmax_random_tie(scores, self.rng)
        probs = tie_probabilities(scores)
        return Decision(action, float(probs[action]), float(means[action]), is_exploring(means, action), probs, means)

    def update(self, action: int, reward: float, context: np.ndarray | None = None) -> None:
        super().update(action, reward, context)
        if context is None:
            raise ValueError("neural policy requires context")
        phi = self.last_layer_features(np.asarray(context, dtype=float), action)
        self.A[action] += np.outer(phi, phi)

    def compact_state(self) -> dict[str, Any]:
        state = super().compact_state()
        state["A"] = [mat.tolist() for mat in self.A]
        state["alpha"] = self.alpha
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        super().load_state_dict(state)
        self.A = [np.asarray(mat, dtype=float) for mat in state["A"]]
        self.alpha = float(state.get("alpha", self.alpha))


class _GradientUncertainty(NeuralEpsilonGreedy):
    """Shared part of NeuralUCB and Neural Thompson Sampling.

    Both papers measure uncertainty with g, the gradient of the network output with respect
    to every weight: sigma^2 = lambda * g' U^-1 g, where U = lambda * I + sum of g g'. The papers
    multiply the network by sqrt(width) and divide by the width again here. The two cancel, so
    this network is left unscaled. Differences from the papers:

    - U is reduced to its diagonal, as the authors also did in their experiments.
    - Each reward triggers one minibatch Adam step instead of a full refit.
    - The arm is a one-hot input instead of one copy of the context per arm.
    """

    def __init__(self, n_arms: int, context_dim: int, seed: int = 0, nu: float = 0.25, reg: float = 1.0, hidden: int = 32) -> None:
        super().__init__(n_arms, context_dim, seed=seed, epsilon=0.0, hidden=hidden)
        self.nu = nu
        self.reg = reg
        self.U = np.full(sum(p.numel() for p in self.model.parameters()), reg, dtype=float)

    def output_and_gradient(self, context: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Network output for every arm, and its gradient, in the order of `parameters()`."""
        w1, b1, w2, b2, w3, b3 = (p.detach().cpu().numpy().astype(float) for p in self.model.parameters())
        x = np.vstack([self._features(context, arm) for arm in range(self.n_arms)])
        z1 = x @ w1.T + b1
        h1 = np.maximum(z1, 0.0)
        z2 = h1 @ w2.T + b2
        h2 = np.maximum(z2, 0.0)
        d2 = w3 * (z2 > 0)
        d1 = (d2 @ w2) * (z1 > 0)
        gradient = np.concatenate(
            [
                np.einsum("ki,kj->kij", d1, x).reshape(self.n_arms, -1),
                d1,
                np.einsum("ki,kj->kij", d2, h1).reshape(self.n_arms, -1),
                d2,
                h2,
                np.ones((self.n_arms, 1)),
            ],
            axis=1,
        )
        return (h2 @ w3.T + b3).reshape(-1), gradient

    def mean_and_width(self, context: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        if context is None:
            raise ValueError("neural policy requires context")
        means, gradient = self.output_and_gradient(np.asarray(context, dtype=float))
        return means, self.nu * np.sqrt(self.reg * (gradient**2 / self.U).sum(axis=1))

    def update(self, action: int, reward: float, context: np.ndarray | None = None) -> None:
        super().update(action, reward, context)
        # The papers take this gradient after the network has learned from the reward.
        self.U += self.output_and_gradient(np.asarray(context, dtype=float))[1][action] ** 2

    def compact_state(self) -> dict[str, Any]:
        return {**super().compact_state(), "U": self.U.tolist(), "nu": self.nu, "reg": self.reg}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        super().load_state_dict(state)
        self.U = np.asarray(state["U"], dtype=float)
        self.nu, self.reg = float(state["nu"]), float(state["reg"])


class NeuralUCB(_GradientUncertainty):
    """Zhou, Li, Gu (2020): the highest predicted reward plus uncertainty width wins."""

    name = "neural_ucb"

    def select(self, context: np.ndarray | None = None) -> Decision:
        means, width = self.mean_and_width(context)
        action = _argmax_random_tie(means + width, self.rng)
        probs = tie_probabilities(means + width)
        return Decision(action, float(probs[action]), float(means[action]), is_exploring(means, action), probs, means)


class NeuralThompsonSampling(_GradientUncertainty):
    """Zhang, Zhou, Li, Gu (2021): sample each arm's reward around the prediction."""

    name = "neural_thompson"
    propensity_samples = 2048

    def select(self, context: np.ndarray | None = None) -> Decision:
        means, width = self.mean_and_width(context)
        action = _argmax_random_tie(self.rng.normal(means, width), self.rng)
        probs = monte_carlo_win_rates(self.rng, means, width, self.propensity_samples)
        return Decision(
            action,
            float(probs[action]),
            float(means[action]),
            is_exploring(means, action),
            probs,
            means,
            propensity_status="monte_carlo",
        )


class BootstrappedNeuralPolicy(Policy):
    """Ensemble disagreement used as an uncertainty bonus."""

    name = "bootstrapped_neural"

    def __init__(
        self,
        n_arms: int,
        context_dim: int,
        seed: int = 0,
        members: int = 3,
        beta: float = 0.5,
    ) -> None:
        if torch is None:
            raise MissingDependency("neural policies need PyTorch, which is not installed here")
        super().__init__(n_arms, seed)
        self.members = [
            NeuralEpsilonGreedy(n_arms, context_dim, seed=seed + i, epsilon=0.0) for i in range(members)
        ]
        self.beta = beta
        self.context_dim = context_dim

    def select(self, context: np.ndarray | None = None) -> Decision:
        if context is None:
            raise ValueError("neural policy requires context")
        preds = np.vstack([member.predict_means(np.asarray(context, dtype=float)) for member in self.members])
        means = preds.mean(axis=0)
        std = preds.std(axis=0)
        scores = means + self.beta * std
        action = _argmax_random_tie(scores, self.rng)
        probs = tie_probabilities(scores)
        return Decision(action, float(probs[action]), float(means[action]), is_exploring(means, action), probs, means)

    def update(self, action: int, reward: float, context: np.ndarray | None = None) -> None:
        for member in self.members:
            if self.rng.random() < 0.8:
                member.update(action, reward, context)
        self.t += 1

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state["members"] = [member.state_dict() for member in self.members]
        return state

    def compact_state(self) -> dict[str, Any]:
        return {**super().state_dict(), "members": [member.compact_state() for member in self.members]}

    def history_since(self, starts: Sequence[int] = ()) -> list[list[list[float]]]:
        starts = starts or [0] * len(self.members)
        return [member.history_since([start])[0] for member, start in zip(self.members, starts, strict=True)]

    def extend_history(self, streams: list[list[list[float]]]) -> None:
        for member, rows in zip(self.members, streams, strict=True):
            member.extend_history([rows])

    def load_state_dict(self, state: dict[str, Any]) -> None:
        super().load_state_dict(state)
        for member, member_state in zip(self.members, state["members"], strict=True):
            member.load_state_dict(member_state)
