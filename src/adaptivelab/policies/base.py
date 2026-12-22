"""Policy interface. Ground-truth means stay in the environment."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import numpy as np

from adaptivelab.types import Decision

# Mixed into every policy seed. Without it, a policy and an environment built from the same
# seed replay one random stream, and the chosen arm becomes correlated with its reward.
_POLICY_STREAM = 0xBA4D17


def is_exploring(means: np.ndarray, action: int) -> bool:
    """True when the action is not the current best estimate."""
    return bool(means[action] < np.max(means) and not np.isclose(means[action], np.max(means)))


class MissingDependency(ImportError):
    """The policy needs an optional package that is not installed."""


class Policy(ABC):
    name: str = "policy"
    n_arms: int

    def __init__(self, n_arms: int, seed: int = 0) -> None:
        if n_arms < 2:
            raise ValueError("n_arms must be at least 2")
        self.n_arms = n_arms
        self.rng = np.random.default_rng([seed, _POLICY_STREAM])
        self.t = 0

    @abstractmethod
    def select(self, context: np.ndarray | None = None) -> Decision:
        raise NotImplementedError

    @abstractmethod
    def update(
        self,
        action: int,
        reward: float,
        context: np.ndarray | None = None,
    ) -> None:
        raise NotImplementedError

    def action_probabilities(self, context: np.ndarray | None = None) -> np.ndarray:
        decision = self.select(context)
        return decision.probabilities

    def state_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "n_arms": self.n_arms,
            "t": self.t,
            "rng": self.rng.bit_generator.state,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.t = int(state.get("t", 0))
        if "rng" in state:
            self.rng.bit_generator.state = state["rng"]

    def compact_state(self) -> dict[str, Any]:
        """`state_dict` without the rows of `history_since`. The same for a policy without a history."""
        return self.state_dict()

    def history_since(self, starts: Sequence[int] = ()) -> list[list[list[float]]]:
        """Training rows added to each stream after the given lengths. Rows are never changed or removed."""
        return []

    def extend_history(self, streams: list[list[list[float]]]) -> None:
        """Append rows from `history_since`, after loading the compact state that goes with them."""
        if streams:
            raise ValueError(f"{self.name} keeps no history")

    def _validate_action(self, action: int) -> None:
        if action < 0 or action >= self.n_arms:
            raise ValueError(f"unknown action {action}")

    def _one_hot_probs(self, action: int) -> np.ndarray:
        probs = np.zeros(self.n_arms, dtype=float)
        probs[action] = 1.0
        return probs
