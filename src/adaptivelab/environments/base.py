"""Bandit environment interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from adaptivelab.types import StepResult


class BanditEnvironment(ABC):
    n_arms: int

    def __init__(self, n_arms: int, seed: int = 0, horizon: int = 1000) -> None:
        self.n_arms = n_arms
        self.seed = seed
        self.horizon = horizon
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self._last_context: np.ndarray | None = None

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.seed = seed
        self.rng = np.random.default_rng(self.seed)
        self.t = 0
        self._last_context = None

    @abstractmethod
    def expected_rewards(self, context: np.ndarray | None = None) -> np.ndarray:
        """Expected rewards for regret. The policy does not call this."""

    @abstractmethod
    def sample_reward(self, action: int, context: np.ndarray | None = None) -> float:
        raise NotImplementedError

    def context(self) -> np.ndarray | None:
        return None

    def step(self, action: int, context: np.ndarray | None = None) -> StepResult:
        if action < 0 or action >= self.n_arms:
            raise ValueError(f"unknown action {action}")
        if context is None:
            context = self._last_context if self._last_context is not None else self.context()
        self._last_context = context
        expected = self.expected_rewards(context)
        reward = self.sample_reward(action, context)
        self.t += 1
        return StepResult(
            reward=reward,
            expected_reward=float(expected[action]),
            optimal_expected_reward=float(np.max(expected)),
            context=context,
            info={"t": self.t},
        )
