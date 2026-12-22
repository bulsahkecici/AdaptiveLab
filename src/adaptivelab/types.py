"""Shared typed records for policies, environments, and serving."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.floating[Any]]


@dataclass(frozen=True)
class Decision:
    action: int
    probability: float
    expected_reward: float
    exploration: bool
    probabilities: Array
    estimates: Array  # expected reward of every arm, so a caller that serves another one can look it up
    propensity_status: str = "exact"
    reason: str = "policy"


@dataclass
class StepResult:
    reward: float
    expected_reward: float
    optimal_expected_reward: float
    context: Array | None = None
    info: dict[str, Any] = field(default_factory=dict)
