"""Page-Hinkley and CUSUM drift detectors, and a monitor for a live reward stream."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class DriftAlert:
    detected: bool
    statistic: float
    method: str
    t: int
    direction: str | None = None


class PageHinkley:
    """Two-sided Page-Hinkley test.

    The reference mean is a running average until `1 / (1 - alpha)` samples, then an
    exponential average. Starting the average at the first sample alone would leave the
    test comparing every later value with one noisy observation.
    """

    def __init__(
        self,
        delta: float = 0.005,
        threshold: float = 8.0,
        alpha: float = 0.999,
        mean: float = 0.0,
        mean_samples: int = 0,
    ) -> None:
        self.delta = delta
        self.threshold = threshold
        self.alpha = alpha
        self.mean = mean
        self.mean_samples = mean_samples
        self.t = 0
        self._reset_sums()

    def _reset_sums(self) -> None:
        self.cum_up = 0.0
        self.min_cum = 0.0
        self.cum_down = 0.0
        self.min_down = 0.0

    def update(self, value: float) -> DriftAlert:
        self.t += 1
        self.mean_samples += 1
        self.mean += (value - self.mean) * max(1.0 / self.mean_samples, 1.0 - self.alpha)
        self.cum_up += value - self.mean - self.delta
        self.min_cum = min(self.min_cum, self.cum_up)
        self.cum_down += self.mean - value - self.delta
        self.min_down = min(self.min_down, self.cum_down)
        up = self.cum_up - self.min_cum
        down = self.cum_down - self.min_down
        stat = max(up, down)
        detected = stat > self.threshold
        direction = ("rise" if up >= down else "drop") if detected else None
        if detected:
            self._reset_sums()
        return DriftAlert(detected, float(stat), "page_hinkley", self.t, direction)


class CUSUM:
    def __init__(self, drift: float = 0.01, threshold: float = 5.0) -> None:
        self.drift = drift
        self.threshold = threshold
        self.g_pos = 0.0
        self.g_neg = 0.0
        self.mean = 0.0
        self.t = 0

    def update(self, value: float) -> DriftAlert:
        self.t += 1
        self.mean = value if self.t == 1 else 0.99 * self.mean + 0.01 * value
        self.g_pos = max(0.0, self.g_pos + value - self.mean - self.drift)
        self.g_neg = max(0.0, self.g_neg - (value - self.mean) - self.drift)
        stat = max(self.g_pos, self.g_neg)
        detected = stat > self.threshold
        direction = ("rise" if self.g_pos >= self.g_neg else "drop") if detected else None
        if detected:
            self.g_pos = 0.0
            self.g_neg = 0.0
        return DriftAlert(detected, float(stat), "cusum", self.t, direction)


class RewardDriftMonitor:
    """Page-Hinkley on one experiment's observed rewards.

    Reward scales differ (clicks are 0/1, profit is in currency), so the first `warmup`
    rewards set a baseline and later rewards are tested in baseline standard deviations.
    After an alarm the baseline is learned again from the new level.

    A learning policy raises its own mean reward, so a `rise` is usually learning. A
    `drop` is the case that needs attention.
    """

    def __init__(self, warmup: int = 50, delta: float = 0.1, threshold: float = 30.0) -> None:
        self.warmup = warmup
        self.delta = delta
        self.threshold = threshold
        self.t = 0
        self.statistic = 0.0
        self.alarms: list[dict[str, Any]] = []
        self._baseline: list[float] = []
        self._detector: PageHinkley | None = None
        self.baseline_mean: float | None = None
        self.baseline_std: float | None = None

    def update(self, reward: float) -> DriftAlert:
        self.t += 1
        if self._detector is None:
            self._baseline.append(float(reward))
            self._maybe_start()
            self.statistic = 0.0
            return DriftAlert(False, 0.0, "page_hinkley", self.t)
        assert self.baseline_mean is not None and self.baseline_std is not None
        z = float(np.clip((reward - self.baseline_mean) / self.baseline_std, -5.0, 5.0))
        alert = self._detector.update(z)
        alert.t = self.t
        self.statistic = alert.statistic
        if alert.detected:
            self.alarms.append({"t": self.t, "direction": alert.direction, "statistic": alert.statistic})
            self._baseline = []
            self._detector = None
        return alert

    def _maybe_start(self) -> None:
        # A constant baseline has no scale yet, so keep collecting.
        if len(self._baseline) < self.warmup or float(np.std(self._baseline)) < 1e-9:
            return
        self.baseline_mean = float(np.mean(self._baseline))
        self.baseline_std = float(np.std(self._baseline))
        self._detector = PageHinkley(
            delta=self.delta, threshold=self.threshold, mean=0.0, mean_samples=len(self._baseline)
        )

    def state_dict(self) -> dict[str, Any]:
        state = {key: value for key, value in vars(self).items() if key != "_detector"}
        return {**state, "_detector": vars(self._detector) if self._detector else None}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        vars(self).update({key: value for key, value in state.items() if key != "_detector"})
        self._detector = None
        if state["_detector"] is not None:
            self._detector = PageHinkley()
            vars(self._detector).update(state["_detector"])

    def status(self) -> dict[str, Any]:
        warming = self._detector is None
        if self.alarms:
            state = f"drift_{self.alarms[-1]['direction']}"
        else:
            state = "warming_up" if warming else "stable"
        return {
            "state": state,
            "rewards_seen": self.t,
            "warming_up": warming,
            "warmup": self.warmup,
            "baseline_mean": self.baseline_mean,
            "baseline_std": self.baseline_std,
            "statistic": self.statistic,
            "threshold": self.threshold,
            "alarms": list(self.alarms),
        }
