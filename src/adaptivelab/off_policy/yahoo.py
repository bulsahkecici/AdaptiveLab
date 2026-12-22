"""Replay evaluation on the Yahoo! Front Page log (Webscope R6A).

The data needs an agreement with Yahoo and is not part of this project. The parser follows the
layout used by published parsers of the file, and has only been run on generated files:

    <timestamp> <displayed article> <click> |user 2:<v> ... 6:<v> 1:1 |<article> 2:<v> ... |<article> ...

Yahoo showed a random article from the pool, so a policy can be scored by replay (Li et al.,
2011): keep the events where it picks the article that was shown, and ignore the others. The
click rate on the kept events is an unbiased estimate, and only they teach the policy.
"""

from __future__ import annotations

import gzip
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

N_FEATURES = 6


@dataclass
class Event:
    shown: str
    click: int
    user: np.ndarray
    pool: list[str]


def parse_line(line: str) -> Event | None:
    """One event, or None for a line that cannot be used."""
    head, *parts = line.rstrip("\n").split("|")
    fields = head.split()
    if len(fields) != 3 or not parts or fields[2] not in {"0", "1"}:
        return None
    user = np.full(N_FEATURES, np.nan)
    name, *pairs = parts[0].split()
    try:
        for pair in pairs:
            index, value = pair.split(":")
            user[int(index) - 1] = float(value)
    except (ValueError, IndexError):
        return None
    pool = [part.split(None, 1)[0] for part in parts[1:] if part.strip()]
    if name != "user" or not np.isfinite(user).all() or fields[1] not in pool:
        return None
    return Event(fields[1], int(fields[2]), user, pool)


def read_events(paths: Iterable[Path], skipped: list[int]) -> Iterator[Event]:
    """Events from the daily files in order. `skipped[0]` counts unusable lines."""
    for path in paths:
        with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as handle:
            for line in handle:
                event = parse_line(line)
                if event is None:
                    skipped[0] += 1
                else:
                    yield event


class ArticlePolicy:
    """Scores the articles of a changing pool. New articles start without any history."""

    def __init__(self, seed: int = 0, capacity: int = 64) -> None:
        self.rng = np.random.default_rng([seed, 21])
        self.slots: dict[str, int] = {}
        self.counts = np.zeros(capacity)
        self.sums = np.zeros(capacity)
        self.t = 0

    def _grow(self) -> None:
        self.counts = np.concatenate([self.counts, np.zeros_like(self.counts)])
        self.sums = np.concatenate([self.sums, np.zeros_like(self.sums)])

    def _slot(self, article: str) -> int:
        slot = self.slots.setdefault(article, len(self.slots))
        if slot >= len(self.counts):
            self._grow()
        return slot

    def scores(self, slots: np.ndarray, user: np.ndarray) -> np.ndarray:
        return self.rng.random(len(slots))

    def pick(self, event: Event) -> str:
        slots = np.array([self._slot(article) for article in event.pool])
        scores = self.scores(slots, event.user)
        best = np.flatnonzero(scores == scores.max())
        return event.pool[int(best[0] if len(best) == 1 else self.rng.choice(best))]

    def learn(self, event: Event) -> None:
        slot = self._slot(event.shown)
        self.counts[slot] += 1
        self.sums[slot] += event.click
        self.t += 1


class ArticleUCB(ArticlePolicy):
    def scores(self, slots: np.ndarray, user: np.ndarray) -> np.ndarray:
        n = self.counts[slots]
        with np.errstate(divide="ignore", invalid="ignore"):
            index = self.sums[slots] / n + np.sqrt(2 * np.log(max(self.t, 1)) / n)
        return np.where(n > 0, index, np.inf)


class ArticleLinUCB(ArticlePolicy):
    """Disjoint LinUCB (Li et al., 2010) on the user features, one ridge model per article."""

    def __init__(self, seed: int = 0, capacity: int = 64, alpha: float = 0.8) -> None:
        super().__init__(seed, capacity)
        self.alpha = alpha
        self.inverse = np.tile(np.eye(N_FEATURES), (capacity, 1, 1))
        self.b = np.zeros((capacity, N_FEATURES))

    def _grow(self) -> None:
        self.inverse = np.concatenate([self.inverse, np.tile(np.eye(N_FEATURES), (len(self.counts), 1, 1))])
        self.b = np.concatenate([self.b, np.zeros_like(self.b)])
        super()._grow()

    def scores(self, slots: np.ndarray, user: np.ndarray) -> np.ndarray:
        projected = self.inverse[slots] @ user
        return (projected * self.b[slots]).sum(axis=1) + self.alpha * np.sqrt(np.maximum(projected @ user, 0.0))

    def learn(self, event: Event) -> None:
        super().learn(event)
        slot = self._slot(event.shown)
        projected = self.inverse[slot] @ event.user
        self.inverse[slot] -= np.outer(projected, projected) / (1.0 + event.user @ projected)
        self.b[slot] += event.click * event.user


POLICIES: dict[str, type[ArticlePolicy]] = {"random": ArticlePolicy, "ucb1": ArticleUCB, "linucb": ArticleLinUCB}


def replay(events: Iterable[Event], seed: int = 0) -> dict[str, Any]:
    policies = {name: policy(seed) for name, policy in POLICIES.items()}
    kept, clicks = dict.fromkeys(policies, 0), dict.fromkeys(policies, 0)
    total = shown_clicks = 0
    for event in events:
        total += 1
        shown_clicks += event.click
        for name, policy in policies.items():
            if policy.pick(event) == event.shown:
                kept[name] += 1
                clicks[name] += event.click
                policy.learn(event)
    if total == 0:
        raise ValueError("no usable events")
    rows = []
    for name in policies:
        rate = clicks[name] / max(kept[name], 1)
        half = 1.96 * float(np.sqrt(rate * (1 - rate) / max(kept[name], 1)))
        rows.append({"policy": name, "kept_events": kept[name], "click_rate": rate, "low": rate - half, "high": rate + half})
    return {"events": total, "logged_click_rate": shown_clicks / total, "policies": rows}
