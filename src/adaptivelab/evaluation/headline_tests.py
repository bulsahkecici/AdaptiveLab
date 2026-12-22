"""Replay the Upworthy A/B tests with bandits and compare the clicks.

The Upworthy Research Archive (Matias et al., 2021) holds the viewers and clicks of every
headline in 32,487 randomized tests. Each headline's real outcomes are shuffled into a stack.
A policy that shows a headline receives the next unseen outcome from its stack, so its clicks
are an unbiased estimate of what it would have earned. No click rate is fitted or assumed.

A stack must not run out, whatever the policy does. A replay therefore ends after 80% of the
viewers of the smallest headline. The outcomes left over score the headline a policy ends up
with, because nothing about them influenced the choice.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from adaptivelab.policies.registry import make_policy

FILES = tuple(f"upworthy-archive-{part}-packages-03.12.2020.csv" for part in ("exploratory", "confirmatory", "holdout"))
# The archive's authors doubt the randomization in this period and advise against using it.
UNRELIABLE = (pd.Timestamp("2013-06-25"), pd.Timestamp("2014-01-11"))
MIN_VIEWERS = 1000
PLAYED_SHARE = 0.8
# A policy sees results after every batch, as a website that updates every few minutes would.
BATCH = 50
AB_TEST = "random"
POLICIES = (AB_TEST, "explore_then_commit", "epsilon_greedy", "ucb1", "kl_ucb", "thompson_bernoulli")
CHECKPOINTS = (500, 1000, 1500, 2000, 2500, 3000)


@dataclass
class HeadlineTest:
    viewers: np.ndarray
    clicks: np.ndarray
    # Some packages differ only in text that viewers never saw.
    has_repeats: bool = False

    @property
    def horizon(self) -> int:
        return int(PLAYED_SHARE * self.viewers.min())


def _imbalance_p_value(viewers: np.ndarray) -> float:
    """Chi-square test of an equal split. Very small values mean the split was not random."""
    return float(stats.chisquare(viewers).pvalue)


def select_tests(packages: pd.DataFrame) -> tuple[list[HeadlineTest], dict[str, Any]]:
    """Tests that can be replayed, and what was left out."""
    created = pd.to_datetime(packages["created_at"], format="ISO8601")
    packages = packages.assign(created=created).sort_values("created", kind="stable")
    tests: list[HeadlineTest] = []
    imbalanced: dict[str, list[bool]] = {"unreliable": [], "reliable": []}
    too_small = 0
    for _, rows in packages.groupby("clickability_test_id", sort=False):
        viewers, clicks = rows["impressions"].to_numpy(np.int64), rows["clicks"].to_numpy(np.int64)
        unreliable = rows["created"].max() >= UNRELIABLE[0] and rows["created"].min() < UNRELIABLE[1]
        if len(rows) > 1:
            imbalanced["unreliable" if unreliable else "reliable"].append(_imbalance_p_value(viewers) < 0.001)
        if unreliable:
            continue
        if len(rows) < 2 or viewers.min() < MIN_VIEWERS:
            too_small += 1
            continue
        tests.append(HeadlineTest(viewers, clicks, bool(rows.duplicated(["headline", "eyecatcher_id"]).any())))
    summary = {
        "tests_in_archive": int(packages["clickability_test_id"].nunique()),
        "unreliable_period": len(imbalanced["unreliable"]),
        "too_small": too_small,
        "tests_used": len(tests),
        "imbalanced_share": {name: float(np.mean(flags)) if flags else None for name, flags in imbalanced.items()},
    }
    return tests, summary


def load_tests(folder: Path) -> tuple[list[HeadlineTest], dict[str, Any]]:
    columns = ["created_at", "clickability_test_id", "headline", "eyecatcher_id", "impressions", "clicks"]
    return select_tests(pd.concat([pd.read_csv(folder / name, usecols=columns) for name in FILES], ignore_index=True))


def replay_test(test: HeadlineTest, policy_name: str, seed: int, batch: int = BATCH) -> dict[str, Any]:
    """One policy on one test. The same seed gives every policy the same stacks."""
    n_arms, horizon = len(test.viewers), test.horizon
    shuffle, assign = np.random.default_rng([seed, 1]), np.random.default_rng([seed, 2])
    # The first headline of a test is better than average, and some policies start with the first arm.
    order = shuffle.permutation(n_arms)
    viewers, clicks = test.viewers[order], test.clicks[order]
    stacks = [shuffle.permutation(np.arange(n) < c) for n, c in zip(viewers, clicks, strict=True)]
    settings = {}
    if policy_name == "explore_then_commit":
        settings["explore_per_arm"] = max(1, horizon // 2 // n_arms)  # an A/B test on half of the viewers
    policy = make_policy(policy_name, n_arms, seed=seed, **settings)
    shown, clicked = np.zeros(n_arms, dtype=np.int64), np.zeros(n_arms, dtype=np.int64)
    path: list[int] = []
    for start in range(0, horizon, batch):
        size = min(batch, horizon - start)
        counts = assign.multinomial(size, policy.select().probabilities)
        for arm in np.flatnonzero(counts):
            outcomes = stacks[arm][shown[arm] : shown[arm] + counts[arm]]
            for outcome in outcomes:
                policy.update(int(arm), float(outcome))
            shown[arm] += counts[arm]
            clicked[arm] += int(outcomes.sum())
        path.append(int(clicked.sum()))
    # An equal split keeps the headline with the best click rate, a bandit the one it showed most.
    keep = int(np.argmax(clicked / np.maximum(shown, 1) if policy_name == AB_TEST else shown))
    unseen = (clicks - clicked) / (viewers - shown)
    return {"clicks": int(clicked.sum()), "path": path, "kept_rate": float(unseen[keep]), "average_rate": float(unseen.mean())}


def _replay_all(job: tuple[int, HeadlineTest, tuple[str, ...], int]) -> dict[str, dict[str, Any]]:
    seed, test, policies, batch = job
    return {name: replay_test(test, name, seed, batch) for name in policies}


def ratio_gain(values: np.ndarray, baseline: np.ndarray) -> list[float]:
    """sum(values) / sum(baseline) - 1 with a 95% interval over tests."""
    ratio = values.sum() / baseline.sum()
    error = np.sqrt(((values - ratio * baseline) ** 2).sum()) / baseline.sum()
    return [float(ratio - 1), float(ratio - 1 - 1.96 * error), float(ratio - 1 + 1.96 * error)]


def run_headline_study(
    tests: list[HeadlineTest], policies: tuple[str, ...] = POLICIES, batch: int = BATCH, workers: int = 1
) -> dict[str, Any]:
    """Every policy on every test, compared with an equal split of the same viewers."""
    jobs = [(seed, test, policies, batch) for seed, test in enumerate(tests)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            runs = list(pool.map(_replay_all, jobs, chunksize=50))
    else:
        runs = [_replay_all(job) for job in jobs]
    horizons = np.array([test.horizon for test in tests])
    rates = np.array([(test.clicks / test.viewers).mean() for test in tests])
    # Exact for an equal split, so only the policy adds noise to the comparison.
    equal_clicks = rates * horizons
    distinct = np.array([not test.has_repeats for test in tests])
    long = horizons >= CHECKPOINTS[-1]
    rows, growth = [], []
    for name in policies:
        results = [run[name] for run in runs]
        clicks = np.array([r["clicks"] for r in results], dtype=float)
        kept, average = (np.array([r[key] for r in results]) for key in ("kept_rate", "average_rate"))
        rows.append(
            {
                "policy": name,
                "click_rate": float(clicks.sum() / horizons.sum()),
                "extra_clicks": ratio_gain(clicks, equal_clicks),
                "kept_headline": ratio_gain(kept, average),
                "extra_clicks_distinct_only": ratio_gain(clicks[distinct], equal_clicks[distinct]) if distinct.any() else None,
            }
        )
        for viewers in CHECKPOINTS if long.any() else ():
            so_far = np.array([r["path"][viewers // batch - 1] for r, keep in zip(results, long, strict=True) if keep])
            growth.append({"policy": name, "viewers": viewers, "extra_clicks": ratio_gain(so_far, rates[long] * viewers)})
    return {
        "batch": batch,
        "tests": len(tests),
        "headlines": int(sum(len(test.viewers) for test in tests)),
        "viewers_replayed": int(horizons.sum()),
        "median_viewers_per_test": float(np.median(horizons)),
        "equal_split_click_rate": float(equal_clicks.sum() / horizons.sum()),
        "clear_difference_share": float(np.mean([_rates_differ(test) for test in tests])),
        "distinct_tests": int(distinct.sum()),
        "long_tests": int(long.sum()),
        "rows": rows,
        "growth": growth,
    }


def _rates_differ(test: HeadlineTest) -> bool:
    """Chi-square test at the 5% level that the headlines of a test do not all click alike."""
    if test.clicks.sum() == 0:
        return False
    table = np.vstack([test.clicks, test.viewers - test.clicks])
    return bool(stats.chi2_contingency(table).pvalue < 0.05)
