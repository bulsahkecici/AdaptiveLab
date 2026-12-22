"""The real file needs an agreement, so these tests write one in the same layout."""

import gzip

import numpy as np
import pytest

from adaptivelab.contextual.policies import LinUCB
from adaptivelab.off_policy.yahoo import (
    ArticleLinUCB,
    ArticlePolicy,
    Event,
    parse_line,
    read_events,
    replay,
)

LINE = "1241160900 109513 0 |user 2:0.000012 3:0.1 4:0.2 5:0.3 6:0.387988 1:1.000000 |109498 2:0.3 1:1.0 |109513 2:0.2 1:1.0"


def test_a_line_is_parsed_by_feature_number():
    event = parse_line(LINE)
    assert (event.shown, event.click, event.pool) == ("109513", 0, ["109498", "109513"])
    assert event.user.tolist() == [1.0, 0.000012, 0.1, 0.2, 0.3, 0.387988]


@pytest.mark.parametrize(
    "line",
    ["", "garbage", LINE.replace("109513 0 ", "999 0 "), LINE.replace(" 3:0.1", ""), LINE.replace("2:0.000012", "9:1"), LINE.replace(" 0 |", " 7 |")],
)
def test_unusable_lines_are_skipped(line):
    assert parse_line(line) is None


def test_replay_recovers_known_click_rates(tmp_path):
    """Two user groups like different articles, and one article joins the pool later."""
    rng = np.random.default_rng(0)
    lines, n = [], 30_000
    for i in range(n):
        group = int(rng.integers(2))
        pool = ["100", "101", "102"] + (["103"] if i > n // 2 else [])
        shown = pool[int(rng.integers(len(pool)))]
        rate = 0.5 if shown == ("100", "101")[group] else 0.1
        user = f"2:{group} 3:{1 - group} 4:0 5:0 6:0 1:1"
        lines.append(f"{i} {shown} {int(rng.random() < rate)} |user {user} " + " ".join(f"|{a} 1:1 2:0" for a in pool))
    path = tmp_path / "day.gz"
    with gzip.open(path, "wt") as handle:
        handle.write("\n".join([*lines, "broken line"]))
    skipped = [0]
    result = replay(read_events([path], skipped))
    rows = {row["policy"]: row for row in result["policies"]}
    assert result["events"] == n and skipped == [1]
    assert rows["random"]["low"] < result["logged_click_rate"] < rows["random"]["high"]
    assert rows["linucb"]["click_rate"] == pytest.approx(0.5, abs=0.04)
    assert rows["ucb1"]["click_rate"] < 0.35  # without user features, 0.3 is the best possible


def test_article_linucb_agrees_with_the_package_policy():
    rng = np.random.default_rng(1)
    fast, reference = ArticleLinUCB(capacity=2), LinUCB(5, 6, alpha=0.8)
    pool = [str(i) for i in range(5)]
    for _ in range(200):
        user, arm, click = rng.random(6), int(rng.integers(5)), int(rng.integers(2))
        event = Event(pool[arm], click, user, pool)
        fast.pick(event)
        fast.learn(event)
        reference.update(arm, click, user)
    user = rng.random(6)
    slots = np.array([fast.slots[name] for name in pool])
    assert np.allclose(fast.scores(slots, user), reference.scores(user)[0])


def test_policies_learn_only_from_the_events_they_matched(monkeypatch):
    """Learning from ignored events would show a policy clicks it could not have seen."""
    learned = []
    original = ArticlePolicy.learn
    monkeypatch.setattr(ArticlePolicy, "learn", lambda self, event: (learned.append(self), original(self, event)))
    rng = np.random.default_rng(2)
    events = [Event(str(rng.integers(4)), 1, np.ones(6), ["0", "1", "2", "3"]) for _ in range(400)]
    rows = replay(events)["policies"]
    assert len(learned) == sum(row["kept_events"] for row in rows) < 3 * len(events)
