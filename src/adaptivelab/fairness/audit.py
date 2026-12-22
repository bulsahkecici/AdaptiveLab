"""Segment exposure and reward summaries."""

from __future__ import annotations

from collections import defaultdict

import numpy as np


def segment_audit(records: list[dict], segment_key: str = "customer_segment") -> dict:
    by_segment: dict[str, list[dict]] = defaultdict(list)
    for row in records:
        by_segment[str(row.get(segment_key, "unknown"))].append(row)
    report: dict[str, dict] = {}
    for segment, rows in by_segment.items():
        actions = [row["selected_action"] for row in rows]
        rewards = [row["reward"] for row in rows if row.get("reward") is not None]
        report[segment] = {
            "n": len(rows),
            "exposure": {action: actions.count(action) / len(actions) for action in sorted(set(actions))},
            "mean_reward": float(np.mean(rewards)) if rewards else None,
            "pending_rewards": sum(row.get("reward") is None for row in rows),
        }
    gaps = _exposure_gaps(report)
    widest = max(gaps, key=lambda action: gaps[action]["gap"], default=None)
    return {
        "segments": report,
        "exposure_gaps": gaps,
        "allocation_disparity": gaps[widest]["gap"] if widest is not None else 0.0,
        "widest_gap_action": widest if widest is not None and gaps[widest]["gap"] > 0 else None,
        "note": "Largest difference in how often two segments receive the same offer. Descriptive only.",
    }


def _exposure_gaps(report: dict[str, dict]) -> dict[str, dict]:
    """For each offer, compare the segment that sees it most with the one that sees it least."""
    actions = sorted({action for row in report.values() for action in row["exposure"]})
    gaps = {}
    for action in actions:
        rates = {segment: row["exposure"].get(action, 0.0) for segment, row in report.items()}
        most = max(rates, key=lambda segment: rates[segment])
        least = min(rates, key=lambda segment: rates[segment])
        gaps[action] = {"gap": rates[most] - rates[least], "most_exposed": most, "least_exposed": least}
    return gaps
