"""Random-to-BTS evaluation on the full Open Bandit Dataset (Saito et al., 2020).

Two policies served the same site in the same week: uniform random, and Bernoulli
Thompson sampling (BTS). Estimating the BTS click rate from the random log alone and
comparing it with the click rate BTS really got is an evaluation with a known answer.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from adaptivelab.off_policy.estimators import intervals_from_terms, standard_error

ARCHIVE_URL = "https://research.zozo.com/data_release/open_bandit_dataset.zip"
_COLUMNS = ["timestamp", "item_id", "position", "click", "propensity_score"]
_HOURS = 24 * 7
_POSITIONS = 3
_START = np.datetime64("2019-11-24T00", "h")


@dataclass
class CampaignLog:
    hour: np.ndarray
    item: np.ndarray
    position: np.ndarray
    click: np.ndarray
    propensity: np.ndarray

    def __len__(self) -> int:
        return len(self.click)


def load_log(archive: Path, cache_dir: Path, policy: str, campaign: str) -> CampaignLog:
    """Read one policy's log from the archive. A compact copy is cached for later runs."""
    cache = cache_dir / f"obd_{policy}_{campaign}.npz"
    if not cache.exists():
        parts = []
        with zipfile.ZipFile(archive) as bundle:
            with bundle.open(f"open_bandit_dataset/{policy}/{campaign}/{campaign}.csv") as handle:
                for chunk in pd.read_csv(handle, usecols=_COLUMNS, chunksize=1_000_000):
                    # Every timestamp is UTC, so the first 13 characters are the hour.
                    stamp = chunk["timestamp"].str.slice(0, 13).str.replace(" ", "T")
                    hour = (stamp.to_numpy(dtype="datetime64[h]") - _START).astype(np.int16)
                    parts.append(
                        (
                            hour,
                            chunk["item_id"].to_numpy(np.int16),
                            chunk["position"].to_numpy(np.int8) - 1,
                            chunk["click"].to_numpy(np.int8),
                            chunk["propensity_score"].to_numpy(np.float32),
                        )
                    )
        columns = [np.concatenate(column) for column in zip(*parts, strict=True)]
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache, hour=columns[0], item=columns[1], position=columns[2], click=columns[3], propensity=columns[4]
        )
    with np.load(cache) as data:
        return CampaignLog(**{key: data[key] for key in ("hour", "item", "position", "click", "propensity")})


def exposure_table(log: CampaignLog, n_items: int) -> np.ndarray:
    """Share of traffic each item got, by hour and slot.

    BTS kept updating during the week, so its action probabilities move over time. They
    are read off its own exposures. Clicks are never touched, so nothing about the answer
    leaks into the estimate.
    """
    cell = (log.hour.astype(np.int64) * _POSITIONS + log.position) * n_items + log.item
    flat = np.bincount(cell, minlength=_HOURS * _POSITIONS * n_items).astype(float)
    counts = flat.reshape(_HOURS, _POSITIONS, n_items)
    totals = counts.sum(axis=2, keepdims=True)
    return np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)


def on_policy_value(bts: CampaignLog, random: CampaignLog) -> dict[str, float]:
    """Click rate BTS really got, on the same mix of hours and slots as the random log."""

    def cells(log: CampaignLog) -> np.ndarray:
        return log.hour.astype(np.int64) * _POSITIONS + log.position

    size = _HOURS * _POSITIONS
    share = np.bincount(cells(random), minlength=size) / len(random)
    views = np.bincount(cells(bts), minlength=size).astype(float)
    clicks = np.bincount(cells(bts), weights=bts.click, minlength=size)
    if np.any((share > 0) & (views == 0)):
        raise ValueError("BTS has no traffic in an hour and slot covered by the random log")
    rate = np.divide(clicks, views, out=np.zeros(size), where=views > 0)
    variance = np.divide(rate * (1 - rate), views, out=np.zeros(size), where=views > 0)
    value = float(share @ rate)
    half = 1.96 * float(np.sqrt((share**2) @ variance))
    return {"value": value, "low": value - half, "high": value + half}


def _click_model(
    random: CampaignLog, policy: np.ndarray, n_items: int, folds: int = 5, prior_views: float = 200.0
) -> tuple[np.ndarray, np.ndarray]:
    """Cross-fitted click rate per item and slot, shrunk to the slot average."""
    fold = np.random.default_rng(0).integers(0, folds, size=len(random))
    cell = random.position.astype(np.int64) * n_items + random.item
    size = _POSITIONS * n_items
    model_value = np.zeros(len(random))
    model_logged = np.zeros(len(random))
    for k in range(folds):
        train, test = fold != k, fold == k
        views = np.bincount(cell[train], minlength=size).reshape(_POSITIONS, n_items)
        clicks = np.bincount(cell[train], weights=random.click[train], minlength=size)
        clicks = clicks.reshape(_POSITIONS, n_items)
        average = clicks.sum(axis=1, keepdims=True) / views.sum(axis=1, keepdims=True)
        rate = (clicks + prior_views * average) / (views + prior_views)
        by_cell = np.einsum("hpa,pa->hp", policy, rate)
        model_value[test] = by_cell[random.hour[test], random.position[test]]
        model_logged[test] = rate[random.position[test], random.item[test]]
    return model_value, model_logged


def evaluate_random_to_bts(random: CampaignLog, bts: CampaignLog) -> dict[str, Any]:
    n_items = int(max(random.item.max(), bts.item.max())) + 1
    policy = exposure_table(bts, n_items)
    weights = policy[random.hour, random.position, random.item] / random.propensity.astype(float)
    clicks = random.click.astype(float)
    model_value, model_logged = _click_model(random, policy, n_items)
    truth = on_policy_value(bts, random)
    # Rows are not independent: one page view fills three slots, and visitors come back.
    # Clustering by hour makes these intervals 1.5 to 1.8 times as wide.
    estimates = intervals_from_terms(clicks, weights, model_value, model_logged, groups=random.hour)
    logging_rate = float(clicks.mean())
    half = 1.96 * standard_error(clicks, random.hour)
    # The baseline a useful estimator has to beat: assume BTS clicks like random.
    estimates["assume_no_change"] = {"value": logging_rate, "low": logging_rate - half, "high": logging_rate + half}
    for row in estimates.values():
        row["relative_error"] = (row["value"] - truth["value"]) / truth["value"]
        row["interval_overlaps_truth"] = bool(row["low"] <= truth["high"] and row["high"] >= truth["low"])
    return {
        "n_random": len(random),
        "random_clicks": int(random.click.sum()),
        "n_bts": len(bts),
        "bts_clicks": int(bts.click.sum()),
        "n_items": n_items,
        "true_bts_click_rate": truth,
        "estimates": estimates,
        "mean_weight": float(weights.mean()),
        "max_weight": float(weights.max()),
        "ess_ratio": float(weights.sum() ** 2 / np.sum(weights**2) / len(weights)),
        "error_by_log_size": _error_by_log_size(clicks, weights, truth["value"]),
    }


def _error_by_log_size(clicks: np.ndarray, weights: np.ndarray, truth: float, draws: int = 200) -> list[dict[str, float]]:
    """Relative RMSE of SNIPS when only part of the random log is available."""
    rng = np.random.default_rng(0)
    rows = []
    for n in (10_000, 100_000, len(clicks)):
        errors = []
        for _ in range(draws):
            idx = rng.integers(0, len(clicks), size=n)
            w = weights[idx]
            errors.append(float(w @ clicks[idx] / w.sum()) / truth - 1.0)
        rows.append({"n": n, "relative_rmse": float(np.sqrt(np.mean(np.square(errors))))})
    return rows
