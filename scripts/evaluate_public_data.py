"""Evaluations on locally downloaded public datasets. Large files stay out of Git.

Run through `make public-data`, which also refreshes the reports.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from adaptivelab.causal.uplift import (
    CausalForestProxy,
    DoublyRobustLearner,
    SLearner,
    TLearner,
    XLearner,
    qini_curve,
    qini_interval,
    split_half,
    uplift_calibration,
)
from adaptivelab.environments import retail
from adaptivelab.evaluation import headline_tests
from adaptivelab.evaluation.real_customers import run_real_customer_study
from adaptivelab.off_policy.open_bandit import ARCHIVE_URL, evaluate_random_to_bts, load_log
from adaptivelab.off_policy.yahoo import read_events, replay

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "processed"
LEARNERS = {
    "s_learner": SLearner,
    "t_learner": TLearner,
    "x_learner": XLearner,
    "doubly_robust": DoublyRobustLearner,
    "causal_forest": CausalForestProxy,
}


def evaluate_open_bandit() -> dict:
    archive = RAW / "obd_full" / "open_bandit_dataset.zip"
    if not archive.exists():
        return {"status": "missing", "download": ARCHIVE_URL, "save_as": str(archive.relative_to(ROOT))}
    campaigns = {
        name: evaluate_random_to_bts(load_log(archive, CACHE, "random", name), load_log(archive, CACHE, "bts", name))
        for name in ("all", "men", "women")
    }
    return {"status": "completed", "dataset": "Open Bandit Dataset, full release", "campaigns": campaigns}


def evaluate_yahoo() -> dict:
    """Replay on Yahoo R6A. The files need a Webscope agreement, see docs/DATASETS.md."""
    files = sorted((RAW / "yahoo_r6a").glob("*.gz"))
    if not files:
        return {"status": "missing"}
    skipped = [0]
    result = replay(read_events(files, skipped))
    return {"status": "completed", "files": len(files), "skipped_lines": skipped[0], **result}


def evaluate_headlines(workers: int = 1) -> dict:
    """Replay of the Upworthy headline tests. Takes about four minutes."""
    folder = RAW / "upworthy"
    if any(not (folder / name).exists() for name in headline_tests.FILES):
        return {"status": "missing"}
    tests, selection = headline_tests.load_tests(folder)
    return {"status": "completed", **selection, **headline_tests.run_headline_study(tests, workers=workers)}


def evaluate_real_customers(workers: int = 1) -> dict:
    """The offer simulator with orders from Online Retail II. Takes about seven minutes."""
    archive = RAW / "online_retail" / "online_retail_ii.zip"
    if not archive.exists():
        return {"status": "missing"}
    return {"status": "completed", **run_real_customer_study(retail.load_orders(archive, CACHE), workers=workers)}


def _score_learner(name: str, x: np.ndarray, treatment: np.ndarray, y: np.ndarray) -> dict:
    """Fit on one random half and score the other. `random_scores` is the baseline."""
    train, test = split_half(len(y), seed=0)
    result: dict = {}
    if name == "random_scores":
        scores = np.random.default_rng(0).random(len(test))
    else:
        model = LEARNERS[name]().fit(x[train], treatment[train], y[train])
        scores = model.predict_uplift(x[test])
        result["mean_predicted_uplift"] = float(scores.mean())
        result["calibration"] = uplift_calibration(scores, treatment[test], y[test])
        if isinstance(model, CausalForestProxy):
            result["backend"] = model.backend
    result["qini_coefficient"] = qini_curve(scores, treatment[test], y[test])["qini_coefficient"]
    result["qini_ci"] = list(qini_interval(scores, treatment[test], y[test]))
    return result


def _evaluate_uplift(x: np.ndarray, treatment: np.ndarray, y: np.ndarray, workers: int) -> dict:
    names = [*LEARNERS, "random_scores"]
    # One process per learner. The arrays are shared through memory maps, not copied.
    scored = Parallel(n_jobs=min(workers, len(names)))(delayed(_score_learner)(name, x, treatment, y) for name in names)
    treated, control = y[treatment == 1], y[treatment == 0]
    half = 1.96 * float(np.sqrt(treated.var(ddof=1) / len(treated) + control.var(ddof=1) / len(control)))
    effect = float(treated.mean() - control.mean())
    return {
        "status": "completed",
        "n_train": len(y) // 2,
        "n_held_out": len(y) - len(y) // 2,
        "treated_rate": float(treated.mean()),
        "control_rate": float(control.mean()),
        "average_effect": effect,
        "average_effect_ci": [effect - half, effect + half],
        "learners": dict(zip(names, scored, strict=True)),
    }


def evaluate_hillstrom(workers: int = 1) -> dict:
    path = RAW / "hillstrom.csv"
    if not path.exists():
        return {"status": "missing"}
    frame = pd.read_csv(path)
    columns = ["recency", "history", "mens", "womens", "newbie", "zip_code", "channel"]
    x = pd.get_dummies(frame[columns]).to_numpy(dtype=float)
    treatment = (frame["segment"] != "No E-Mail").to_numpy(dtype=int)
    return _evaluate_uplift(x, treatment, frame["visit"].to_numpy(dtype=float), workers)


def evaluate_criteo(workers: int = 1) -> dict:
    """All 13,979,592 rows. The slowest learner, the causal forest, needs about 45 minutes."""
    path = RAW / "criteo" / "criteo-research-uplift-v2.1.csv.gz"
    if not path.exists():
        return {"status": "missing"}
    columns = [f"f{i}" for i in range(12)]
    frame = pd.read_csv(path, usecols=[*columns, "treatment", "visit"])
    x = frame[columns].to_numpy(dtype=float)
    treatment, y = frame["treatment"].to_numpy(dtype=int), frame["visit"].to_numpy(dtype=float)
    del frame
    return _evaluate_uplift(x, treatment, y, workers)
