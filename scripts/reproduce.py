"""Regenerate every published number, table, and figure.

    python scripts/reproduce.py all          # everything
    python scripts/reproduce.py benchmark    # one study, then refresh the reports
    python scripts/reproduce.py render       # only rewrite tables and figures

Each study writes one JSON file to artifacts/benchmarks. The tables between the
`BEGIN GENERATED` markers in README.md and reports/ come from those files, so edit the
text around them and never the tables.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import time
from collections.abc import Callable
from pathlib import Path

import evaluate_public_data
import figures
import numpy as np

from adaptivelab.environments.bandits import OFFERS, EcommerceOfferEnv
from adaptivelab.evaluation.benchmark import run_benchmark
from adaptivelab.evaluation.drift_validation import run_drift_validation
from adaptivelab.evaluation.objective_study import run_objective_study
from adaptivelab.evaluation.ope_validation import ESTIMATORS, run_ope_validation
from adaptivelab.evaluation.rollout_validation import run_rollout_validation
from adaptivelab.policies.registry import POLICY_CATALOG, make_policy

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "benchmarks"
FIGURES = ROOT / "docs" / "figures"
NAMES = {"dm": "Direct method", "ips": "IPS", "snips": "SNIPS", "dr": "Doubly robust", "switch_dr": "Switch-DR"}


def _save(name: str, payload: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n")


def _load(name: str) -> dict | None:
    path = OUT / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


# --- studies -----------------------------------------------------------------


def benchmark(workers: int) -> None:
    run_benchmark(output_dir=OUT, workers=workers)


def neural_horizon(workers: int) -> None:
    """Neural policies against LinUCB on S14, with more data."""
    policies = ["random", "linucb", "linear_thompson", "neural_epsilon_greedy", "neural_ucb", "neural_thompson"]
    runs = [
        run_benchmark(["S14"], policies, seeds=list(range(100, 120)), horizon=horizon, workers=workers)
        for horizon in (1000, 3000, 10_000)
    ]
    rows = [{key: value for key, value in row.items() if key != "regret_by_seed"} for run in runs for row in run["rows"]]
    _save("neural_horizon", {"seeds": 20, "rows": rows})


def ope(workers: int) -> None:
    _save("ope_validation", run_ope_validation(workers=workers))


def drift(workers: int) -> None:
    _save("drift_validation", run_drift_validation(workers=workers))


def objective(workers: int) -> None:
    _save("objective_study", run_objective_study(workers=workers))


def rollout(workers: int) -> None:
    _save("rollout_validation", run_rollout_validation(workers=workers))


def yahoo(_: int) -> None:
    result = evaluate_public_data.evaluate_yahoo()
    if result["status"] == "completed":
        _save("yahoo", result)
    else:
        print("yahoo skipped. It needs a Webscope agreement. See docs/DATASETS.md")


def latency(_: int) -> None:
    """Decision time per policy after 500 updates on the offer simulator."""
    rows = []
    for name, info in POLICY_CATALOG.items():
        env = EcommerceOfferEnv(seed=1, reward_type="conversion")
        policy = make_policy(name, len(OFFERS), seed=1, context_dim=env.context_dim if info["contextual"] else None)
        for _ in range(500):
            context = env.context()
            action = policy.select(context).action
            policy.update(action, env.step(action, context=context).reward, context)
        samples = []
        for _ in range(500):
            context = env.context()
            start = time.perf_counter()
            policy.select(context)
            samples.append((time.perf_counter() - start) * 1000)
        p50, p95, p99 = np.percentile(samples, [50, 95, 99])
        rows.append({"policy": name, "p50_ms": p50, "p95_ms": p95, "p99_ms": p99})
    _save("latency", {"machine": f"{platform.system()} {platform.machine()}", "calls": 500, "rows": rows})


def open_bandit(_: int) -> None:
    result = evaluate_public_data.evaluate_open_bandit()
    if result["status"] == "completed":
        _save("open_bandit", result)
    else:
        print(f"open_bandit skipped. Download {result['download']} to {result['save_as']}")


def uplift(workers: int) -> None:
    results = {
        "hillstrom": evaluate_public_data.evaluate_hillstrom(workers),
        "criteo": evaluate_public_data.evaluate_criteo(workers),
    }
    missing = [name for name, result in results.items() if result["status"] == "missing"]
    if missing:
        print(f"uplift skipped. Missing files for: {', '.join(missing)}. See docs/DATASETS.md")
    else:
        _save("uplift", results)


def headlines(workers: int) -> None:
    result = evaluate_public_data.evaluate_headlines(workers)
    if result["status"] == "completed":
        _save("headline_tests", result)
    else:
        print("headlines skipped. Download the Upworthy files first. See docs/DATASETS.md")


def real_customers(workers: int) -> None:
    result = evaluate_public_data.evaluate_real_customers(workers)
    if result["status"] == "completed":
        _save("real_customers", result)
    else:
        print("real-customers skipped. Download Online Retail II first. See docs/DATASETS.md")


STUDIES: dict[str, Callable[[int], None]] = {
    "benchmark": benchmark,
    "neural-horizon": neural_horizon,
    "ope": ope,
    "drift": drift,
    "objective": objective,
    "rollout": rollout,
    "latency": latency,
    "open-bandit": open_bandit,
    "yahoo": yahoo,
    "uplift": uplift,
    "headlines": headlines,
    "real-customers": real_customers,
}


# --- tables ------------------------------------------------------------------


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def _fill(path: Path, block: str, content: str) -> None:
    text = path.read_text()
    begin, end = f"<!-- BEGIN GENERATED {block} -->", f"<!-- END GENERATED {block} -->"
    pattern = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.DOTALL)
    if len(pattern.findall(text)) != 1:
        raise SystemExit(f"{path} needs exactly one {block} block")
    path.write_text(pattern.sub(lambda _: f"{begin}\n{content}\n{end}", text))


def _ci(row: dict) -> str:
    return f"{row['mean_regret']:,.1f} [{row['regret_ci_low']:,.1f}, {row['regret_ci_high']:,.1f}]"


def render_benchmark(result: dict) -> None:
    summary, detail = [], []
    for scenario in dict.fromkeys(row["scenario"] for row in result["rows"]):
        rows = sorted((r for r in result["rows"] if r["scenario"] == scenario), key=lambda r: r["mean_regret"])
        best, tied = rows[0], [f"`{r['policy']}`" for r in rows[1:] if r["tied_with_best"]]
        random = next(r for r in rows if r["policy"] == "random")
        summary.append([f"{scenario} {best['label']}", f"`{best['policy']}`", _ci(best), ", ".join(tied) or "none", f"{random['mean_regret']:,.1f}"])  # fmt: skip
        body = [[f"`{r['policy']}`", _ci(r), "yes" if r["tied_with_best"] else "", f"{r['mean_reward']:,.1f}"] for r in rows]
        detail.append(f"### {scenario} {best['label']}\n\n" + _table(["Policy", "Mean regret [95% CI]", "Best or tied", "Mean reward"], body))
    header = ["Scenario", "Lowest regret", "Mean regret [95% CI]", "Not separable from it", "Random"]
    setup = f"{len(result['seeds'])} seeds, {result['horizon']:,} rounds, config `{result['config_hash']}`."
    report = ROOT / "reports" / "ALGORITHM_COMPARISON_REPORT.md"
    _fill(report, "benchmark-summary", f"{setup}\n\n{_table(header, summary)}")
    _fill(report, "benchmark-detail", "\n\n".join(detail))
    _fill(ROOT / "README.md", "benchmark-summary", f"{setup}\n\n{_table(header, summary)}")
    figures.benchmark(result, FIGURES / "benchmark.png")


def render_neural_horizon(result: dict) -> None:
    rows = [[f"{r['horizon']:,}", f"`{r['policy']}`", _ci(r), "yes" if r["tied_with_best"] else ""] for r in result["rows"]]
    content = f"S14, {result['seeds']} seeds.\n\n" + _table(["Rounds", "Policy", "Mean regret [95% CI]", "Best or tied"], rows)
    _fill(ROOT / "reports" / "SCIENTIFIC_VALIDATION_REPORT.md", "neural-horizon", content)


def render_ope(result: dict) -> None:
    sections = []
    for training, title in (("held_out", "Target trained on earlier data"), ("same_log", "Target trained on the log that scores it")):
        rows = []
        for row in result["summary"]:
            if row["training"] == training:
                rows.append([
                    row["overlap"], f"{row['n']:,}", NAMES[row["estimator"]],
                    f"{row['bias']:+.4f} ± {1.96 * row['bias_se']:.4f}", f"{row['rmse']:.4f}",
                    f"{row['coverage']:.0%}", f"{row['mean_interval_width']:.3f}", f"{row['mean_ess_ratio']:.2f}",
                ])  # fmt: skip
        order = {name: i for i, name in enumerate(NAMES.values())}
        rows.sort(key=lambda r: (r[0], int(r[1].replace(",", "")), order[r[2]]))
        header = ["Overlap", "Rounds", "Estimator", "Bias ± 95%", "RMSE", "Coverage", "Interval width", "ESS ratio"]
        sections.append(f"### {title}\n\n{_table(header, rows)}")
    _fill(ROOT / "reports" / "OFF_POLICY_EVALUATION_REPORT.md", "ope-validation", f"{result['replications']} random problems per row.\n\n" + "\n\n".join(sections))
    figures.ope_validation(result, FIGURES / "ope_validation.png")
    figures.ope_leakage(result, FIGURES / "ope_leakage.png")


def render_open_bandit(result: dict) -> None:
    size, rows, by_size = [], [], []
    for name, c in result["campaigns"].items():
        truth = c["true_bts_click_rate"]
        size.append([name, f"{c['n_random']:,}", f"{c['random_clicks']:,}", f"{c['n_bts']:,}", f"{c['bts_clicks']:,}", f"{c['ess_ratio']:.2f}", f"{c['max_weight']:.0f}"])
        rows.append([name, "**What BTS really got**", f"{truth['value']:.3%}", f"[{truth['low']:.3%}, {truth['high']:.3%}]", "", ""])
        for key in ("assume_no_change", *ESTIMATORS):
            e = c["estimates"][key]
            label = "Baseline: assume BTS = random" if key == "assume_no_change" else NAMES[key]
            rows.append([name, label, f"{e['value']:.3%}", f"[{e['low']:.3%}, {e['high']:.3%}]", f"{e['relative_error']:+.1%}", "yes" if e["interval_overlaps_truth"] else "no"])
        by_size.append([name, *(f"{r['relative_rmse']:.0%} (n={r['n']:,})" for r in c["error_by_log_size"])])
    content = "\n\n".join([
        _table(["Campaign", "Random rows", "Clicks", "BTS rows", "Clicks", "ESS ratio", "Largest weight"], size),
        _table(["Campaign", "Estimator", "Click rate", "95% interval", "Relative error", "Interval overlaps the truth"], rows),
        "Relative RMSE of SNIPS when only part of the random log is used (200 resamples):",
        _table(["Campaign", "Small sample", "Medium", "Full log"], by_size),
    ])  # fmt: skip
    _fill(ROOT / "reports" / "OFF_POLICY_EVALUATION_REPORT.md", "open-bandit", content)
    figures.open_bandit(result, FIGURES / "open_bandit.png")


def render_drift(result: dict) -> None:
    rows = []
    for row in result["rows"]:
        delay = "" if row["drop"] == 0 or row["median_delay"] is None else f"{row['median_delay']:.0f}"
        change = "none" if row["drop"] == 0 else f"{row['drop']:.0%} fewer sales"
        rows.append([f"`{row['policy']}`", row["reward_type"], change, f"{row['early_alarm_rate']:.0%}", f"{row['alarm_rate']:.0%}", delay])
    rises = {(r["policy"], r["reward_type"]): r["rise_alarm_rate"] for r in result["rows"]}
    rise_rows = [[f"`{policy}`", kind, f"{rate:.0%}"] for (policy, kind), rate in rises.items()]
    m = result["monitor"]
    content = "\n\n".join([
        f"{result['replications']} runs per row. The change comes after {result['stable_rewards']} rewards and lasts for {result['rewards_after_change']:,}. Warm-up {m['warmup']}, delta {m['delta']}, threshold {m['threshold']}.",
        _table(["Policy", "Reward", "Change", "Drop alarm before the change", "Drop alarm after it", "Median delay (rewards)"], rows),
        "Runs with a `rise` alarm when nothing changed:",
        _table(["Policy", "Reward", "Runs"], rise_rows),
    ])  # fmt: skip
    _fill(ROOT / "reports" / "DRIFT_DETECTION_REPORT.md", "drift", content)


def render_objective(result: dict) -> None:
    labels = {
        "random": "Random offers",
        "conversion": "Learns from conversions",
        "net_profit": "Learns from net profit",
        "best_conversion": "Oracle for conversion",
        "best_net_profit": "Oracle for net profit",
    }

    def cell(interval: list[float], percent: bool) -> str:
        return "{:.2%} [{:.2%}, {:.2%}]".format(*interval) if percent else "{:.2f} [{:.2f}, {:.2f}]".format(*interval)

    rows = [
        [f"{r['horizon']:,}", labels[r["policy"]], cell(r["profit"], False), cell(r["conversion"], True)]
        for r in result["rows"]
    ]
    gaps = [
        [f"{r['horizon']:,}", cell(r["profit"], False), "{:+.2f} pp [{:+.2f}, {:+.2f}]".format(*(100 * v for v in r["conversion"]))]
        for r in result["profit_minus_conversion_learner"]
    ]
    content = "\n\n".join([
        f"{result['replications']} runs of `{result['policy']}`. Values are expected amounts per customer, with 95% intervals.",
        _table(["Customers", "Policy", "Net profit", "Conversion"], rows),
        "Profit learner minus conversion learner, paired by run:",
        _table(["Customers", "Net profit", "Conversion"], gaps),
    ])  # fmt: skip
    _fill(ROOT / "reports" / "SCIENTIFIC_VALIDATION_REPORT.md", "objective", content)


def render_latency(result: dict) -> None:
    rows = [[f"`{r['policy']}`", *(f"{r[k]:.3f}" for k in ("p50_ms", "p95_ms", "p99_ms"))] for r in result["rows"]]
    content = f"{result['machine']}, {result['calls']} calls per policy after 500 updates.\n\n" + _table(["Policy", "P50 ms", "P95 ms", "P99 ms"], rows)
    _fill(ROOT / "reports" / "PERFORMANCE_REPORT.md", "latency", content)


def render_uplift(result: dict) -> None:
    sections = []
    for name, title in (("hillstrom", "Hillstrom email experiment"), ("criteo", "Criteo Uplift v2.1, full file")):
        r = result[name]
        rows = []
        for learner, row in r["learners"].items():
            low, high = row["qini_ci"]
            mean = f"{row['mean_predicted_uplift']:.4f}" if "mean_predicted_uplift" in row else ""
            rows.append([learner.replace("_", " "), f"{1000 * row['qini_coefficient']:.2f}", f"[{1000 * low:.2f}, {1000 * high:.2f}]", mean])
        low, high = r["average_effect_ci"]
        sections.append(
            f"### {title}\n\nTrained on {r['n_train']:,} customers, scored on {r['n_held_out']:,} others. Outcome: visit. "
            f"Average effect {r['average_effect']:.4f} [{low:.4f}, {high:.4f}] "
            f"({r['treated_rate']:.4f} treated, {r['control_rate']:.4f} control).\n\n"
            + _table(["Learner", "Qini coefficient ×1000", "95% interval", "Mean predicted uplift"], rows)
        )
    _fill(ROOT / "reports" / "CAUSAL_UPLIFT_REPORT.md", "uplift", "\n\n".join(sections))


def render_rollout(result: dict) -> None:
    rows = [
        [r["reward"].replace("_", " "), f"{r['effect']:+.0%}" if r["effect"] else "equal", f"{r['completed']:.1%}", f"{r['rolled_back']:.1%}", f"{r['median_customers']:,.0f}", f"{r['median_exposed']:,.0f}"]
        for r in result["rollout"]
    ]  # fmt: skip
    guards = [
        [f"{r['rate_over_limit'] * result['conversion_limit']:.1%}", f"{r['trip_rate']:.1%}", f"{r['median_outcomes']:,.0f}" if r["median_outcomes"] else ""]
        for r in result["guardrail"]
    ]
    content = "\n\n".join([
        f"{result['replications']} simulated rollouts per row, from the canary on. The current policy converts {result['baseline_conversion']:.0%}. The gate is checked every {result['check_every']} customers.",
        _table(["Reward", "Candidate's true effect", "Rolled out", "Rolled back", "Median customers until the decision", "Of those, served by the candidate"], rows),
        f"Conversion guardrail with a limit of {result['conversion_limit']:.0%}, over {result['guardrail_outcomes']:,} outcomes:",
        _table(["True conversion", "Stopped", "Median outcomes until the stop"], guards),
    ])  # fmt: skip
    _fill(ROOT / "reports" / "ROLLOUT_VALIDATION_REPORT.md", "rollout", content)


def render_yahoo(result: dict) -> None:
    rows = [[f"`{r['policy']}`", f"{r['kept_events']:,}", f"{r['click_rate']:.3%}", f"[{r['low']:.3%}, {r['high']:.3%}]"] for r in result["policies"]]
    content = f"{result['events']:,} events from {result['files']} files. Logged click rate {result['logged_click_rate']:.3%}.\n\n" + _table(["Policy", "Events kept", "Click rate", "95% interval"], rows)
    _fill(ROOT / "reports" / "OFF_POLICY_EVALUATION_REPORT.md", "yahoo", content)


def _percent(interval: list[float], digits: int = 1) -> str:
    value, low, high = (round(v, digits + 2) + 0 for v in interval)  # + 0 turns -0.0 into 0.0
    return f"{value:+.{digits}%} [{low:+.{digits}%}, {high:+.{digits}%}]"


def render_headlines(result: dict) -> None:
    rows = [
        [figures.HEADLINE_NAMES[r["policy"]], f"{r['click_rate']:.3%}", _percent(r["extra_clicks"]), _percent(r["kept_headline"]), _percent(r["extra_clicks_distinct_only"])]
        for r in result["rows"]
    ]  # fmt: skip
    growth: dict[str, list[str]] = {}
    for row in result["growth"]:
        growth.setdefault(row["policy"], [figures.HEADLINE_NAMES[row["policy"]]]).append(f"{row['extra_clicks'][0]:+.1%}")
    viewers = list(dict.fromkeys(row["viewers"] for row in result["growth"]))
    share = result["imbalanced_share"]
    selection = [
        ["Tests in the archive", f"{result['tests_in_archive']:,}"],
        ["Left out: unreliable randomization, 25 June 2013 to 10 January 2014", f"{result['unreliable_period']:,}"],
        ["Left out: a headline with fewer than 1,000 viewers", f"{result['too_small']:,}"],
        ["Replayed", f"{result['tests_used']:,}"],
    ]
    content = "\n\n".join([
        _table(["Tests", "Number"], selection),
        f"{result['headlines']:,} headlines and {result['viewers_replayed']:,} replayed viewers, {result['median_viewers_per_test']:,.0f} in the median test. An equal split earns a click rate of {result['equal_split_click_rate']:.3%}. In {result['clear_difference_share']:.0%} of the tests the headlines differ at the 5% level.",
        _table(["Method", "Click rate", "Extra clicks over an equal split", "Kept headline over the average one", "Extra clicks, tests without repeated headlines"], rows),
        f"Extra clicks by the number of viewers so far, in the {result['long_tests']:,} tests with at least {viewers[-1]:,}:",
        _table(["Method", *(f"{v:,}" for v in viewers)], list(growth.values())),
        f"Share of tests whose split is too uneven for a random one (p < 0.001): {share['unreliable']:.0%} in the period left out, {share['reliable']:.1%} in the rest.",
    ])  # fmt: skip
    _fill(ROOT / "reports" / "HEADLINE_REPLAY_REPORT.md", "headlines", content)
    figures.headline_tests(result, FIGURES / "headline_tests.png")


def render_real_customers(result: dict) -> None:
    labels = {"generated": "Generated", "real": "Real"}

    def amount(row: dict, key: str) -> str:
        value, low, high = row[key]
        if row["reward"] == "conversion":
            return f"{value:.1%} [{low:.1%}, {high:.1%}]"
        return f"{value:.2f} [{low:.2f}, {high:.2f}]"

    last = max(r["horizon"] for r in result["rows"])
    base = [
        [r["reward"].replace("_", " "), labels[r["customers"]], *(amount(r, key) for key in ("random", "best_single_offer", "best_offer_per_customer")), f"{r['single_offer_share']:.0%}"]
        for reward in ("conversion", "net_profit") for r in result["baselines"] if r["horizon"] == last and r["reward"] == reward
    ]  # fmt: skip
    sections = []
    for reward in ("conversion", "net_profit"):
        for horizon in sorted({r["horizon"] for r in result["rows"]}):
            by_policy: dict[str, dict[str, dict]] = {}
            for r in result["rows"]:
                if r["reward"] == reward and r["horizon"] == horizon:
                    by_policy.setdefault(r["policy"], {})[r["customers"]] = r
            ordered = sorted(by_policy.items(), key=lambda item: -item[1]["real"]["gain_share"][0])
            body = []
            for name, pair in ordered:
                cells = []
                for customers in ("generated", "real"):
                    value, low, high = pair[customers]["gain_share"]
                    cells += [f"{value:.0%} [{low:.0%}, {high:.0%}]", "yes" if pair[customers]["tied_with_best"] else ""]
                body.append([f"`{name}`", *cells])
            header = ["Policy", "Generated", "Best or tied", "Real", "Best or tied"]
            sections.append(f"### {reward.replace('_', ' ').capitalize()}, {horizon:,} customers\n\n{_table(header, body)}")
    content = "\n\n".join([
        f"{result['orders']:,} real orders. {result['returning_share']:.0%} come from customers who had ordered before. {result['replications']} runs per row.",
        "Value per customer without any learning, over " + f"{last:,} customers:",
        _table(["Reward", "Customers", "Random offers", "Best single offer", "Best offer for each customer", "Share of the gain a single offer reaches"], base),
        "Share of the possible gain over random offers that each policy reaches while it learns:",
        *sections,
    ])  # fmt: skip
    _fill(ROOT / "reports" / "REAL_CUSTOMERS_REPORT.md", "real-customers", content)
    figures.real_customers(result, FIGURES / "real_customers.png")


RENDERERS: dict[str, Callable[[dict], None]] = {
    "benchmark_results": render_benchmark,
    "neural_horizon": render_neural_horizon,
    "ope_validation": render_ope,
    "open_bandit": render_open_bandit,
    "drift_validation": render_drift,
    "objective_study": render_objective,
    "rollout_validation": render_rollout,
    "yahoo": render_yahoo,
    "latency": render_latency,
    "uplift": render_uplift,
    "headline_tests": render_headlines,
    "real_customers": render_real_customers,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", nargs="+", choices=[*STUDIES, "all", "render"])
    parser.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 2) - 2)))
    args = parser.parse_args()
    for name, study in STUDIES.items():
        if name in args.study or "all" in args.study:
            start = time.perf_counter()
            study(args.workers)
            print(f"{name}: {time.perf_counter() - start:.0f}s", flush=True)
    for name, renderer in RENDERERS.items():
        result = _load(name)
        if result is not None:
            renderer(result)


if __name__ == "__main__":
    main()
