"""Figures for the README and reports. Each one is drawn from a saved result file."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
# Fixed colour per estimator, validated for colour-blind separation in this order.
ESTIMATORS = {
    "dm": ("Direct method", "#257de0", "o"),
    "ips": ("IPS", "#f47230", "s"),
    "snips": ("SNIPS", "#00b894", "^"),
    "dr": ("Doubly robust", "#f2a600", "D"),
}
HEADLINE_NAMES = {
    "random": "Equal split (A/B test)",
    "explore_then_commit": "A/B test on half, then the winner",
    "epsilon_greedy": "Epsilon-greedy",
    "ucb1": "UCB1",
    "kl_ucb": "KL-UCB",
    "thompson_bernoulli": "Thompson sampling",
}
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 11,
        "axes.titlelocation": "left",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.axisbelow": True,
        "legend.frameon": False,
    }
)


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def _title(fig, title: str, subtitle: str, gap: float = 0.45) -> None:
    """Place the heading ``gap`` inches above the axes, so spacing does not depend on figure height."""
    top, height = fig.subplotpars.top, fig.get_figheight()
    fig.text(0.01, top + (gap + 0.24) / height, title, fontsize=14, fontweight="bold")
    fig.text(0.01, top + gap / height, subtitle, fontsize=10, color=MUTED)


def ope_validation(result: dict, path: Path) -> None:
    rows = {(r["training"], r["overlap"], r["n"], r["estimator"]): r for r in result["summary"]}
    sizes = sorted({r["n"] for r in result["summary"]})
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True, sharey="col")
    fig.subplots_adjust(hspace=0.32, wspace=0.24, top=0.9)
    titles = {"bias": "Bias", "rmse": "RMSE", "coverage": "Coverage of the 95% interval"}
    for i, overlap in enumerate(("good", "poor")):
        ess = rows[("held_out", overlap, sizes[-1], "ips")]["mean_ess_ratio"]
        for j, (metric, title) in enumerate(titles.items()):
            ax = axes[i, j]
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            for k, (name, (label, color, marker)) in enumerate(ESTIMATORS.items()):
                values = [rows[("held_out", overlap, n, name)] for n in sizes]
                x = [n * 1.06 ** (k - 1.5) for n in sizes]
                error = [1.96 * v["bias_se"] for v in values] if metric == "bias" else None
                ax.errorbar(
                    x, [v[metric] for v in values], yerr=error, color=color, marker=marker, markersize=7,
                    linewidth=2, elinewidth=1.5, markeredgecolor="white", markeredgewidth=1, label=label,
                )  # fmt: skip
            if metric == "bias":
                ax.axhline(0, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)), zorder=1)
            if metric == "coverage":
                ax.axhline(0.95, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)), zorder=1)
                ax.set_ylim(0, 1.02)
                ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
                ax.text(sizes[0] * 0.9, 0.89, "target 95%", fontsize=9, color=MUTED, va="top")
            ax.set_title(f"{title}, {overlap} overlap")
            ax.set_xscale("log")
            ax.set_xticks(sizes, [f"{n:,}" for n in sizes])
            ax.minorticks_off()
            if i == 1:
                ax.set_xlabel("Logged rounds")
        axes[i, 0].set_ylabel(f"effective sample {ess:.0%} of log")
    # The rows share this axis, so its limit has to come from both of them.
    axes[0, 1].set_ylim(0, 1.05 * max(r["rmse"] for key, r in rows.items() if key[0] == "held_out" and key[3] in ESTIMATORS))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncols=4, bbox_to_anchor=(0.91, 0.9 + 0.62 / 6.4))
    _title(
        fig,
        "Off-policy estimates against the simulator's true value",
        f"{result['replications']} random problems per point. Target policies average a reward of about "
        f"{rows[('held_out', 'good', sizes[-1], 'dr')]['mean_true_value']:.2f}.",
        gap=0.72,
    )
    _save(fig, path)


def ope_leakage(result: dict, path: Path) -> None:
    rows = {(r["training"], r["overlap"], r["n"], r["estimator"]): r for r in result["summary"]}
    sizes = sorted({r["n"] for r in result["summary"]})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    fig.subplots_adjust(wspace=0.12, top=0.84)
    styles = {"same_log": ("Trained on the log that scores it", "#f47230", "s"), "held_out": ("Trained on earlier data", "#257de0", "o")}
    for ax, overlap in zip(axes, ("good", "poor"), strict=True):
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.axhline(0, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)), zorder=1)
        for training, (label, color, marker) in styles.items():
            values = [rows[(training, overlap, n, "dr")] for n in sizes]
            ax.errorbar(
                sizes, [v["bias"] for v in values], yerr=[1.96 * v["bias_se"] for v in values], color=color,
                marker=marker, markersize=7, linewidth=2, elinewidth=1.5, markeredgecolor="white", label=label,
            )  # fmt: skip
        ax.set_title(f"{overlap.capitalize()} overlap")
        ax.set_xscale("log")
        ax.set_xticks(sizes, [f"{n:,}" for n in sizes])
        ax.minorticks_off()
        ax.set_xlabel("Logged rounds")
    axes[0].set_ylabel("Bias of doubly robust")
    axes[1].legend(loc="upper right")
    _title(fig, "Scoring a policy on its own training log flatters it", "Bias with 95% intervals over random problems.")
    _save(fig, path)


def benchmark(result: dict, path: Path) -> None:
    scenarios = list(dict.fromkeys(row["scenario"] for row in result["rows"]))
    columns = 3
    lines = -(-len(scenarios) // columns)
    fig, axes = plt.subplots(lines, columns, figsize=(13, 2.75 * lines))
    fig.subplots_adjust(hspace=0.42, wspace=0.55, top=0.94)
    for ax, scenario in zip(axes.flat, scenarios, strict=False):
        rows = sorted((r for r in result["rows"] if r["scenario"] == scenario), key=lambda r: -r["mean_regret"])
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        for y, row in enumerate(rows):
            color = "#257de0" if row["tied_with_best"] else "#9a9a9a"
            ax.plot([row["regret_ci_low"], row["regret_ci_high"]], [y, y], color=color, linewidth=2)
            ax.plot(row["mean_regret"], y, "o", color=color, markersize=7, markeredgecolor="white")
        ax.set_yticks(range(len(rows)), [r["policy"] for r in rows], fontsize=8.5)
        ax.set_xlim(left=0)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
        ax.set_title(f"{scenario} {rows[0]['label']}")
    for ax in axes.flat[len(scenarios) :]:
        ax.axis("off")
    corner = axes.flat[-1]
    corner.plot([], [], "o-", color="#257de0", label="Lowest regret, or not separable from it")
    corner.plot([], [], "o-", color="#9a9a9a", label="Higher regret")
    corner.legend(loc="center")
    _title(
        fig,
        "Cumulative pseudo-regret by scenario (lower is better)",
        f"Mean and 95% interval over {len(result['seeds'])} seeds, {result['horizon']:,} rounds.",
    )
    _save(fig, path)


def open_bandit(result: dict, path: Path) -> None:
    names = {
        "assume_no_change": "Assume BTS = random",
        "dm": "Direct method",
        "ips": "IPS",
        "snips": "SNIPS",
        "dr": "Doubly robust",
        "switch_dr": "Switch-DR",
    }
    campaigns = result["campaigns"]
    fig, axes = plt.subplots(1, len(campaigns), figsize=(12, 3.3), sharey=True)
    fig.subplots_adjust(wspace=0.08, top=0.82)
    for ax, (campaign, row) in zip(axes, campaigns.items(), strict=True):
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        truth = row["true_bts_click_rate"]["value"]
        ax.axvline(truth, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)), zorder=1)
        for y, key in enumerate(reversed(names)):
            estimate = row["estimates"][key]
            color = "#9a9a9a" if key == "assume_no_change" else "#257de0"
            ax.plot([estimate["low"], estimate["high"]], [y, y], color=color, linewidth=2)
            ax.plot(estimate["value"], y, "o", color=color, markersize=8, markeredgecolor="white")
        ax.set_yticks(range(len(names)), list(reversed(names.values())))
        ax.set_ylim(-0.5, len(names) + 0.1)
        ax.text(truth, len(names) - 0.35, f"BTS really got {truth:.2%} ", ha="right", fontsize=9, color=MUTED)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.2%}")
        ax.locator_params(axis="x", nbins=5)
        ax.set_title(f"Campaign: {campaign}")
        ax.set_xlabel("Click rate")
    _title(
        fig,
        "Predicting the BTS click rate from the random policy's log",
        "Open Bandit Dataset, full release. Points with 95% intervals.",
    )
    _save(fig, path)


def headline_tests(result: dict, path: Path) -> None:
    rows = sorted((r for r in result["rows"] if r["policy"] != "random"), key=lambda r: r["extra_clicks"][0])
    rows = [next(r for r in result["rows"] if r["policy"] == "random"), *rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.3), sharey=True)
    fig.subplots_adjust(wspace=0.08, top=0.82)
    panels = {
        "extra_clicks": "Extra clicks during the test, over an equal split",
        "kept_headline": "Click rate of the kept headline, over the average one",
    }
    for ax, (key, title) in zip(axes, panels.items(), strict=True):
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        for y, row in enumerate(rows):
            color = "#9a9a9a" if row["policy"] == "random" else "#257de0"
            value, low, high = row[key]
            ax.plot([low, high], [y, y], color=color, linewidth=2)
            ax.plot(value, y, "o", color=color, markersize=8, markeredgecolor="white")
            ax.annotate(f"{round(value, 3) + 0:+.1%}", (high, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
        ax.set_yticks(range(len(rows)), [HEADLINE_NAMES[r["policy"]] for r in rows])
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.set_title(title, fontsize=10)
        ax.margins(x=0.12)
        ax.set_xlim(left=min(0, ax.get_xlim()[0]))
    _title(
        fig,
        f"Bandits replayed on {result['tests']:,} real headline tests",
        "Upworthy Research Archive. Points with 95% intervals.",
    )
    _save(fig, path)


def real_customers(result: dict, path: Path) -> None:
    horizon = max(r["horizon"] for r in result["rows"])
    titles = {"conversion": "Learning from conversions", "net_profit": "Learning from net profit"}
    styles = {"generated": ("Generated customers", "#9a9a9a", "s", 0.14), "real": ("Real customers", "#257de0", "o", -0.14)}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    fig.subplots_adjust(wspace=0.42, top=0.84)
    for ax, (reward, title) in zip(axes, titles.items(), strict=True):
        rows = {(r["customers"], r["policy"]): r for r in result["rows"] if r["reward"] == reward and r["horizon"] == horizon}
        names = sorted({name for _, name in rows}, key=lambda name: rows[("real", name)]["gain_share"][0])
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.axvline(0, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)), zorder=1)
        for customers, (label, color, marker, shift) in styles.items():
            values = [rows[(customers, name)]["gain_share"] for name in names]
            y = [i + shift for i in range(len(names))]
            ax.hlines(y, [v[1] for v in values], [v[2] for v in values], color=color, linewidth=2)
            ax.plot([v[0] for v in values], y, marker, color=color, markersize=7, markeredgecolor="white", label=label)
        ax.set_yticks(range(len(names)), names, fontsize=9)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.set_title(title)
        ax.set_xlabel("Share of the possible gain over random offers")
    axes[1].legend(loc="lower right")
    _title(
        fig,
        "The same policies on generated and real customers",
        f"{result['replications']} runs of {horizon:,} customers. 100% is the best offer for every customer. Means with 95% intervals.",
    )
    _save(fig, path)
