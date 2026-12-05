"""Run real matched-task experiments and render reproducible 220-DPI figures.

Usage: python scripts/generate_visuals.py [--tasks 160] [--seed 42]
Install the package with the visuals extra before running this script.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from agentic_rl_sandbox.benchmark import (  # noqa: E402
    BenchmarkConfig,
    BenchmarkResult,
    run_benchmark,
    save_benchmark,
)

ROOT = Path(__file__).resolve().parents[1]
COLORS = ["#60a5fa", "#34d399", "#c084fc", "#fbbf24"]
BACKGROUND = "#0b1220"


def configure_style() -> None:
    """Use a legible dark palette and consistent scientific figure typography."""
    plt.rcParams.update(
        {
            "figure.facecolor": BACKGROUND,
            "axes.facecolor": "#111c2e",
            "savefig.facecolor": BACKGROUND,
            "text.color": "#e5edf8",
            "axes.labelcolor": "#cbd5e1",
            "xtick.color": "#b9c8db",
            "ytick.color": "#b9c8db",
            "axes.edgecolor": "#30425b",
            "grid.color": "#30425b",
            "grid.alpha": 0.45,
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def policy_figure(result: BenchmarkResult, assets: Path) -> None:
    """Compare metrics on separate axes so incompatible units remain explicit."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 6), layout="constrained")
    labels = ["Baseline", "Memory\nEnhanced", "Group +\nVerifier"]
    series = [
        ("Task success rate", [m.task_success_rate * 100 for m in result.metrics], "%", 110),
        ("Mean selected reward", [m.mean_reward for m in result.metrics], "reward", 1.12),
        ("Average selected steps", [m.average_steps for m in result.metrics], "actions", None),
    ]
    for axis, (title, values, unit, limit) in zip(axes, series, strict=True):
        bars = axis.bar(labels, values, color=COLORS[:3], width=0.6, zorder=3)
        axis.set_title(title, pad=17)
        axis.set_ylabel(unit)
        axis.grid(axis="y", zorder=0)
        axis.set_ylim(min(0, min(values) * 1.4), limit or max(values) * 1.25)
        axis.bar_label(
            bars,
            labels=[f"{v:.1f}" if unit != "reward" else f"{v:.3f}" for v in values],
            padding=7,
            color="#e5edf8",
            fontsize=12,
        )
    fig.suptitle("MEMORY & VERIFIED GROUP SEARCH", fontsize=21, fontweight="bold")
    fig.supxlabel(
        f"{result.config.tasks} matched tasks | seed {result.config.seed} | "
        f"group size {result.config.group_size} | best-of-N selection uses extra sampling",
        fontsize=11,
    )
    fig.savefig(assets / "policy_benchmark.png", dpi=220)
    plt.close(fig)


def reward_figure(result: BenchmarkResult, assets: Path) -> None:
    """Show every candidate, including failures and constant-reward groups."""
    samples = result.arms[-1].scored
    rewards = np.array([s.evaluation.reward for s in samples])
    advantages = np.array([s.advantage for s in samples])
    successes = np.array([s.evaluation.success for s in samples])
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), layout="constrained")
    bins = np.linspace(min(-0.4, float(rewards.min()) - 0.03), 1.0, 30)
    for success, color, label in [(False, COLORS[3], "Failed"), (True, COLORS[1], "Verified")]:
        axes[0].hist(
            rewards[successes == success],
            bins=bins,
            color=color,
            alpha=0.85,
            label=label,
            edgecolor=BACKGROUND,
        )
    axes[0].set(xlabel="Candidate reward", ylabel="Candidate count", title="Reward distribution")
    axes[0].legend(facecolor="#111c2e", labelcolor="#e5edf8")
    group_index = np.repeat(np.arange(result.config.tasks), result.config.group_size)
    axes[1].scatter(
        group_index,
        advantages,
        c=np.where(successes, COLORS[1], COLORS[3]),
        s=14,
        alpha=0.6,
        linewidths=0,
    )
    axes[1].axhline(0, color="#94a3b8", linewidth=1, linestyle="--")
    axes[1].set(
        xlabel="Task group index",
        ylabel="Group-normalized advantage",
        title="Within-task relative performance",
    )
    for axis in axes:
        axis.grid(alpha=0.25)
    fig.suptitle("GROUP ROLLOUT / REWARD GEOMETRY", fontsize=21, fontweight="bold")
    fig.supxlabel(
        f"{len(samples)} actual candidates | population standard deviation | "
        "constant-reward groups have zero advantage",
        fontsize=11,
    )
    fig.savefig(assets / "grpo_reward_distribution.png", dpi=220)
    plt.close(fig)


def failure_figure(result: BenchmarkResult, assets: Path) -> None:
    """Attribute failures across all arms; successes never enter the denominator."""
    names = ["Schema Violation", "Tool Timeout", "Loop Exceeded", "Suboptimal Plan"]
    counts = Counter(
        s.evaluation.failure_cause
        for arm in result.arms
        for s in arm.scored
        if not s.evaluation.success
    )
    values = [counts[name] for name in names]
    total = sum(values)
    fig, axes = plt.subplots(
        1, 2, figsize=(14, 6), layout="constrained", gridspec_kw={"width_ratios": [1, 1.3]}
    )
    if total:
        nonzero = [(value, color) for value, color in zip(values, COLORS, strict=True) if value]
        axes[0].pie(
            [v for v, _ in nonzero],
            colors=[c for _, c in nonzero],
            startangle=90,
            wedgeprops={"width": 0.28, "edgecolor": BACKGROUND},
            autopct="%1.1f%%",
            pctdistance=1.16,
            textprops={"fontsize": 11},
        )
    axes[0].text(
        0, 0, f"{total}\nfailures", ha="center", va="center", fontsize=24, fontweight="bold"
    )
    axes[0].set_title("Share of failed candidates", pad=20)
    bars = axes[1].barh(names, values, color=COLORS, height=0.58)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, max(values, default=0) * 1.32 + 1)
    axes[1].bar_label(
        bars,
        labels=[f"{v}  ({v / total:.1%})" if total else "0" for v in values],
        padding=7,
        color="#e5edf8",
    )
    axes[1].set(xlabel="Failed candidate count", title="Primary terminal cause")
    axes[1].grid(axis="x")
    fig.suptitle("FAILURE ATTRIBUTION / ACTIONABLE DIAGNOSTICS", fontsize=20, fontweight="bold")
    candidates = sum(m.candidates for m in result.metrics)
    fig.supxlabel(
        f"All three arms: {candidates} candidates | one primary cause per failure | "
        "recovered timeouts excluded",
        fontsize=11,
    )
    fig.savefig(assets / "failure_attribution.png", dpi=220)
    plt.close(fig)


def main() -> None:
    """Generate all figures and persist their actual experiment source."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = asyncio.run(run_benchmark(BenchmarkConfig(tasks=args.tasks, seed=args.seed)))
    assets = ROOT / "assets"
    assets.mkdir(exist_ok=True)
    save_benchmark(result, ROOT / "outputs" / "visuals")
    # Small committed summary; full traces remain available in the generated output directory.
    (assets / "benchmark_results.json").write_text(
        (ROOT / "outputs" / "visuals" / "report.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    configure_style()
    policy_figure(result, assets)
    reward_figure(result, assets)
    failure_figure(result, assets)
    print(result.markdown())
    print(f"Three 220-DPI figures saved to {assets}")


if __name__ == "__main__":
    main()
