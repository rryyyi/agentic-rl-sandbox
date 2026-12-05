"""Shared, matched-task experiments for CLI reports and publication figures."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from pydantic import Field

from agentic_rl_sandbox.exporter import export_training
from agentic_rl_sandbox.policies import MockLLMPolicy, PolicyConfig
from agentic_rl_sandbox.rollout import AsyncRolloutEngine
from agentic_rl_sandbox.schemas import Contract, EnvironmentConfig, ScoredTrajectory
from agentic_rl_sandbox.verifier import score_groups


class BenchmarkConfig(Contract):
    """All experiment knobs are serialized alongside measured metrics."""

    tasks: int = Field(default=160, ge=1, le=100000)
    seed: int = 42
    group_size: int = Field(default=6, ge=1, le=128)
    concurrency: int = Field(default=16, ge=1, le=1024)
    baseline_memory: int = Field(default=2, ge=0)
    enhanced_memory: int = Field(default=12, ge=0)
    noise: float = Field(default=0.22, ge=0, le=1)
    temperature: float = Field(default=0.9, ge=0, le=2)
    environment: EnvironmentConfig = Field(default_factory=EnvironmentConfig)


class ArmMetrics(Contract):
    """Selected-path metrics plus all-candidate action cost."""

    name: str
    task_success_rate: float
    mean_reward: float
    average_steps: float
    candidates: int
    total_steps: int
    group_size: int


class BenchmarkArm(Contract):
    """Full sample evidence and deterministic best-of-group selection."""

    name: str
    policy_config: PolicyConfig
    scored: list[ScoredTrajectory]
    selected: list[ScoredTrajectory]


class BenchmarkResult(Contract):
    """Reproducible configuration, raw evidence and computed aggregates."""

    config: BenchmarkConfig
    metrics: list[ArmMetrics]
    arms: list[BenchmarkArm]

    def markdown(self) -> str:
        """Render one metrics table without inventing or rounding source data early."""
        lines = [
            "| Policy | Task success | Mean reward | Avg. selected steps | Candidates | "
            "Total sampled steps |",
            "|:--|--:|--:|--:|--:|--:|",
        ]
        for metric in self.metrics:
            lines.append(
                f"| {metric.name} | {metric.task_success_rate:.1%} | {metric.mean_reward:.3f} "
                f"| {metric.average_steps:.2f} | {metric.candidates} | {metric.total_steps} |"
            )
        return "\n".join(lines) + "\n"


async def run_benchmark(config: BenchmarkConfig | None = None) -> BenchmarkResult:
    """Compare memory ablation and best-of-N on identical seeded task environments."""
    settings = config or BenchmarkConfig()
    seeds = list(range(settings.seed, settings.seed + settings.tasks))
    arms: list[BenchmarkArm] = []
    metrics: list[ArmMetrics] = []
    specifications = [
        ("Baseline", settings.baseline_memory, 1),
        ("Memory-Enhanced", settings.enhanced_memory, 1),
        ("Group-Rollout+Verifier", settings.enhanced_memory, settings.group_size),
    ]
    for name, memory, group_size in specifications:
        policy_config = PolicyConfig(
            noise=settings.noise,
            temperature=settings.temperature,
            memory_window=memory,
        )

        def factory(seed: int, config: PolicyConfig = policy_config) -> MockLLMPolicy:
            return MockLLMPolicy(config, seed)

        trajectories = await AsyncRolloutEngine(
            factory,
            settings.environment,
            settings.concurrency,
        ).run(seeds, group_size)
        scored = await score_groups(trajectories)
        groups: dict[str, list[ScoredTrajectory]] = defaultdict(list)
        for sample in scored:
            groups[sample.trajectory.group_id].append(sample)
        selected = [max(group, key=lambda s: s.evaluation.reward) for group in groups.values()]
        arms.append(
            BenchmarkArm(
                name=name,
                policy_config=policy_config,
                scored=scored,
                selected=selected,
            )
        )
        metrics.append(
            ArmMetrics(
                name=name,
                task_success_rate=fmean(float(s.evaluation.success) for s in selected),
                mean_reward=fmean(s.evaluation.reward for s in selected),
                average_steps=fmean(len(s.trajectory.steps) for s in selected),
                candidates=len(scored),
                total_steps=sum(len(s.trajectory.steps) for s in scored),
                group_size=group_size,
            )
        )
    return BenchmarkResult(config=settings, arms=arms, metrics=metrics)


def save_benchmark(result: BenchmarkResult, output_dir: str | Path) -> None:
    """Persist source metrics, all traces, failure counts and selected-arm training data."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    counts = export_training(result.arms[-1].scored, destination / "training")
    failures = Counter(
        sample.evaluation.failure_cause
        for arm in result.arms
        for sample in arm.scored
        if sample.evaluation.failure_cause is not None
    )
    summary = {
        "config": result.config.model_dump(),
        "metrics": [metric.model_dump() for metric in result.metrics],
        "exports": counts,
        "failure_counts_all_candidates": dict(failures),
    }
    (destination / "report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (destination / "report.md").write_text(result.markdown(), encoding="utf-8")
    with (destination / "trajectories.jsonl").open("w", encoding="utf-8") as stream:
        for arm in result.arms:
            for sample in arm.scored:
                stream.write(
                    json.dumps(
                        {"arm": arm.name, **sample.model_dump()},
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n"
                )
