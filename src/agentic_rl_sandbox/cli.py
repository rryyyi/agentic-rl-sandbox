"""Command-line entry point for a complete offline experiment."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from agentic_rl_sandbox.benchmark import BenchmarkConfig, run_benchmark, save_benchmark


def positive_integer(value: str) -> int:
    """Reject invalid workload sizes before starting an experiment."""
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def main(argv: list[str] | None = None) -> None:
    """Run matched policies and write reports, evidence and all training formats."""
    parser = argparse.ArgumentParser(description="Offline multi-agent RL simulation sandbox")
    commands = parser.add_subparsers(dest="command", required=True)
    benchmark = commands.add_parser("benchmark", help="Run matched-task policy comparison")
    benchmark.add_argument("--tasks", type=positive_integer, default=160)
    benchmark.add_argument("--seed", type=int, default=42)
    benchmark.add_argument("--group-size", type=positive_integer, default=6)
    benchmark.add_argument("--concurrency", type=positive_integer, default=16)
    benchmark.add_argument("--output", type=Path, default=Path("outputs/benchmark"))
    args = parser.parse_args(argv)
    try:
        config = BenchmarkConfig(
            tasks=args.tasks,
            seed=args.seed,
            group_size=args.group_size,
            concurrency=args.concurrency,
        )
    except ValueError as exc:
        parser.error(str(exc))
    result = asyncio.run(run_benchmark(config))
    save_benchmark(result, args.output)
    print(result.markdown())
    print(f"Reports, trajectories and SFT/DPO/GRPO JSONL: {args.output.resolve()}")
