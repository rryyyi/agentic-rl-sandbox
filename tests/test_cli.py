"""Exercise matched benchmark arms and the public command as a subprocess."""

import json
import subprocess
import sys
from pathlib import Path

from agentic_rl_sandbox.benchmark import BenchmarkConfig, run_benchmark, save_benchmark


async def test_matched_tasks_and_candidate_costs(tmp_path: Path) -> None:
    result = await run_benchmark(BenchmarkConfig(tasks=5, group_size=3, seed=42))
    assert [arm.candidates for arm in result.metrics] == [5, 5, 15]
    assert all(len(arm.selected) == 5 for arm in result.arms)
    task_sets = [{s.trajectory.task_seed for s in arm.scored} for arm in result.arms]
    assert task_sets[0] == task_sets[1] == task_sets[2]
    assert all(m.total_steps >= m.average_steps * 5 - 1e-8 for m in result.metrics)
    save_benchmark(result, tmp_path)
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["config"]["seed"] == 42
    assert (tmp_path / "report.md").is_file()
    assert (tmp_path / "training" / "grpo.jsonl").is_file()


def test_cli_end_to_end_and_invalid_arguments(tmp_path: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "agentic_rl_sandbox",
            "benchmark",
            "--tasks",
            "4",
            "--group-size",
            "3",
            "--output",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert completed.returncode == 0, completed.stderr
    assert "Group-Rollout+Verifier" in completed.stdout
    assert len((tmp_path / "training" / "grpo.jsonl").read_text().splitlines()) == 12
    bad = subprocess.run(
        [
            sys.executable,
            "-m",
            "agentic_rl_sandbox",
            "benchmark",
            "--tasks",
            "0",
        ],
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0
    assert "positive" in bad.stderr
