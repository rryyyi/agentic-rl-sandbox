"""Training exports retain prompt identity, preference direction and group statistics."""

import json
from pathlib import Path

from agentic_rl_sandbox.exporter import export_training
from agentic_rl_sandbox.policies import MockLLMPolicy, PolicyConfig
from agentic_rl_sandbox.rollout import AsyncRolloutEngine
from agentic_rl_sandbox.verifier import score_groups


async def test_training_exports_and_task_safe_preferences(tmp_path: Path) -> None:
    trajectories = await AsyncRolloutEngine(
        lambda seed: MockLLMPolicy(PolicyConfig(noise=0.3), seed)
    ).run(list(range(12)), group_size=4)
    scored = await score_groups(trajectories)
    counts = export_training(scored, tmp_path)
    assert counts["grpo"] == 48
    assert counts["sft"] > 0
    assert counts["dpo"] > 0
    for name, count in counts.items():
        rows = [json.loads(line) for line in (tmp_path / f"{name}.jsonl").read_text().splitlines()]
        assert len(rows) == count
        assert all(row["prompt"] for row in rows)
        if name == "sft":
            assert all(
                any(message["role"] == "tool" for message in row["messages"]) for row in rows
            )
        if name == "dpo":
            assert all(
                row["metadata"]["chosen_reward"] > row["metadata"]["rejected_reward"]
                for row in rows
            )
        if name == "grpo":
            assert all("advantage" in row and "group_id" in row for row in rows)


def test_empty_exports_are_valid_files(tmp_path: Path) -> None:
    assert export_training([], tmp_path) == {"sft": 0, "dpo": 0, "grpo": 0}
    assert all((tmp_path / f"{name}.jsonl").read_text() == "" for name in ["sft", "dpo", "grpo"])
