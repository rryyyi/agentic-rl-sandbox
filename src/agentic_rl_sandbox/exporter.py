"""Portable offline SFT/preference/group records with provenance metadata."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agentic_rl_sandbox.schemas import ScoredTrajectory, Trajectory


def task_prompt(trajectory: Trajectory) -> list[dict[str, str]]:
    """Canonical task prompt shared by every candidate for the same task."""
    return [
        {
            "role": "user",
            "content": (
                f"Solve dependency task {trajectory.task_id}. Inspect the task, declare its plan, "
                "execute tools in order, recover obstructions and submit the verified checksum."
            ),
        }
    ]


def completion(trajectory: Trajectory) -> str:
    """Serialize agent actions with role labels; tool observations stay in provenance logs."""
    return json.dumps(
        [{"actor": step.actor, "action": step.action} for step in trajectory.steps],
        ensure_ascii=False,
    )


def export_training(
    scored: Sequence[ScoredTrajectory],
    output_dir: str | Path,
    sft_threshold: float = 0.7,
) -> dict[str, int]:
    """Write three independent UTF-8 JSONL files, including valid empty datasets.

    These are offline trace datasets. Online tool-using RL additionally requires an
    environment bridge; precomputed advantages are diagnostics, not trainer overrides.
    """
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    rows: dict[str, list[dict[str, Any]]] = {"sft": [], "dpo": [], "grpo": []}
    groups: dict[tuple[str, str], list[ScoredTrajectory]] = defaultdict(list)
    for sample in scored:
        trajectory = sample.trajectory
        metadata = {
            "task_id": trajectory.task_id,
            "task_seed": trajectory.task_seed,
            "sample_id": trajectory.sample_id,
            "policy_seed": trajectory.policy_seed,
            "termination": trajectory.termination,
        }
        base = {
            "prompt": task_prompt(trajectory),
            "response": completion(trajectory),
            "metadata": metadata,
        }
        rows["grpo"].append(
            {
                **base,
                "reward": sample.evaluation.reward,
                "advantage": sample.advantage,
                "group_id": trajectory.group_id,
            }
        )
        if sample.evaluation.success and sample.evaluation.reward >= sft_threshold:
            messages: list[dict[str, Any]] = list(task_prompt(trajectory))
            for step in trajectory.steps:
                call_id = f"call_{step.index}"
                messages.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": call_id,
                                "type": "function",
                                "function": {
                                    "name": "sandbox_action",
                                    "arguments": json.dumps(step.action),
                                },
                            }
                        ],
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": step.observation.model_dump_json(),
                    }
                )
            rows["sft"].append({**base, "messages": messages})
        groups[(trajectory.task_id, trajectory.group_id)].append(sample)
    for candidates in groups.values():
        chosen = max(candidates, key=lambda item: item.evaluation.reward)
        rejected = min(candidates, key=lambda item: item.evaluation.reward)
        if chosen.evaluation.reward > rejected.evaluation.reward:
            rows["dpo"].append(
                {
                    "prompt": task_prompt(chosen.trajectory),
                    "chosen": completion(chosen.trajectory),
                    "rejected": completion(rejected.trajectory),
                    "metadata": {
                        "task_id": chosen.trajectory.task_id,
                        "group_id": chosen.trajectory.group_id,
                        "chosen_reward": chosen.evaluation.reward,
                        "rejected_reward": rejected.evaluation.reward,
                    },
                }
            )
    for name, records in rows.items():
        with (destination / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    return {name: len(records) for name, records in rows.items()}
