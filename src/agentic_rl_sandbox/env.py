"""Seeded dependency-task simulation with explicit fault and recovery semantics."""

from __future__ import annotations

import random
from typing import Any

from pydantic import ValidationError

from agentic_rl_sandbox.schemas import (
    ActionSpace,
    EnvironmentConfig,
    InspectAction,
    Observation,
    PlanAction,
    RecoverAction,
    StepRecord,
    SubmitAction,
    ToolAction,
    ToolName,
)


class TaskEnvironment:
    """Execute a randomized three-tool pipeline and verify its integer checksum.

    Tool labels are abstract simulator tools, not actual filesystem or network access.
    Fault draws depend on task seed, tool and attempt, never async scheduling.
    """

    def __init__(self, config: EnvironmentConfig, seed: int) -> None:
        self.config = config
        self.seed = seed
        rng = random.Random(seed)
        tools: list[ToolName] = ["fetch", "parse", "calculate"]
        rng.shuffle(tools)
        self.order = tools
        self.values = [rng.randint(2, 30) for _ in range(3)]
        self.expected_answer = self.values[0] * self.values[1] + self.values[2]
        self.reset()

    def reset(self) -> Observation:
        """Restore initial state, including deterministic tool fault counters."""
        self.completed: list[ToolName] = []
        self.planned = False
        self.blocked = False
        self.recovered = False
        self.done = False
        self.success = False
        self.index = 0
        self.attempts: dict[str, int] = {}
        return self._observation(
            "Inspect the task, plan dependencies, execute tools, submit checksum."
        )

    def _observation(self, message: str, reveal: bool = False) -> Observation:
        return Observation(
            task_id=f"task-{self.seed}",
            step=self.index,
            message=message,
            order=self.order.copy() if reveal else [],
            values=self.values.copy() if reveal else [],
            completed=self.completed.copy(),
            planned=self.planned,
            blocked=self.blocked,
            result=self.expected_answer if self.completed == self.order else None,
            done=self.done,
            success=self.success,
        )

    def step(self, raw_action: Any, actor: str = "executor") -> StepRecord:
        """Apply one action; malformed actions terminate with a schema failure."""
        if self.done:
            raise RuntimeError("episode already terminated")
        self.index += 1
        error: str | None = None
        message = ""
        reveal = False
        try:
            action = ActionSpace.validate(raw_action)
        except ValidationError:
            self.done = True
            error, message = "schema_violation", "Action rejected by the JSON Schema."
        else:
            if isinstance(action, InspectAction):
                reveal, message = True, "Dependency order revealed."
            elif isinstance(action, PlanAction):
                self.planned = action.order == self.order
                if not self.planned:
                    error = "invalid_plan"
                message = "Plan accepted." if self.planned else "Plan violates task dependencies."
            elif isinstance(action, RecoverAction):
                self.blocked, self.recovered = False, True
                message = "Tool obstruction cleared."
            elif isinstance(action, ToolAction):
                error, message = self._execute_tool(action.tool)
            elif isinstance(action, SubmitAction):
                self.success = (
                    self.planned
                    and self.completed == self.order
                    and action.answer == self.expected_answer
                )
                self.done = True
                message = (
                    "Verified solution." if self.success else "Submission failed verification."
                )
                if not self.success:
                    error = "incorrect_submission"
        if self.index >= self.config.max_steps:
            self.done = True
        return StepRecord(
            index=self.index,
            actor=actor,
            action=raw_action,
            error=error,
            observation=self._observation(message, reveal),
        )

    def _execute_tool(self, tool: ToolName) -> tuple[str | None, str]:
        if not self.planned or self.completed == self.order:
            return "invalid_plan", "Declare a valid plan before executing remaining tools."
        if tool != self.order[len(self.completed)]:
            return "dependency_violation", "Tool prerequisites are not satisfied."
        attempt = self.attempts.get(tool, 0)
        self.attempts[tool] = attempt + 1
        rng = random.Random(f"{self.seed}:{tool}:{attempt}")
        if self.blocked or (not self.recovered and rng.random() < self.config.obstacle_probability):
            self.blocked = True
            return "obstacle", "Tool obstructed; recover before retrying."
        if rng.random() < self.config.timeout_probability:
            return "tool_timeout", "Tool timed out; a retry is permitted."
        self.completed.append(tool)
        return None, f"{tool} completed."
