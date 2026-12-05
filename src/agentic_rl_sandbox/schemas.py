"""Validated data contracts shared by environments, samplers and trainers."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

ToolName = Literal["fetch", "parse", "calculate"]
FailureCause = Literal["Schema Violation", "Tool Timeout", "Loop Exceeded", "Suboptimal Plan"]


class Contract(BaseModel):
    """Reject undeclared fields and implicit scalar conversions at API boundaries."""

    model_config = ConfigDict(extra="forbid", strict=True)


class InspectAction(Contract):
    """Reveal the task's dependency order and input values."""

    kind: Literal["inspect"]


class PlanAction(Contract):
    """Declare a nonempty, duplicate-free tool execution plan."""

    kind: Literal["plan"]
    order: list[ToolName] = Field(min_length=1, max_length=3)

    @model_validator(mode="after")
    def unique_tools(self) -> Self:
        """Repeated tools are not a valid dependency plan."""
        if len(set(self.order)) != len(self.order):
            raise ValueError("plan must not repeat tools")
        return self


class ToolAction(Contract):
    """Execute one registered tool."""

    kind: Literal["tool"]
    tool: ToolName


class RecoverAction(Contract):
    """Clear a recoverable tool obstruction."""

    kind: Literal["recover"]


class SubmitAction(Contract):
    """Submit a bounded integer answer for deterministic validation."""

    kind: Literal["submit"]
    answer: int = Field(ge=-1_000_000, le=1_000_000)


Action = Annotated[
    InspectAction | PlanAction | ToolAction | RecoverAction | SubmitAction,
    Field(discriminator="kind"),
]
_ACTION_ADAPTER: TypeAdapter[Action] = TypeAdapter(Action)


class ActionSpace:
    """Single source of truth for local validation and model-facing JSON Schema."""

    @staticmethod
    def validate(value: Any) -> Action:
        """Parse an untrusted policy response into a strict action."""
        return _ACTION_ADAPTER.validate_python(value)

    @staticmethod
    def json_schema() -> dict[str, Any]:
        """Return the discriminated action schema."""
        return _ACTION_ADAPTER.json_schema()


class EnvironmentConfig(Contract):
    """Fault injection settings; each environment owns its random stream."""

    max_steps: int = Field(default=18, ge=1, le=1000)
    timeout_probability: float = Field(default=0.12, ge=0, le=1)
    obstacle_probability: float = Field(default=0.2, ge=0, le=1)


class Observation(Contract):
    """Partial observation: task details are revealed by inspect, history by memory."""

    task_id: str
    step: int = Field(ge=0)
    message: str
    order: list[ToolName] = Field(default_factory=list)
    values: list[int] = Field(default_factory=list)
    completed: list[ToolName] = Field(default_factory=list)
    planned: bool = False
    blocked: bool = False
    result: int | None = None
    done: bool = False
    success: bool = False


class StepRecord(Contract):
    """One attempted action and its actual environment outcome."""

    index: int = Field(ge=1)
    actor: str = "executor"
    action: Any
    observation: Observation
    error: str | None = None


class Trajectory(Contract):
    """Complete reproducible sample, including enough state for outcome verification."""

    task_id: str
    group_id: str
    sample_id: int = Field(ge=0)
    task_seed: int
    policy_seed: int
    steps: list[StepRecord] = Field(default_factory=list)
    expected_answer: int
    required_order: list[ToolName]
    max_steps: int
    termination: str
    policy_name: str

    @property
    def success(self) -> bool:
        """Expose the reported terminal state; verifier independently checks evidence."""
        return bool(self.steps and self.steps[-1].observation.success)


class Evaluation(Contract):
    """Reward decomposition and primary failure attribution."""

    success: bool
    reward: float
    outcome_reward: float
    step_cost: float
    judge_reward: float = 0.0
    judge_error: str | None = None
    failure_cause: FailureCause | None = None


class ScoredTrajectory(Contract):
    """Training-ready sample with group-relative advantage."""

    trajectory: Trajectory
    evaluation: Evaluation
    advantage: float = 0.0
