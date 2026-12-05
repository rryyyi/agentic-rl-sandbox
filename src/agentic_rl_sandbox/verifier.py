"""Deterministic outcome checks, optional judge scoring and GRPO group statistics."""

from __future__ import annotations

import asyncio
import math
from collections import defaultdict
from collections.abc import Sequence
from statistics import fmean, pstdev
from typing import Protocol

from agentic_rl_sandbox.schemas import Evaluation, FailureCause, ScoredTrajectory, Trajectory


class Judge(Protocol):
    """Implement with a local/hosted model; return a finite score in [0, 1]."""

    async def score(self, trajectory: Trajectory) -> float:
        """Assess process quality independently of the deterministic outcome check."""
        ...


class CompositeVerifier:
    """Compute outcome - action cost + optional judge contribution.

    Scores are diagnostic, not a security boundary for arbitrary untrusted logs.
    The default verifier checks terminal submission, exact plan and tool evidence
    rather than trusting the trajectory's reported success flag.
    """

    def __init__(
        self,
        step_penalty: float = 0.02,
        judge: Judge | None = None,
        judge_weight: float = 0.0,
        judge_timeout: float = 10.0,
    ) -> None:
        if not all(math.isfinite(x) for x in (step_penalty, judge_weight, judge_timeout)):
            raise ValueError("reward settings must be finite")
        if step_penalty < 0 or not 0 <= judge_weight <= 1 or judge_timeout <= 0:
            raise ValueError("invalid reward settings")
        self.step_penalty = step_penalty
        self.judge = judge
        self.judge_weight = judge_weight
        self.judge_timeout = judge_timeout

    @staticmethod
    def _success(trajectory: Trajectory) -> bool:
        if not trajectory.steps or trajectory.termination != "success":
            return False
        last = trajectory.steps[-1]
        tools = [
            s.action.get("tool")
            for s in trajectory.steps
            if isinstance(s.action, dict) and s.action.get("kind") == "tool" and s.error is None
        ]
        planned = any(
            isinstance(s.action, dict)
            and s.action.get("kind") == "plan"
            and s.action.get("order") == trajectory.required_order
            and s.error is None
            for s in trajectory.steps
        )
        return bool(
            planned
            and tools == trajectory.required_order
            and isinstance(last.action, dict)
            and last.action.get("kind") == "submit"
            and last.action.get("answer") == trajectory.expected_answer
            and last.error is None
            and last.observation.done
        )

    @staticmethod
    def _failure(trajectory: Trajectory) -> FailureCause:
        if trajectory.termination == "schema_violation" or any(
            s.error == "schema_violation" for s in trajectory.steps
        ):
            return "Schema Violation"
        # A timeout only dominates if that tool was never completed later.
        completed = {
            s.action.get("tool")
            for s in trajectory.steps
            if isinstance(s.action, dict) and s.action.get("kind") == "tool" and s.error is None
        }
        unresolved_timeout = any(
            s.error == "tool_timeout"
            and isinstance(s.action, dict)
            and s.action.get("tool") not in completed
            for s in trajectory.steps
        )
        if unresolved_timeout or trajectory.termination == "policy_timeout":
            return "Tool Timeout"
        if len(trajectory.steps) >= trajectory.max_steps or trajectory.termination == "max_steps":
            return "Loop Exceeded"
        return "Suboptimal Plan"

    async def evaluate(self, trajectory: Trajectory) -> Evaluation:
        """Score one sample; judge failures fall back to deterministic components."""
        success = self._success(trajectory)
        outcome = 1.0 if success else 0.0
        cost = self.step_penalty * len(trajectory.steps)
        judge_reward = 0.0
        judge_error = None
        if self.judge is not None and self.judge_weight:
            try:
                async with asyncio.timeout(self.judge_timeout):
                    value = await self.judge.score(trajectory)
                if not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError("judge score must be finite and in [0, 1]")
                judge_reward = self.judge_weight * value
            except Exception as exc:
                judge_error = type(exc).__name__
        return Evaluation(
            success=success,
            reward=outcome - cost + judge_reward,
            outcome_reward=outcome,
            step_cost=cost,
            judge_reward=judge_reward,
            judge_error=judge_error,
            failure_cause=None if success else self._failure(trajectory),
        )


def normalize_advantages(rewards: Sequence[float], epsilon: float = 1e-8) -> list[float]:
    """Use population standard deviation; constant and singleton groups map to zero."""
    if epsilon <= 0 or not math.isfinite(epsilon):
        raise ValueError("epsilon must be positive and finite")
    if not rewards:
        return []
    if not all(math.isfinite(value) for value in rewards):
        raise ValueError("rewards must be finite")
    mean, deviation = fmean(rewards), pstdev(rewards)
    return [(value - mean) / max(deviation, epsilon) for value in rewards]


async def score_groups(
    trajectories: Sequence[Trajectory],
    verifier: CompositeVerifier | None = None,
) -> list[ScoredTrajectory]:
    """Score and normalize independently per task; return the original sample order."""
    evaluator = verifier or CompositeVerifier()
    scores = [
        ScoredTrajectory(trajectory=t, evaluation=await evaluator.evaluate(t)) for t in trajectories
    ]
    groups: dict[tuple[str, str], list[ScoredTrajectory]] = defaultdict(list)
    for score in scores:
        groups[(score.trajectory.task_id, score.trajectory.group_id)].append(score)
    for group in groups.values():
        advantages = normalize_advantages([sample.evaluation.reward for sample in group])
        for sample, advantage in zip(group, advantages, strict=True):
            sample.advantage = advantage
    return scores
