"""Independent reward arithmetic, failure classification and group statistics."""

import asyncio

import pytest

from agentic_rl_sandbox.policies import HeuristicPolicy, PolicyConfig
from agentic_rl_sandbox.rollout import AsyncRolloutEngine
from agentic_rl_sandbox.schemas import EnvironmentConfig
from agentic_rl_sandbox.verifier import CompositeVerifier, normalize_advantages


async def successful_trajectory():
    engine = AsyncRolloutEngine(
        lambda seed: HeuristicPolicy(PolicyConfig(), seed),
        EnvironmentConfig(timeout_probability=0, obstacle_probability=0),
    )
    return (await engine.run([10]))[0]


async def test_exact_reward_and_independent_outcome_check() -> None:
    trajectory = await successful_trajectory()
    score = await CompositeVerifier().evaluate(trajectory)
    assert len(trajectory.steps) == 6
    assert score.reward == pytest.approx(0.88)
    assert score.outcome_reward == 1
    assert score.step_cost == pytest.approx(0.12)
    forged = trajectory.model_copy(deep=True)
    forged.steps[-1].action["answer"] = -99
    assert not (await CompositeVerifier().evaluate(forged)).success


@pytest.mark.parametrize(
    "rewards,expected",
    [
        ([1.0, 1.0], [0.0, 0.0]),
        ([2.0], [0.0]),
        ([0.0, 2.0], [-1.0, 1.0]),
        ([], []),
    ],
)
def test_group_population_normalization(rewards, expected) -> None:
    assert normalize_advantages(rewards) == pytest.approx(expected)


@pytest.mark.parametrize(
    "termination,cause",
    [
        ("schema_violation", "Schema Violation"),
        ("policy_timeout", "Tool Timeout"),
        ("max_steps", "Loop Exceeded"),
        ("incorrect_submission", "Suboptimal Plan"),
    ],
)
async def test_failure_attribution(termination, cause) -> None:
    trajectory = await successful_trajectory()
    trajectory.steps = trajectory.steps[:1]
    trajectory.termination = termination
    assert (await CompositeVerifier().evaluate(trajectory)).failure_cause == cause


async def test_recovered_timeout_is_not_primary_failure() -> None:
    from agentic_rl_sandbox.env import TaskEnvironment
    from agentic_rl_sandbox.schemas import Trajectory

    env = TaskEnvironment(EnvironmentConfig(timeout_probability=1, obstacle_probability=0), 8)
    records = [
        env.step({"kind": "inspect"}),
        env.step({"kind": "plan", "order": env.order}),
        env.step({"kind": "tool", "tool": env.order[0]}),
    ]
    env.config = EnvironmentConfig(timeout_probability=0, obstacle_probability=0)
    records.append(env.step({"kind": "tool", "tool": env.order[0]}))
    records.append(env.step({"kind": "submit", "answer": 0}))
    trajectory = Trajectory(
        task_id="task-8",
        group_id="group-8",
        sample_id=0,
        task_seed=8,
        policy_seed=8,
        steps=records,
        expected_answer=env.expected_answer,
        required_order=env.order,
        max_steps=18,
        termination="incorrect_submission",
        policy_name="fixture",
    )
    assert (await CompositeVerifier().evaluate(trajectory)).failure_cause == "Suboptimal Plan"


async def test_actual_step_budget_is_attributed() -> None:
    engine = AsyncRolloutEngine(
        lambda seed: HeuristicPolicy(PolicyConfig(memory_window=0), seed),
        EnvironmentConfig(max_steps=3, timeout_probability=0, obstacle_probability=0),
    )
    trajectory = (await engine.run([1]))[0]
    assert len(trajectory.steps) == 3
    assert (await CompositeVerifier().evaluate(trajectory)).failure_cause == "Loop Exceeded"


async def test_judge_timeout_falls_back_to_rules() -> None:
    class SlowJudge:
        async def score(self, trajectory):
            await asyncio.sleep(0.1)
            return 1.0

    result = await CompositeVerifier(
        judge=SlowJudge(), judge_weight=0.2, judge_timeout=0.001
    ).evaluate(await successful_trajectory())
    assert result.reward == pytest.approx(0.88)
    assert result.judge_error == "TimeoutError"
