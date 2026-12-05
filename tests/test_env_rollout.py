"""State-machine tests use actual tool calls rather than generated rewards."""

import pytest

from agentic_rl_sandbox.env import TaskEnvironment
from agentic_rl_sandbox.schemas import EnvironmentConfig


def test_dependencies_answer_and_reproducibility() -> None:
    env = TaskEnvironment(EnvironmentConfig(timeout_probability=0, obstacle_probability=0), 7)
    other = TaskEnvironment(env.config, 7)
    assert env.reset() == other.reset()
    premature = env.step({"kind": "submit", "answer": env.expected_answer})
    assert premature.observation.success is False
    env.reset()
    env.step({"kind": "inspect"})
    env.step({"kind": "plan", "order": env.order})
    for tool in env.order:
        record = env.step({"kind": "tool", "tool": tool})
        assert record.error is None
    record = env.step({"kind": "submit", "answer": env.expected_answer})
    assert record.observation.success
    assert record.observation.done
    with pytest.raises(RuntimeError):
        env.step({"kind": "inspect"})


def test_timeout_and_schema_failures_are_recorded() -> None:
    env = TaskEnvironment(EnvironmentConfig(timeout_probability=1, obstacle_probability=0), 2)
    env.step({"kind": "inspect"})
    env.step({"kind": "plan", "order": env.order})
    timed = env.step({"kind": "tool", "tool": env.order[0]})
    assert timed.error == "tool_timeout"
    bad = env.step({"kind": "tool", "tool": "invalid"})
    assert bad.error == "schema_violation"
    assert bad.observation.done


def test_obstacle_requires_recovery() -> None:
    env = TaskEnvironment(EnvironmentConfig(timeout_probability=0, obstacle_probability=1), 3)
    env.step({"kind": "inspect"})
    env.step({"kind": "plan", "order": env.order})
    assert env.step({"kind": "tool", "tool": env.order[0]}).error == "obstacle"
    env.step({"kind": "recover"})
    assert env.step({"kind": "tool", "tool": env.order[0]}).error is None


async def test_rollout_groups_reproduce_across_concurrency() -> None:
    from agentic_rl_sandbox.policies import HeuristicPolicy, PolicyConfig
    from agentic_rl_sandbox.rollout import AsyncRolloutEngine

    def factory(seed: int) -> HeuristicPolicy:
        return HeuristicPolicy(PolicyConfig(), seed)

    config = EnvironmentConfig(timeout_probability=0, obstacle_probability=0)
    first = await AsyncRolloutEngine(factory, config, concurrency=1).run([4, 5], group_size=3)
    second = await AsyncRolloutEngine(factory, config, concurrency=4).run([4, 5], group_size=3)
    assert first == second
    assert len(first) == 6
    assert all(t.success for t in first)
    assert {s.actor for s in first[0].steps} == {"planner", "executor"}
    assert len({t.policy_seed for t in first}) == 6


async def test_policy_error_isolated_and_cancellation_propagates() -> None:
    import asyncio

    from agentic_rl_sandbox.policies import HeuristicPolicy, PolicyConfig
    from agentic_rl_sandbox.rollout import AsyncRolloutEngine

    class BrokenPolicy(HeuristicPolicy):
        async def act(self, observation, memory, persona):
            raise ValueError("bad policy")

    result = await AsyncRolloutEngine(lambda seed: BrokenPolicy(PolicyConfig(), seed)).run([1, 2])
    assert all(t.termination == "policy_error" for t in result)

    class CancelledPolicy(HeuristicPolicy):
        async def act(self, observation, memory, persona):
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await AsyncRolloutEngine(lambda seed: CancelledPolicy(PolicyConfig(), seed)).run([1])


async def test_policy_factory_error_is_isolated() -> None:
    from agentic_rl_sandbox.policies import HeuristicPolicy, PolicyConfig
    from agentic_rl_sandbox.rollout import AsyncRolloutEngine

    def factory(seed: int) -> HeuristicPolicy:
        if seed == 2_000_006:
            raise ValueError("factory unavailable for one sample")
        return HeuristicPolicy(PolicyConfig(), seed)

    result = await AsyncRolloutEngine(factory).run([1, 2])
    assert len(result) == 2
    assert result[0].termination == "policy_error"
    assert result[1].success


async def test_concurrency_and_decision_timeout() -> None:
    import asyncio

    from agentic_rl_sandbox.policies import HeuristicPolicy, PolicyConfig
    from agentic_rl_sandbox.rollout import AsyncRolloutEngine

    active = peak = 0

    class SlowPolicy(HeuristicPolicy):
        async def act(self, observation, memory, persona):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(0.01)
                return await super().act(observation, memory, persona)
            finally:
                active -= 1

    engine = AsyncRolloutEngine(lambda seed: SlowPolicy(PolicyConfig(), seed), concurrency=2)
    await engine.run([1, 2, 3, 4])
    assert peak == 2
    engine = AsyncRolloutEngine(
        lambda seed: SlowPolicy(PolicyConfig(), seed), decision_timeout=0.001
    )
    result = await engine.run([1])
    assert result[0].termination == "policy_timeout"
