"""Bounded asynchronous multi-agent trajectories and matched-task group sampling."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence

from agentic_rl_sandbox.env import TaskEnvironment
from agentic_rl_sandbox.policies import BasePolicy, Memory, Persona
from agentic_rl_sandbox.schemas import EnvironmentConfig, Trajectory


class AsyncRolloutEngine:
    """Limit active episodes while preserving input order and random-stream isolation."""

    def __init__(
        self,
        policy_factory: Callable[[int], BasePolicy],
        env_config: EnvironmentConfig | None = None,
        concurrency: int = 16,
        decision_timeout: float = 5.0,
        multi_agent: bool = True,
    ) -> None:
        if concurrency < 1 or decision_timeout <= 0:
            raise ValueError("concurrency and decision_timeout must be positive")
        self.policy_factory = policy_factory
        self.env_config = env_config or EnvironmentConfig()
        self.concurrency = concurrency
        self.decision_timeout = decision_timeout
        self.multi_agent = multi_agent

    async def run(self, task_seeds: Sequence[int], group_size: int = 1) -> list[Trajectory]:
        """Sample independent policies on each identical task in a group.

        Cancellation is propagated to all children. Policy failures are recorded as
        per-episode terminations; exceptions never masquerade as successful samples.
        """
        if group_size < 1:
            raise ValueError("group_size must be positive")
        if len(set(task_seeds)) != len(task_seeds):
            raise ValueError("task seeds must be unique within a batch")
        semaphore = asyncio.Semaphore(self.concurrency)
        results: list[Trajectory | None] = [None] * (len(task_seeds) * group_size)

        async def sample(index: int, seed: int, sample_id: int) -> None:
            async with semaphore:
                results[index] = await self._episode(seed, sample_id)

        async with asyncio.TaskGroup() as tasks:
            for i, seed in enumerate(task_seeds):
                for sample_id in range(group_size):
                    tasks.create_task(sample(i * group_size + sample_id, seed, sample_id))
        if any(result is None for result in results):
            raise asyncio.CancelledError("a rollout child was cancelled")
        return [result for result in results if result is not None]

    async def _episode(self, task_seed: int, sample_id: int) -> Trajectory:
        policy_seed = task_seed * 1_000_003 + sample_id
        env = TaskEnvironment(self.env_config, task_seed)
        observation = env.reset()
        roles = [Persona("planner"), Persona("executor")] if self.multi_agent else [Persona()]
        # Each agent owns both a policy instance and a memory, while observing team messages.
        try:
            policies = [self.policy_factory(policy_seed * 2 + i) for i in range(len(roles))]
            memories = [Memory(policy.config.memory_window) for policy in policies]
        except Exception:
            return Trajectory(
                task_id=f"task-{task_seed}",
                group_id=f"group-{task_seed}",
                sample_id=sample_id,
                task_seed=task_seed,
                policy_seed=policy_seed,
                expected_answer=env.expected_answer,
                required_order=env.order,
                max_steps=self.env_config.max_steps,
                termination="policy_error",
                policy_name="unavailable",
            )
        records = []
        termination = "max_steps"
        while not observation.done:
            actor_index = len(records) % len(roles)
            try:
                async with asyncio.timeout(self.decision_timeout):
                    action = await policies[actor_index].act(
                        observation, memories[actor_index], roles[actor_index]
                    )
            except TimeoutError:
                termination = "policy_timeout"
                break
            except Exception:
                termination = "policy_error"
                break
            record = env.step(action, roles[actor_index].role)
            records.append(record)
            observation = record.observation
            # Team observations are broadcast; memory containers and policies stay independent.
            for memory in memories:
                memory.add(
                    {
                        "actor": record.actor,
                        "observation": observation.model_dump(),
                        "action": record.action,
                        "error": record.error,
                    }
                )
            if observation.done:
                termination = "success" if observation.success else (record.error or "max_steps")
        return Trajectory(
            task_id=f"task-{task_seed}",
            group_id=f"group-{task_seed}",
            sample_id=sample_id,
            task_seed=task_seed,
            policy_seed=policy_seed,
            steps=records,
            expected_answer=env.expected_answer,
            required_order=env.order,
            max_steps=self.env_config.max_steps,
            termination=termination,
            policy_name=type(policies[0]).__name__,
        )
