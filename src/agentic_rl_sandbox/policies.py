"""Structured personas, bounded memory, local policies and an HTTP LLM adapter."""

from __future__ import annotations

import json
import random
from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx
from pydantic import Field

from agentic_rl_sandbox.schemas import ActionSpace, Contract, Observation


class PolicyConfig(Contract):
    """Behavioral knobs; mock temperature scales exploration rather than model logits."""

    temperature: float = Field(default=0.7, ge=0, le=2)
    noise: float = Field(default=0.12, ge=0, le=1)
    memory_window: int = Field(default=12, ge=0, le=1000)


@dataclass(frozen=True)
class Persona:
    """Role-specific instructions supplied independently of observations."""

    role: Literal["planner", "executor"] = "executor"
    instruction: str = "Follow dependencies, recover obstacles, verify before submission."


@dataclass
class Memory:
    """Private rolling context for one agent; no mutable state crosses trajectories."""

    window: int
    entries: list[dict[str, Any]] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        if self.window < 0:
            raise ValueError("memory window must be nonnegative")

    def add(self, entry: dict[str, Any]) -> None:
        """Append a message and evict entries outside the configured window."""
        if self.window:
            self.entries.append(deepcopy(entry))
            self.entries = self.entries[-self.window :]


class BasePolicy(ABC):
    """Async policy contract; factories must return a fresh instance for each sample."""

    def __init__(self, config: PolicyConfig, seed: int) -> None:
        self.config = config
        self.rng = random.Random(seed)

    @abstractmethod
    async def act(
        self,
        observation: Observation,
        memory: Memory,
        persona: Persona,
    ) -> dict[str, Any]:
        """Return a proposed JSON action; the environment enforces its schema."""
        raise NotImplementedError("concrete policy must implement act")


class HeuristicPolicy(BasePolicy):
    """Dependency-aware policy that uses only visible observations and agent memory."""

    async def act(
        self,
        observation: Observation,
        memory: Memory,
        persona: Persona,
    ) -> dict[str, Any]:
        if observation.blocked:
            return {"kind": "recover"}
        if observation.result is not None:
            return {"kind": "submit", "answer": observation.result}
        order = observation.order
        if not order:
            for entry in reversed(memory.entries):
                previous = entry.get("observation", {})
                if previous.get("order"):
                    order = previous["order"]
                    break
        if not order:
            return {"kind": "inspect"}
        if not observation.planned:
            return {"kind": "plan", "order": order}
        return {"kind": "tool", "tool": order[len(observation.completed)]}


class NoisyPolicy(HeuristicPolicy):
    """Interleave valid heuristic actions with reproducible mistakes and exploration."""

    async def act(
        self,
        observation: Observation,
        memory: Memory,
        persona: Persona,
    ) -> dict[str, Any]:
        if self.rng.random() < self.config.noise * self.config.temperature:
            draw = self.rng.random()
            if draw < 0.12:
                return {"kind": "tool", "tool": "unregistered"}
            if draw < 0.35:
                return {"kind": "submit", "answer": 0}
            if draw < 0.65:
                return {"kind": "inspect"}
            return {"kind": "tool", "tool": self.rng.choice(["fetch", "parse", "calculate"])}
        return await super().act(observation, memory, persona)


class MockLLMPolicy(NoisyPolicy):
    """Offline behavioral surrogate, not a language model or learned policy.

    Temperature, noise and context eviction produce variable plans. The same
    implementation is used in all benchmark arms so memory is an explicit ablation.
    """

    async def act(
        self,
        observation: Observation,
        memory: Memory,
        persona: Persona,
    ) -> dict[str, Any]:
        # Persona is available to all adapters; planner preferentially repairs a missing plan.
        if persona.role == "planner" and not observation.planned and observation.order:
            if self.rng.random() >= self.config.noise * self.config.temperature:
                return {"kind": "plan", "order": observation.order}
        return await super().act(observation, memory, persona)


class OpenAICompatiblePolicy(BasePolicy):
    """Validated JSON-action adapter for local or hosted chat-completions servers.

    An injected AsyncClient remains caller-owned. Otherwise each decision manages
    its own client, avoiding leaked connections when an episode is cancelled.
    """

    def __init__(
        self,
        endpoint: str,
        model: str,
        api_key: str | None = None,
        config: PolicyConfig | None = None,
        seed: int = 0,
        timeout: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(config or PolicyConfig(), seed)
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.client = client

    async def act(
        self,
        observation: Observation,
        memory: Memory,
        persona: Persona,
    ) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        payload = {
            "model": self.model,
            "temperature": self.config.temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        f"You are the {persona.role}. {persona.instruction} "
                        "Return one JSON action matching this schema: "
                        + json.dumps(ActionSpace.json_schema())
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "observation": observation.model_dump(),
                            "memory": memory.entries,
                        }
                    ),
                },
            ],
        }
        if self.client is not None:
            response = await self.client.post(
                f"{self.endpoint}/chat/completions",
                json=payload,
                headers=headers,
                timeout=self.timeout,
            )
        else:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"{self.endpoint}/chat/completions",
                    json=payload,
                    headers=headers,
                    timeout=self.timeout,
                )
        response.raise_for_status()
        raw = json.loads(response.json()["choices"][0]["message"]["content"])
        return ActionSpace.validate(raw).model_dump()
