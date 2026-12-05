"""Policy state and HTTP boundary behavior."""

import json

import httpx
import pytest
from pydantic import ValidationError

from agentic_rl_sandbox.policies import (
    HeuristicPolicy,
    Memory,
    OpenAICompatiblePolicy,
    Persona,
    PolicyConfig,
)
from agentic_rl_sandbox.schemas import Observation


def test_memory_is_bounded_and_per_instance() -> None:
    a, b = Memory(2), Memory(2)
    for text in ["first", "second", "third"]:
        a.add({"text": text})
    assert a.entries == [{"text": "second"}, {"text": "third"}]
    assert b.entries == []
    empty = Memory(0)
    empty.add({"text": "discard"})
    assert empty.entries == []


def test_memory_does_not_share_nested_messages() -> None:
    a, b = Memory(2), Memory(2)
    entry = {"observation": {"order": ["fetch"]}}
    a.add(entry)
    b.add(entry)
    a.entries[0]["observation"]["order"].append("parse")
    assert b.entries[0]["observation"]["order"] == ["fetch"]
    assert entry["observation"]["order"] == ["fetch"]


async def test_heuristic_requires_observed_information() -> None:
    obs = Observation(task_id="t", step=0, message="start")
    action = await HeuristicPolicy(PolicyConfig(), 1).act(obs, Memory(8), Persona())
    assert action == {"kind": "inspect"}


async def test_openai_adapter_validates_structured_action() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["model"] == "local-model"
        assert "JSON" in body["messages"][0]["content"]
        return httpx.Response(
            200, json={"choices": [{"message": {"content": '{"kind":"submit","answer":17}'}}]}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        policy = OpenAICompatiblePolicy(
            endpoint="http://localhost:8000/v1", model="local-model", client=client
        )
        action = await policy.act(
            Observation(task_id="t", step=0, message=""), Memory(2), Persona()
        )
        assert action == {"kind": "submit", "answer": 17}


async def test_openai_adapter_rejects_invalid_response() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, json={"choices": [{"message": {"content": '{"kind":"tool","tool":"shell"}'}}]}
        )
    )
    async with httpx.AsyncClient(transport=transport) as client:
        policy = OpenAICompatiblePolicy(endpoint="http://local/v1", model="m", client=client)
        with pytest.raises(ValidationError):
            await policy.act(Observation(task_id="t", step=0, message=""), Memory(2), Persona())
