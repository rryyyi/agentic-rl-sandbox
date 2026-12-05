"""Action boundary tests catch coercion, extra arguments and invalid plans."""

import pytest
from pydantic import ValidationError

from agentic_rl_sandbox.schemas import ActionSpace, EnvironmentConfig


@pytest.mark.parametrize(
    "value",
    [
        {"kind": "tool", "tool": "shell"},
        {"kind": "tool", "tool": "fetch", "extra": True},
        {"kind": "submit", "answer": "12"},
        {"kind": "submit", "answer": True},
        {"kind": "submit", "answer": 1000001},
        {"kind": "plan", "order": []},
        {"kind": "plan", "order": ["fetch", "fetch"]},
    ],
)
def test_action_boundary_rejects_invalid_input(value: dict) -> None:
    with pytest.raises(ValidationError):
        ActionSpace.validate(value)


def test_action_schema_exposes_discriminator() -> None:
    assert ActionSpace.json_schema()["discriminator"]["propertyName"] == "kind"
    assert ActionSpace.validate({"kind": "submit", "answer": 12}).answer == 12


@pytest.mark.parametrize("kwargs", [{"max_steps": 0}, {"timeout_probability": 1.1}])
def test_environment_rejects_invalid_limits(kwargs: dict) -> None:
    with pytest.raises(ValidationError):
        EnvironmentConfig(**kwargs)
