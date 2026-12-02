"""Provider-neutral message types shared by the agent and its clients."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    # Optional public justification of the call ("which question does this
    # check answer?").  Shown in the trace; never hidden reasoning.
    rationale: str = ""


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: dict[str, Any] | None = None
