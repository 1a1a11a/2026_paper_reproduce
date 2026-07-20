"""Normalized, provider-agnostic conversation transcript.

The loop owns the conversation as a list of :class:`Turn` objects. Each backend
renders this list to its native request format and parses responses back into
:class:`LLMResponse`. Because the transcript is the single source of truth (not
provider-native message objects), history eviction and checkpoint/resume are
provider-agnostic list operations, and a run can even resume on a different
backend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["user", "assistant"]

# Normalized stop reasons. Providers use different vocabularies; the backends
# map onto these four so the loop never branches on provider-specific strings.
StopReason = Literal["complete", "tool_calls", "truncated", "other"]


@dataclass
class ToolCall:
    """A model request to invoke a tool."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    # Opaque, JSON-serializable provider round-trip data that must be echoed
    # back on the next request (e.g. Gemini per-part thought signatures).
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "arguments": self.arguments,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToolCall":
        return cls(
            id=str(data.get("id", "")),
            name=str(data.get("name", "")),
            arguments=dict(data.get("arguments") or {}),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class ToolResult:
    """The result of one tool invocation, keyed back to its ToolCall id."""

    call_id: str
    name: str
    content: str
    # True once the body has been replaced by an eviction stub to bound context.
    evicted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "name": self.name,
            "content": self.content,
            "evicted": self.evicted,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToolResult":
        return cls(
            call_id=str(data.get("call_id", "")),
            name=str(data.get("name", "")),
            content=str(data.get("content", "")),
            evicted=bool(data.get("evicted", False)),
        )


@dataclass
class Turn:
    """One conversation turn.

    Assistant turns carry ``text`` and/or ``tool_calls``; user turns carry
    ``text`` and/or ``tool_results``. Keeping both shapes in one dataclass lets
    the loop treat the transcript as a flat, serializable list.
    """

    role: Role
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "text": self.text,
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
            "tool_results": [tr.to_dict() for tr in self.tool_results],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Turn":
        return cls(
            role=data.get("role", "user"),
            text=str(data.get("text", "")),
            tool_calls=[ToolCall.from_dict(tc) for tc in data.get("tool_calls") or []],
            tool_results=[
                ToolResult.from_dict(tr) for tr in data.get("tool_results") or []
            ],
        )


@dataclass
class LLMResponse:
    """A parsed, provider-agnostic model response."""

    text: str
    tool_calls: list[ToolCall]
    stop_reason: StopReason


def transcript_to_dicts(transcript: list[Turn]) -> list[dict[str, Any]]:
    """Serialize a transcript to plain JSON-safe dicts (for checkpoints)."""
    return [turn.to_dict() for turn in transcript]


def transcript_from_dicts(data: list[dict[str, Any]]) -> list[Turn]:
    """Rebuild a transcript from serialized dicts."""
    return [Turn.from_dict(item) for item in data]
