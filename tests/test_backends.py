"""Provider adapter tests: transcript render/response parse for each backend."""

from __future__ import annotations

import base64
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import agent_core.llm.backends as backends
from agent_core.llm.backends import AnthropicBackend, GeminiBackend, OpenAIBackend, make_backend
from agent_core.llm.transcript import ToolCall, ToolResult, Turn

TOOLS = [{"name": "t", "description": "d", "input_schema": {"type": "object", "properties": {}}}]


class _FakeRateLimitError(Exception):
    def __init__(self, message):
        super().__init__(message)
        self.status_code = 429
        self.response = MagicMock()
        self.response.status_code = 429
        self.response.headers = {}


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------

def _anthropic_response(blocks, stop_reason):
    resp = MagicMock()
    resp.content = blocks
    resp.stop_reason = stop_reason
    return resp


def test_anthropic_parse_text_and_stop():
    block = SimpleNamespace(type="text", text="hello")
    client = MagicMock()
    client.messages.create.return_value = _anthropic_response([block], "end_turn")
    backend = AnthropicBackend(client, "claude-x")
    resp = backend.generate(system="s", transcript=[Turn(role="user", text="hi")], tools=TOOLS, max_tokens=100)
    assert resp.text == "hello"
    assert resp.stop_reason == "complete"


def test_anthropic_parse_tool_use_and_max_tokens_maps_to_truncated():
    tool_block = SimpleNamespace(type="tool_use", id="c1", name="t", input={"a": 1})
    client = MagicMock()
    client.messages.create.return_value = _anthropic_response([tool_block], "max_tokens")
    backend = AnthropicBackend(client, "claude-x")
    resp = backend.generate(system="s", transcript=[Turn(role="user", text="hi")], tools=TOOLS, max_tokens=100)
    # Tool calls always win over the truncated finish reason.
    assert resp.stop_reason == "tool_calls"
    assert resp.tool_calls[0].id == "c1"


def test_anthropic_renders_tool_results():
    client = MagicMock()
    client.messages.create.return_value = _anthropic_response(
        [SimpleNamespace(type="text", text="done")], "end_turn"
    )
    backend = AnthropicBackend(client, "claude-x")
    transcript = [
        Turn(role="user", text="hi"),
        Turn(role="assistant", tool_calls=[ToolCall(id="c1", name="t", arguments={})]),
        Turn(role="user", tool_results=[ToolResult(call_id="c1", name="t", content="result")]),
    ]
    backend.generate(system="s", transcript=transcript, tools=TOOLS, max_tokens=100)
    messages = client.messages.create.call_args.kwargs["messages"]
    tool_result_msg = messages[2]
    assert tool_result_msg["content"][0]["type"] == "tool_result"
    assert tool_result_msg["content"][0]["tool_use_id"] == "c1"


def test_anthropic_folds_trailing_text_into_tool_result_turn():
    """A user turn carrying tool_results + text renders as ONE message."""
    client = MagicMock()
    client.messages.create.return_value = _anthropic_response(
        [SimpleNamespace(type="text", text="ok")], "end_turn"
    )
    backend = AnthropicBackend(client, "claude-x")
    transcript = [
        Turn(role="user", text="hi"),
        Turn(role="assistant", tool_calls=[ToolCall(id="c1", name="t", arguments={})]),
        Turn(role="user", text="wrap up now",
             tool_results=[ToolResult(call_id="c1", name="t", content="r")]),
    ]
    backend.generate(system="s", transcript=transcript, tools=TOOLS, max_tokens=10)
    messages = client.messages.create.call_args.kwargs["messages"]
    # Exactly 3 messages (no separate 4th user turn), and the 3rd holds both.
    assert len(messages) == 3
    blocks = messages[2]["content"]
    assert blocks[0]["type"] == "tool_result"
    assert blocks[-1] == {"type": "text", "text": "wrap up now"}


def test_openai_folds_trailing_text_after_tool_messages():
    client = MagicMock()
    client.chat.completions.create.return_value = _openai_response("done", None, "stop")
    backend = OpenAIBackend(client, "gpt-x")
    transcript = [
        Turn(role="user", text="hi"),
        Turn(role="assistant", tool_calls=[ToolCall(id="c1", name="t", arguments={})]),
        Turn(role="user", text="wrap up now",
             tool_results=[ToolResult(call_id="c1", name="t", content="r")]),
    ]
    backend.generate(system="s", transcript=transcript, tools=TOOLS, max_tokens=10)
    messages = client.chat.completions.create.call_args.kwargs["messages"]
    assert messages[3] == {"role": "tool", "tool_call_id": "c1", "content": "r"}
    assert messages[4] == {"role": "user", "content": "wrap up now"}


def test_anthropic_retries_on_rate_limit(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_RATE_LIMIT_RETRIES", "2")
    monkeypatch.setenv("ANTHROPIC_RETRY_BASE_DELAY_SECONDS", "0.01")
    monkeypatch.setenv("ANTHROPIC_RETRY_MAX_DELAY_SECONDS", "0.01")
    sleeps: list[float] = []
    import agent_core.llm.retry as retry_mod
    monkeypatch.setattr(retry_mod.time, "sleep", lambda s: sleeps.append(s))

    client = MagicMock()
    client.messages.create.side_effect = [
        _FakeRateLimitError("Error code: 429"),
        _anthropic_response([SimpleNamespace(type="text", text="ok")], "end_turn"),
    ]
    backend = AnthropicBackend(client, "claude-x")
    resp = backend.generate(system="s", transcript=[Turn(role="user", text="hi")], tools=TOOLS, max_tokens=10)
    assert resp.text == "ok"
    assert client.messages.create.call_count == 2
    assert sleeps == [0.01]


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------

def _openai_response(content, tool_calls, finish_reason):
    msg = MagicMock()
    msg.content = content
    msg.tool_calls = tool_calls
    choice = MagicMock()
    choice.message = msg
    choice.finish_reason = finish_reason
    resp = MagicMock()
    resp.choices = [choice]
    return resp


def test_openai_parse_tool_calls_when_length_truncated():
    tc = MagicMock()
    tc.id = "c1"
    tc.function.name = "t"
    tc.function.arguments = json.dumps({"a": 1})
    client = MagicMock()
    client.chat.completions.create.return_value = _openai_response("", [tc], "length")
    backend = OpenAIBackend(client, "gpt-x")
    resp = backend.generate(system="s", transcript=[Turn(role="user", text="hi")], tools=TOOLS, max_tokens=10)
    # Even though finish_reason == length, the tool call must be surfaced.
    assert resp.stop_reason == "tool_calls"
    assert resp.tool_calls[0].arguments == {"a": 1}


def test_openai_renders_tool_result_messages():
    client = MagicMock()
    client.chat.completions.create.return_value = _openai_response("done", None, "stop")
    backend = OpenAIBackend(client, "gpt-x")
    transcript = [
        Turn(role="user", text="hi"),
        Turn(role="assistant", tool_calls=[ToolCall(id="c1", name="t", arguments={"a": 1})]),
        Turn(role="user", tool_results=[ToolResult(call_id="c1", name="t", content="r")]),
    ]
    backend.generate(system="s", transcript=transcript, tools=TOOLS, max_tokens=10)
    messages = client.chat.completions.create.call_args.kwargs["messages"]
    assert messages[0]["role"] == "system"
    assert messages[2]["role"] == "assistant"
    assert messages[2]["tool_calls"][0]["function"]["arguments"] == json.dumps({"a": 1})
    assert messages[3] == {"role": "tool", "tool_call_id": "c1", "content": "r"}


# ---------------------------------------------------------------------------
# Gemini (round-trips thought signatures)
# ---------------------------------------------------------------------------

def _gemini_available():
    return backends.gemini_types is not None


@pytest.mark.skipif(not _gemini_available(), reason="google-genai not installed")
def test_gemini_round_trips_thought_signature():
    gt = backends.gemini_types
    fc = gt.FunctionCall(id="call-123", name="fetch_github_repo", args={"repo_url": "x"})
    assistant_content = gt.Content(
        role="model",
        parts=[gt.Part(function_call=fc, thought_signature=b"sig-abc")],
    )
    tool_response = MagicMock()
    tool_response.candidates = [SimpleNamespace(content=assistant_content, finish_reason="STOP")]
    final = MagicMock()
    final_content = gt.Content(role="model", parts=[gt.Part(text="<review_result>{}</review_result>")])
    final.candidates = [SimpleNamespace(content=final_content, finish_reason="STOP")]

    client = MagicMock()
    client.models.generate_content.side_effect = [tool_response, final]
    backend = GeminiBackend(client, "gemini-x")

    # First call: parse the tool call + its thought signature. The signature is
    # base64-encoded (a JSON-safe str) so the transcript can be checkpointed.
    resp = backend.generate(system="s", transcript=[Turn(role="user", text="hi")], tools=TOOLS, max_tokens=10)
    assert resp.tool_calls[0].id == "call-123"
    assert resp.tool_calls[0].metadata["thought_signature"] == base64.b64encode(b"sig-abc").decode()

    # The transcript carrying the (encoded) signature must be JSON-serializable
    # — the checkpoint path does exactly this and used to crash on raw bytes.
    from agent_core.llm.transcript import transcript_to_dicts
    json.dumps(transcript_to_dicts([Turn(role="assistant", tool_calls=resp.tool_calls)]))

    # Re-render that tool call in a follow-up transcript and confirm the
    # reconstructed Content matches the original (signature decoded to bytes).
    transcript = [
        Turn(role="user", text="hi"),
        Turn(role="assistant", tool_calls=resp.tool_calls),
        Turn(role="user", tool_results=[ToolResult(call_id="call-123", name="fetch_github_repo", content='{"stars": 1}')]),
    ]
    backend.generate(system="s", transcript=transcript, tools=TOOLS, max_tokens=10)
    contents = client.models.generate_content.call_args.kwargs["contents"]
    assert assistant_content in contents


def test_make_backend_selects_adapter():
    assert make_backend("openai", MagicMock(), "m").name == "openai"
    assert make_backend("anything-else", MagicMock(), "m").name == "anthropic"
