"""Regression tests for LLM-call resilience.

Before these fixes only HTTP 429s were retried: a single Anthropic 529
"overloaded", an OpenAI 502, or a dropped connection ended a multi-hour run (the
OpenAI client is built with ``max_retries=0``, so nothing else retried it).
OpenAI-compatible servers (vLLM, Ollama, ...) that omit tool-call ids, or return
an empty ``choices`` list, also crashed the loop.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import agent_core.llm.retry as retry_module
from agent_core.llm.backends import OpenAIBackend
from agent_core.llm.retry import RateLimitPolicy, is_rate_limit_error, is_transient_error
from agent_core.llm.transcript import Turn


class _StatusError(Exception):
    def __init__(self, status_code, message="error"):
        super().__init__(message)
        self.status_code = status_code


class APIConnectionError(Exception):
    """Name-alike of the SDKs' connection error classes."""


@pytest.mark.parametrize("exc", [
    _StatusError(529, "Error code: 529 - overloaded_error"),
    _StatusError(500), _StatusError(502), _StatusError(503), _StatusError(504),
    APIConnectionError("Connection error."),
    Exception("Server disconnected without sending a response."),
    Exception("upstream connect error or disconnect/reset before headers"),
])
def test_transient_errors_are_recognized(exc):
    assert is_transient_error(exc)


@pytest.mark.parametrize("exc", [
    _StatusError(400, "prompt is too long"),
    _StatusError(401, "invalid x-api-key"),
    _StatusError(404, "model not found"),
    ValueError("bad JSON"),
])
def test_permanent_errors_are_not_transient(exc):
    assert not is_transient_error(exc)
    assert not is_rate_limit_error(exc)


def _sleepless(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(retry_module.time, "sleep", lambda s: sleeps.append(s))
    return sleeps


def test_policy_retries_transient_errors(monkeypatch):
    sleeps = _sleepless(monkeypatch)
    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise _StatusError(529, "overloaded_error")
        return "ok"

    messages: list[str] = []
    assert RateLimitPolicy(prefix="TEST").call(flaky, on_retry=messages.append) == "ok"
    assert attempts["n"] == 3
    assert len(sleeps) == 2
    assert all("transient" in m.lower() for m in messages)


def test_policy_gives_up_after_transient_retry_budget(monkeypatch):
    _sleepless(monkeypatch)
    monkeypatch.setenv("TEST_TRANSIENT_RETRIES", "2")
    attempts = {"n": 0}

    def always_down():
        attempts["n"] += 1
        raise _StatusError(503, "service unavailable")

    with pytest.raises(_StatusError):
        RateLimitPolicy(prefix="TEST").call(always_down)
    assert attempts["n"] == 3  # first try + 2 retries


def test_policy_does_not_retry_permanent_errors(monkeypatch):
    sleeps = _sleepless(monkeypatch)
    attempts = {"n": 0}

    def bad_request():
        attempts["n"] += 1
        raise _StatusError(400, "prompt is too long")

    with pytest.raises(_StatusError):
        RateLimitPolicy(prefix="TEST").call(bad_request)
    assert attempts["n"] == 1 and sleeps == []


def test_policy_still_retries_rate_limits(monkeypatch):
    _sleepless(monkeypatch)
    attempts = {"n": 0}

    def limited():
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise _StatusError(429, "rate limit")
        return "ok"

    assert RateLimitPolicy(prefix="TEST").call(limited) == "ok"


def _openai_response(tool_calls=None, content="", finish_reason="tool_calls", choices=True):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish_reason)] if choices else []
    )


def _openai_call(call_id, name="vm_run_command", args='{"command": "ls"}'):
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=args))


def test_openai_missing_tool_call_ids_are_synthesized_and_unique():
    response = _openai_response([_openai_call(None), _openai_call("", name="vm_read_file",
                                                                  args='{"remote_path": "x"}')])
    parsed = OpenAIBackend._parse(response)
    ids = [tc.id for tc in parsed.tool_calls]
    assert all(ids) and len(set(ids)) == 2
    # The synthesized ids round-trip into the next request.
    rendered = OpenAIBackend._render_turn(Turn(role="assistant", tool_calls=parsed.tool_calls))
    assert [c["id"] for c in rendered[0]["tool_calls"]] == ids


def test_openai_empty_choices_is_a_soft_stop():
    parsed = OpenAIBackend._parse(_openai_response(choices=False))
    assert parsed.text == "" and parsed.tool_calls == [] and parsed.stop_reason == "other"



# ---------------------------------------------------------------------------
# OpenAI-compatible: a model that allows fewer output tokens than requested
# ---------------------------------------------------------------------------

class _BadRequest(Exception):
    status_code = 400


class _Completions:
    """Fake chat-completions endpoint: ``reject(cap)`` returns the error text
    for a request with that output cap, or None to answer it."""

    def __init__(self, reject):
        self.reject = reject
        self.caps: list[int] = []

    def create(self, **kwargs):
        cap = kwargs["max_completion_tokens"]
        self.caps.append(cap)
        message = self.reject(cap)
        if message:
            raise _BadRequest(message)
        return _openai_response(content="ok", finish_reason="stop")


def _output_limit(limit):
    """OpenAI's error for a model whose output limit is ``limit``."""
    return lambda cap: (
        f"Error code: 400 - max_tokens is too large: {cap}. This model supports at most "
        f"{limit} completion tokens, whereas you provided {cap}." if cap > limit else None
    )


def _context_window(context, messages, functions=0):
    """OpenAI's / older vLLM's error for a prompt that leaves too little room."""
    def reject(cap):
        total = messages + functions + cap
        if total <= context:
            return None
        parts = f"{messages} in the messages, " + (
            f"{functions} in the functions, and " if functions else "")
        return (f"Error code: 400 - This model's maximum context length is {context} tokens. "
                f"However, you requested {total} tokens ({parts}{cap} in the completion). "
                "Please reduce the length of the messages or completion.")
    return reject


def _client(completions):
    return SimpleNamespace(chat=SimpleNamespace(completions=completions))


def _ask(backend, cap=8192):
    notes: list[str] = []
    out = backend.generate(system="s", transcript=[Turn(role="user", text="hi")], tools=[],
                           max_tokens=cap, on_retry=notes.append)
    return out, notes


def test_openai_lowers_the_cap_to_the_models_output_limit_and_keeps_it():
    completions = _Completions(_output_limit(4096))
    backend = OpenAIBackend(_client(completions), "gpt-4-turbo")
    out, notes = _ask(backend)
    assert out.text == "ok"
    assert completions.caps == [8192, 4096]
    assert "at most 4096" in notes[0]
    _ask(backend)  # the model's limit is remembered: no second rejection
    assert completions.caps == [8192, 4096, 4096]


def test_openai_fits_the_cap_into_a_small_context_window():
    completions = _Completions(_context_window(8192, messages=2100))
    backend = OpenAIBackend(_client(completions), "local-model")
    out, _ = _ask(backend)
    assert out.text == "ok" and completions.caps == [8192, 6092]
    # Room depends on the prompt, so it is worked out again for each request.
    _ask(backend, cap=8192)
    assert completions.caps == [8192, 6092, 8192, 6092]


def test_openai_counts_tool_definitions_in_the_prompt():
    # An 8k model reports the tools' tokens apart from the messages'.
    completions = _Completions(_context_window(8192, messages=1600, functions=208))
    out, _ = _ask(OpenAIBackend(_client(completions), "gpt-4"))
    assert out.text == "ok" and completions.caps == [8192, 6384]


def test_openai_reads_the_newer_vllm_wording():
    def reject(cap):
        if cap + 2048 > 8192:
            return (f"'max_tokens' or 'max_completion_tokens' is too large: {cap}. This model's "
                    "maximum context length is 8192 tokens and your request has 2048 input "
                    f"tokens ({cap} > 8192 - 2048).")
        return None
    completions = _Completions(reject)
    out, _ = _ask(OpenAIBackend(_client(completions), "local-model"))
    assert out.text == "ok" and completions.caps == [8192, 6144]


def test_openai_applies_an_output_limit_then_the_context_room():
    output, context = _output_limit(4096), _context_window(6000, messages=2500)
    completions = _Completions(lambda cap: output(cap) or context(cap))
    out, _ = _ask(OpenAIBackend(_client(completions), "small-model"))
    assert out.text == "ok" and completions.caps == [8192, 4096, 3500]


def test_openai_lets_the_error_stand_when_the_context_is_all_but_full():
    completions = _Completions(_context_window(8192, messages=8000))
    with pytest.raises(_BadRequest, match="maximum context length"):
        _ask(OpenAIBackend(_client(completions), "local-model"))
    assert completions.caps == [8192]


def test_openai_other_bad_requests_still_raise():
    completions = _Completions(lambda cap: "Error code: 400 - Invalid 'messages[1].content'")
    with pytest.raises(_BadRequest):
        _ask(OpenAIBackend(_client(completions), "gpt-4o"))
    assert completions.caps == [8192]
