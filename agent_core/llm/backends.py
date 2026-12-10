"""Thin per-provider adapters: render a transcript, call the API, parse back.

Each backend implements exactly one method, :meth:`LLMBackend.generate`, plus
the private render/parse helpers it needs. All loop mechanics, tool dispatch,
eviction, checkpointing, and review parsing live above this layer, so adding a
provider means adding one small adapter — not another copy of the loop.
"""

from __future__ import annotations

import base64
import json
import re
import uuid
from typing import Any, Callable, Optional

from agent_core.llm.retry import RateLimitPolicy
from agent_core.llm.transcript import LLMResponse, StopReason, ToolCall, Turn

try:  # pragma: no cover - import guard
    from google.genai import types as gemini_types  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    gemini_types = None


class LLMBackend:
    """Base class holding the shared retry policy and the public contract."""

    name: str = "llm"

    def __init__(self, model: str, *, policy: RateLimitPolicy) -> None:
        self.model = model
        self._policy = policy

    def generate(
        self,
        *,
        system: str,
        transcript: list[Turn],
        tools: list[dict],
        max_tokens: int,
        on_retry: Optional[Callable[[str], None]] = None,
    ) -> LLMResponse:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------

class AnthropicBackend(LLMBackend):
    name = "anthropic"

    def __init__(self, client, model: str) -> None:
        super().__init__(model, policy=RateLimitPolicy(prefix="ANTHROPIC"))
        self.client = client

    def generate(
        self,
        *,
        system: str,
        transcript: list[Turn],
        tools: list[dict],
        max_tokens: int,
        on_retry: Optional[Callable[[str], None]] = None,
    ) -> LLMResponse:
        messages = [self._render_turn(turn) for turn in transcript]
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=messages,
        )
        if tools:
            kwargs["tools"] = tools
        response = self._policy.call(
            lambda: self.client.messages.create(**kwargs), on_retry=on_retry
        )
        return self._parse(response)

    @staticmethod
    def _render_turn(turn: Turn) -> dict[str, Any]:
        if turn.role == "assistant":
            blocks: list[dict[str, Any]] = []
            if turn.text:
                blocks.append({"type": "text", "text": turn.text})
            for tc in turn.tool_calls:
                blocks.append(
                    {"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments}
                )
            if not blocks:
                blocks.append({"type": "text", "text": "(no textual response)"})
            return {"role": "assistant", "content": blocks}

        if turn.tool_results:
            content: list[dict[str, Any]] = [
                {
                    "type": "tool_result",
                    "tool_use_id": tr.call_id,
                    "content": tr.content,
                }
                for tr in turn.tool_results
            ]
            # Trailing text (e.g. an injected wrap-up) rides on the same user
            # turn so we never emit two consecutive user messages.
            if turn.text:
                content.append({"type": "text", "text": turn.text})
            return {"role": "user", "content": content}
        return {"role": "user", "content": turn.text}

    @staticmethod
    def _parse(response) -> LLMResponse:
        text = ""
        tool_calls: list[ToolCall] = []
        for block in getattr(response, "content", []) or []:
            btype = getattr(block, "type", None)
            if btype == "text":
                text += getattr(block, "text", "") or ""
            elif btype == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=getattr(block, "id", ""),
                        name=getattr(block, "name", ""),
                        arguments=dict(getattr(block, "input", {}) or {}),
                    )
                )
        stop = _map_stop_reason(
            getattr(response, "stop_reason", None),
            has_tool_calls=bool(tool_calls),
            complete_values={"end_turn", "stop_sequence"},
            tool_values={"tool_use"},
            truncated_values={"max_tokens"},
        )
        return LLMResponse(text=text, tool_calls=tool_calls, stop_reason=stop)


# ---------------------------------------------------------------------------
# OpenAI-compatible
# ---------------------------------------------------------------------------

# How a server says the requested output cap is more than the model allows:
# "...supports at most 4096 completion tokens" (OpenAI); or "maximum context
# length is 8192 tokens. However, you requested 10240 tokens (1840 in the
# messages, 208 in the functions, and 8192 in the completion)" (OpenAI, vLLM);
# or "maximum context length is 8192 tokens and your request has 2048 input
# tokens" (newer vLLM).
_MODEL_OUTPUT_LIMIT_RE = re.compile(r"at most (\d+) completion tokens", re.IGNORECASE)
_CONTEXT_LENGTH_RE = re.compile(r"maximum context length is (\d+) tokens", re.IGNORECASE)
_REQUESTED_RE = re.compile(
    r"you requested (\d+) tokens \([^)]*?(\d+) in the completion", re.IGNORECASE
)
_INPUT_TOKENS_RE = re.compile(r"has (\d+) input tokens", re.IGNORECASE)
# Less room than this after the prompt means the context is all but full: let
# the error stand rather than return a reply cut off after a few words.
_MIN_RETRY_COMPLETION_TOKENS = 256


def _allowed_completion_tokens(exc: Exception, requested: int) -> tuple[Optional[int], bool]:
    """(cap the server allows, whether it holds for every request) from its error.

    ``(None, False)`` when the error is not about the requested output cap, or
    names no usable lower cap.
    """
    text = str(exc)
    match = _MODEL_OUTPUT_LIMIT_RE.search(text)
    if match:
        allowed = int(match.group(1))
        return (allowed, True) if 0 < allowed < requested else (None, False)
    context = _CONTEXT_LENGTH_RE.search(text)
    if not context:
        return None, False
    # The room left after this prompt (tool definitions included); later,
    # longer prompts leave less, so this holds for this request only.
    requested_match = _REQUESTED_RE.search(text)
    input_match = _INPUT_TOKENS_RE.search(text)
    if requested_match:
        prompt = int(requested_match.group(1)) - int(requested_match.group(2))
    elif input_match:
        prompt = int(input_match.group(1))
    else:
        return None, False
    allowed = int(context.group(1)) - prompt
    if _MIN_RETRY_COMPLETION_TOKENS <= allowed < requested:
        return allowed, False
    return None, False


class OpenAIBackend(LLMBackend):
    name = "openai"

    def __init__(self, client, model: str) -> None:
        super().__init__(model, policy=RateLimitPolicy(prefix="OPENAI"))
        self.client = client
        # The model's own output limit, once a server has named it.
        self._output_limit: Optional[int] = None

    def generate(
        self,
        *,
        system: str,
        transcript: list[Turn],
        tools: list[dict],
        max_tokens: int,
        on_retry: Optional[Callable[[str], None]] = None,
    ) -> LLMResponse:
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for turn in transcript:
            messages.extend(self._render_turn(turn))
        if self._output_limit:
            max_tokens = min(max_tokens, self._output_limit)
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_completion_tokens=max_tokens,
            messages=messages,
        )
        if tools:
            kwargs["tools"] = _openai_tool_definitions(tools)
        # A model that allows fewer output tokens than the configured cap (an
        # older OpenAI model, a small-context local model) rejects the request
        # outright; ask again with the cap its error names. Each correction
        # lowers the cap, and a model can name two limits (its own output limit,
        # then the room its context leaves), so at most two corrections.
        corrections = 0
        while True:
            try:
                response = self._policy.call(
                    lambda: self.client.chat.completions.create(**kwargs), on_retry=on_retry
                )
                break
            except Exception as exc:
                requested = kwargs["max_completion_tokens"]
                allowed, model_wide = _allowed_completion_tokens(exc, requested)
                if allowed is None or corrections == 2:
                    raise
                corrections += 1
                if model_wide:
                    self._output_limit = allowed
                if on_retry is not None:
                    on_retry(
                        f"OpenAI-compatible model allows at most {allowed} output tokens "
                        f"(requested {requested}); retrying with {allowed}"
                    )
                kwargs["max_completion_tokens"] = allowed
        return self._parse(response)

    @staticmethod
    def _render_turn(turn: Turn) -> list[dict[str, Any]]:
        if turn.role == "assistant":
            msg: dict[str, Any] = {"role": "assistant", "content": turn.text or ""}
            if turn.tool_calls:
                msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in turn.tool_calls
                ]
            return [msg]

        if turn.tool_results:
            msgs: list[dict[str, Any]] = [
                {"role": "tool", "tool_call_id": tr.call_id, "content": tr.content}
                for tr in turn.tool_results
            ]
            if turn.text:
                msgs.append({"role": "user", "content": turn.text})
            return msgs
        return [{"role": "user", "content": turn.text}]

    @staticmethod
    def _parse(response) -> LLMResponse:
        choices = getattr(response, "choices", None) or []
        if not choices:
            # Some OpenAI-compatible servers answer an overloaded or filtered
            # request with no choices; treat it as an empty, unexplained stop
            # (the loop nudges) rather than crashing on choices[0].
            return LLMResponse(text="", tool_calls=[], stop_reason="other")
        choice = choices[0]
        msg = choice.message
        text = getattr(msg, "content", None) or ""
        finish_reason = getattr(choice, "finish_reason", None)
        tool_calls: list[ToolCall] = []
        for tc in getattr(msg, "tool_calls", None) or []:
            try:
                arguments = json.loads(tc.function.arguments)
            except (json.JSONDecodeError, TypeError):
                arguments = None
            if not isinstance(arguments, dict):
                # Malformed arguments — typically the response was cut at
                # max tokens mid-call. Dropping the call (instead of running
                # the tool with {}) lets the truncated stop reason surface,
                # and the loop already answers/ends cleanly on truncation.
                if finish_reason == "length":
                    continue
                arguments = {}
            # vLLM/Ollama-style servers may omit the id; every tool result must
            # reference its call, so synthesize a unique one.
            call_id = getattr(tc, "id", None) or f"call_{uuid.uuid4().hex[:24]}"
            tool_calls.append(
                ToolCall(id=call_id, name=tc.function.name, arguments=arguments)
            )
        stop = _map_stop_reason(
            finish_reason,
            has_tool_calls=bool(tool_calls),
            complete_values={"stop"},
            tool_values={"tool_calls"},
            truncated_values={"length"},
        )
        return LLMResponse(text=text, tool_calls=tool_calls, stop_reason=stop)


def _openai_tool_definitions(tools: list[dict]) -> list[dict]:
    """Convert Anthropic-format tool definitions to OpenAI function-calling format."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        }
        for t in tools
    ]


# ---------------------------------------------------------------------------
# Gemini
# ---------------------------------------------------------------------------

class GeminiBackend(LLMBackend):
    name = "gemini"

    def __init__(self, client, model: str) -> None:
        if gemini_types is None:
            raise RuntimeError(
                "google-genai package not installed. Run: pip install google-genai"
            )
        super().__init__(model, policy=RateLimitPolicy(prefix="GEMINI"))
        self.client = client
        self._types = gemini_types

    def generate(
        self,
        *,
        system: str,
        transcript: list[Turn],
        tools: list[dict],
        max_tokens: int,
        on_retry: Optional[Callable[[str], None]] = None,
    ) -> LLMResponse:
        contents = [self._render_turn(turn) for turn in transcript]
        config_kwargs: dict[str, Any] = dict(
            system_instruction=system,
            max_output_tokens=max_tokens,
        )
        if tools:
            config_kwargs["tools"] = [
                self._types.Tool(function_declarations=_gemini_tool_declarations(tools))
            ]
            config_kwargs["automatic_function_calling"] = (
                self._types.AutomaticFunctionCallingConfig(disable=True)
            )
        config = self._types.GenerateContentConfig(**config_kwargs)
        response = self._policy.call(
            lambda: self.client.models.generate_content(
                model=self.model, contents=contents, config=config
            ),
            on_retry=on_retry,
        )
        return self._parse(response)

    def _render_turn(self, turn: Turn):
        if turn.role == "assistant":
            parts = []
            if turn.text:
                parts.append(self._types.Part(text=turn.text))
            for tc in turn.tool_calls:
                part_kwargs: dict[str, Any] = dict(
                    function_call=self._types.FunctionCall(
                        id=tc.id or None, name=tc.name, args=tc.arguments
                    )
                )
                # thought_signature is stored base64-encoded so the transcript
                # stays JSON-serializable for checkpoints; decode back to bytes.
                signature = tc.metadata.get("thought_signature")
                if signature is not None:
                    part_kwargs["thought_signature"] = base64.b64decode(signature)
                parts.append(self._types.Part(**part_kwargs))
            if not parts:
                parts.append(self._types.Part(text="(no textual response)"))
            return self._types.Content(role="model", parts=parts)

        if turn.tool_results:
            parts = [
                self._types.Part(
                    function_response=self._types.FunctionResponse(
                        id=tr.call_id or None,
                        name=tr.name,
                        response=_coerce_tool_payload(tr.content),
                    )
                )
                for tr in turn.tool_results
            ]
            if turn.text:
                parts.append(self._types.Part(text=turn.text))
            return self._types.Content(role="user", parts=parts)
        return self._types.Content(role="user", parts=[self._types.Part(text=turn.text)])

    def _parse(self, response) -> LLMResponse:
        text = _collect_gemini_text(response)
        tool_calls: list[ToolCall] = []
        candidates = getattr(response, "candidates", []) or []
        finish_reason = None
        if candidates:
            finish_reason = getattr(candidates[0], "finish_reason", None)
            content = getattr(candidates[0], "content", None)
            for part in getattr(content, "parts", []) or []:
                fc = getattr(part, "function_call", None)
                if fc is None:
                    continue
                metadata: dict[str, Any] = {}
                signature = getattr(part, "thought_signature", None)
                if signature is not None:
                    # Gemini returns this as bytes; base64-encode so the
                    # normalized transcript is JSON-serializable (checkpoints).
                    if isinstance(signature, (bytes, bytearray)):
                        signature = base64.b64encode(bytes(signature)).decode("ascii")
                    metadata["thought_signature"] = signature
                tool_calls.append(
                    ToolCall(
                        id=getattr(fc, "id", "") or "",
                        name=getattr(fc, "name", ""),
                        arguments=dict(getattr(fc, "args", {}) or {}),
                        metadata=metadata,
                    )
                )
        stop = _map_stop_reason(
            str(finish_reason) if finish_reason is not None else None,
            has_tool_calls=bool(tool_calls),
            complete_values={"STOP", "FinishReason.STOP", "1"},
            tool_values=set(),
            truncated_values={"MAX_TOKENS", "FinishReason.MAX_TOKENS", "2"},
        )
        return LLMResponse(text=text, tool_calls=tool_calls, stop_reason=stop)


def _gemini_tool_declarations(tools: list[dict]) -> list[Any]:
    if gemini_types is None:  # pragma: no cover
        raise RuntimeError("google-genai package not installed.")
    return [
        gemini_types.FunctionDeclaration(
            name=tool["name"],
            description=tool["description"],
            parametersJsonSchema=tool["input_schema"],
        )
        for tool in tools
    ]


def _coerce_tool_payload(result_str: str) -> dict[str, Any]:
    """Convert a tool JSON string into a Gemini function-response payload."""
    try:
        payload = json.loads(result_str)
    except json.JSONDecodeError:
        return {"output": result_str}

    if isinstance(payload, dict):
        if "error" in payload and "output" not in payload:
            return payload
        return {"output": payload}
    return {"output": payload}


def _collect_gemini_text(response) -> str:
    """Extract plain text from a Gemini response without touching ``response.text``.

    Accessing ``response.text`` emits a noisy SDK warning when function_call
    parts are present, so iterate parts directly.
    """
    try:
        candidates = getattr(response, "candidates", []) or []
        if not candidates:
            return ""
        content = getattr(candidates[0], "content", None)
        parts = getattr(content, "parts", []) or []
        text_parts = [getattr(p, "text", "") for p in parts if getattr(p, "text", "")]
        return "".join(text_parts)
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Shared helpers / factory
# ---------------------------------------------------------------------------

def _map_stop_reason(
    raw: Optional[str],
    *,
    has_tool_calls: bool,
    complete_values: set[str],
    tool_values: set[str],
    truncated_values: set[str],
) -> StopReason:
    """Fold a provider stop/finish string into a normalized StopReason.

    Tool calls always win: whenever the model emitted tool calls we must answer
    them regardless of the finish reason, or the next request 400s on a dangling
    assistant turn. This is the fix that used to be missing on the OpenAI path.
    """
    if has_tool_calls:
        return "tool_calls"
    if raw in tool_values:
        return "tool_calls"
    if raw in truncated_values:
        return "truncated"
    if raw in complete_values:
        return "complete"
    return "other"


def make_backend(backend: str, client, model: str) -> LLMBackend:
    """Construct the adapter for a detected backend name."""
    if backend == "gemini":
        return GeminiBackend(client, model)
    if backend == "openai":
        return OpenAIBackend(client, model)
    return AnthropicBackend(client, model)
