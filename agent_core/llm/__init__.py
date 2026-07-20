"""Provider-agnostic LLM layer: normalized transcript, backends, retry helpers.

The three LLM providers (Anthropic, OpenAI-compatible, Gemini) differ only in
how a conversation is rendered to their native request format and how their
responses are parsed. Everything else — the agentic loop, tool dispatch,
history eviction, checkpointing, review parsing — is provider-agnostic and
lives above this layer. Each backend implements a single method, ``generate``,
that renders a normalized :class:`~ae_agent.llm.transcript.Turn` list to its
native format and parses the response back into a normalized
:class:`~ae_agent.llm.transcript.LLMResponse`.
"""

from agent_core.llm.transcript import (
    LLMResponse,
    StopReason,
    ToolCall,
    ToolResult,
    Turn,
    transcript_from_dicts,
    transcript_to_dicts,
)
from agent_core.llm.backends import (
    AnthropicBackend,
    GeminiBackend,
    LLMBackend,
    OpenAIBackend,
    make_backend,
)

__all__ = [
    "LLMResponse",
    "StopReason",
    "ToolCall",
    "ToolResult",
    "Turn",
    "transcript_from_dicts",
    "transcript_to_dicts",
    "AnthropicBackend",
    "GeminiBackend",
    "LLMBackend",
    "OpenAIBackend",
    "make_backend",
]
