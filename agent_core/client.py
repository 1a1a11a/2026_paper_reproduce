"""Anthropic and OpenAI-compatible client factories."""

from __future__ import annotations

import os
from typing import Literal

import httpx
import anthropic
from dotenv import load_dotenv

load_dotenv()

Backend = Literal["anthropic", "openai", "gemini"]


def detect_backend() -> Backend:
    """Auto-detect the configured LLM backend from environment variables."""
    if os.environ.get("GEMINI_API_KEY"):
        return "gemini"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    return "anthropic"


def _load_session_token() -> str | None:
    """Return a Bearer auth token for Claude Code remote container environments."""
    token_file = os.environ.get("CLAUDE_SESSION_INGRESS_TOKEN_FILE")
    if token_file:
        try:
            return open(token_file).read().strip() or None
        except OSError:
            pass
    return None


def make_client() -> anthropic.Anthropic:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    auth_token = os.environ.get("ANTHROPIC_AUTH_TOKEN") or _load_session_token()
    base_url = os.environ.get("ANTHROPIC_BASE_URL")

    # The Anthropic SDK uses httpx with trust_env=False by default, so it
    # ignores HTTPS_PROXY. Detect a proxy explicitly and pass it in.
    proxy_url = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    http_client = httpx.Client(proxy=proxy_url) if proxy_url else None

    kwargs: dict = {}
    if base_url:
        kwargs["base_url"] = base_url
    if http_client:
        kwargs["http_client"] = http_client

    # Prefer Bearer auth token (Claude Code remote sessions), then API key.
    if auth_token:
        return anthropic.Anthropic(auth_token=auth_token, **kwargs)

    if not api_key:
        raise RuntimeError(
            "No Anthropic credentials found. Set ANTHROPIC_API_KEY, "
            "ANTHROPIC_AUTH_TOKEN, or run inside a Claude Code remote session."
        )
    return anthropic.Anthropic(api_key=api_key, **kwargs)


def make_openai_client():
    """Return an openai.OpenAI client configured from env vars."""
    try:
        import openai  # noqa: PLC0415
    except ImportError as e:
        raise RuntimeError("openai package not installed. Run: pip install openai") from e

    api_key = os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL")  # for custom / local endpoints

    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. "
            "Set it to use an OpenAI-compatible backend."
        )

    kwargs: dict = {"api_key": api_key, "max_retries": 0}
    if base_url:
        kwargs["base_url"] = base_url
    return openai.OpenAI(**kwargs)


def make_gemini_client():
    """Return a google.genai.Client configured from env vars."""
    try:
        from google import genai  # noqa: PLC0415
        from google.genai import types as genai_types  # noqa: PLC0415
    except ImportError as e:
        raise RuntimeError(
            "google-genai package not installed. Run: pip install google-genai"
        ) from e

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Set it to use the Gemini backend."
        )

    # Let the outer review loop handle 429 pacing/backoff so we do not stack
    # SDK retries on top of agent-level retries. Keep SDK retries for transient
    # server-side failures.
    return genai.Client(
        api_key=api_key,
        http_options=genai_types.HttpOptions(
            retryOptions=genai_types.HttpRetryOptions(
                httpStatusCodes=[408, 500, 502, 503, 504]
            )
        ),
    )
