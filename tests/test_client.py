"""Tests for backend detection and client-selection helpers."""

from __future__ import annotations

import sys
from types import ModuleType

from agent_core.client import detect_backend, make_gemini_client


def test_detect_backend_prefers_gemini(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    assert detect_backend() == "gemini"


def test_detect_backend_uses_openai_when_gemini_missing(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    assert detect_backend() == "openai"


def test_detect_backend_falls_back_to_anthropic(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    assert detect_backend() == "anthropic"


def test_make_gemini_client_disables_sdk_429_retries(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test")
    captured: dict[str, object] = {}

    class FakeHttpRetryOptions:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeHttpOptions:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeClient:
        def __init__(self, **kwargs):
            captured["kwargs"] = kwargs

    fake_types = ModuleType("google.genai.types")
    fake_types.HttpOptions = FakeHttpOptions
    fake_types.HttpRetryOptions = FakeHttpRetryOptions

    fake_genai = ModuleType("google.genai")
    fake_genai.Client = FakeClient
    fake_genai.types = fake_types

    fake_google = ModuleType("google")
    fake_google.genai = fake_genai

    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)

    make_gemini_client()

    client_kwargs = captured["kwargs"]
    assert client_kwargs["api_key"] == "AIza-test"
    http_options = client_kwargs["http_options"]
    retry_options = http_options.kwargs["retryOptions"]
    assert retry_options.kwargs["httpStatusCodes"] == [408, 500, 502, 503, 504]
