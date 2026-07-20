"""Unit tests for Config loader — TOML parsing, env-var overrides, defaults."""

from __future__ import annotations

import os
import textwrap
from pathlib import Path
from unittest.mock import patch

import pytest

from agent_core.config import Config


@pytest.fixture()
def sample_toml(tmp_path: Path) -> Path:
    """Write a minimal ae_config.toml and return its path."""
    cfg = tmp_path / "ae_config.toml"
    cfg.write_text(textwrap.dedent("""\
        [anthropic]
        api_key = "sk-ant-test"

        [openai]
        api_key = "sk-openai-test"
        model = "gpt-4o-mini"
        max_completion_tokens = 1536
        request_interval_seconds = 1.5
        rate_limit_retries = 4
        retry_base_delay_seconds = 3.0
        retry_max_delay_seconds = 30.0

        [gemini]
        api_key = "AIza-test"
        model = "gemini-2.5-flash"
        max_output_tokens = 1024
        request_interval_seconds = 2.5
        rate_limit_retries = 3
        retry_base_delay_seconds = 4.0
        retry_max_delay_seconds = 55.0

        [hotcrp]
        url      = "https://mlsys26ae.hotcrp.com"
        username = "reviewer@test.edu"
        password = "hotcrp-pass"

        [vm]
        host        = "10.0.0.1"
        user        = "ubuntu"
        key_path    = "~/.ssh/id_rsa"
        port        = 2222
        step_budget = 80

        [github]
        token = "ghp_test123"
    """))
    return cfg


@pytest.fixture()
def empty_toml(tmp_path: Path) -> Path:
    cfg = tmp_path / "ae_config.toml"
    cfg.write_text("")
    return cfg


# ---------------------------------------------------------------------------
# Basic TOML loading
# ---------------------------------------------------------------------------

_CONFIG_ENV_VARS = [
    "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_BASE_URL",
    "OPENAI_MAX_COMPLETION_TOKENS", "OPENAI_REQUEST_INTERVAL_SECONDS",
    "OPENAI_RATE_LIMIT_RETRIES", "OPENAI_RETRY_BASE_DELAY_SECONDS",
    "OPENAI_RETRY_MAX_DELAY_SECONDS",
    "GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_MAX_OUTPUT_TOKENS",
    "GEMINI_REQUEST_INTERVAL_SECONDS", "GEMINI_RATE_LIMIT_RETRIES",
    "GEMINI_RETRY_BASE_DELAY_SECONDS", "GEMINI_RETRY_MAX_DELAY_SECONDS",
    "GITHUB_TOKEN", "HOTCRP_URL", "HOTCRP_USERNAME", "HOTCRP_PASSWORD",
    "VM_HOST", "VM_USER", "VM_KEY_PATH", "VM_PASSWORD", "VM_PORT", "VM_STEP_BUDGET",
]


@pytest.fixture(autouse=True)
def _clean_config_env(monkeypatch):
    """Ensure no stale env vars leak into config tests."""
    for var in _CONFIG_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def test_loads_all_fields(sample_toml: Path):
    cfg = Config(config_path=sample_toml)
    assert cfg.anthropic_api_key == "sk-ant-test"
    assert cfg.openai_api_key == "sk-openai-test"
    assert cfg.openai_model == "gpt-4o-mini"
    assert cfg.openai_max_completion_tokens == 1536
    assert cfg.openai_request_interval_seconds == 1.5
    assert cfg.openai_rate_limit_retries == 4
    assert cfg.openai_retry_base_delay_seconds == 3.0
    assert cfg.openai_retry_max_delay_seconds == 30.0
    assert cfg.gemini_api_key == "AIza-test"
    assert cfg.gemini_model == "gemini-2.5-flash"
    assert cfg.gemini_max_output_tokens == 1024
    assert cfg.gemini_request_interval_seconds == 2.5
    assert cfg.gemini_rate_limit_retries == 3
    assert cfg.gemini_retry_base_delay_seconds == 4.0
    assert cfg.gemini_retry_max_delay_seconds == 55.0
    assert cfg.hotcrp_url == "https://mlsys26ae.hotcrp.com"
    assert cfg.hotcrp_username == "reviewer@test.edu"
    assert cfg.hotcrp_password == "hotcrp-pass"
    assert cfg.vm_host == "10.0.0.1"
    assert cfg.vm_user == "ubuntu"
    assert cfg.vm_key_path == "~/.ssh/id_rsa"
    assert cfg.vm_port == 2222
    assert cfg.vm_step_budget == 80
    assert cfg.github_token == "ghp_test123"


# ---------------------------------------------------------------------------
# Defaults when no config file exists
# ---------------------------------------------------------------------------

def test_defaults_when_no_file():
    cfg = Config(config_path=Path("/nonexistent/ae_config.toml"))
    assert cfg.vm_host == ""
    assert cfg.vm_user == ""
    assert cfg.vm_port == 22
    assert cfg.vm_step_budget == 50
    assert cfg.hotcrp_url == ""


def test_defaults_from_empty_file(empty_toml: Path):
    cfg = Config(config_path=empty_toml)
    assert cfg.vm_port == 22
    assert cfg.vm_step_budget == 50
    assert cfg.gemini_model == "gemini-2.5-flash"
    assert cfg.gemini_max_output_tokens == 2048
    assert cfg.gemini_request_interval_seconds == 0.0
    assert cfg.gemini_rate_limit_retries == 6
    assert cfg.gemini_retry_base_delay_seconds == 5.0
    assert cfg.gemini_retry_max_delay_seconds == 90.0


# ---------------------------------------------------------------------------
# Environment variable overrides
# ---------------------------------------------------------------------------

def test_env_overrides_toml(sample_toml: Path):
    env = {
        "VM_HOST": "override-host",
        "VM_PORT": "3333",
        "VM_STEP_BUDGET": "100",
        "HOTCRP_PASSWORD": "env-pass",
    }
    with patch.dict(os.environ, env, clear=False):
        cfg = Config(config_path=sample_toml)
        assert cfg.vm_host == "override-host"
        assert cfg.vm_port == 3333
        assert cfg.vm_step_budget == 100
        assert cfg.hotcrp_password == "env-pass"


def test_env_works_without_toml():
    env = {
        "VM_HOST": "env-host",
        "VM_USER": "env-user",
        "VM_KEY_PATH": "/tmp/key",
        "HOTCRP_URL": "https://test.hotcrp.com",
        "HOTCRP_USERNAME": "env-user@test.com",
        "HOTCRP_PASSWORD": "env-pass",
    }
    with patch.dict(os.environ, env, clear=False):
        cfg = Config(config_path=Path("/nonexistent"))
        assert cfg.vm_host == "env-host"
        assert cfg.vm_user == "env-user"
        assert cfg.has_vm()
        assert cfg.has_hotcrp()


# ---------------------------------------------------------------------------
# Invalid int values fall back to default
# ---------------------------------------------------------------------------

def test_invalid_int_falls_back(tmp_path: Path):
    cfg_file = tmp_path / "ae_config.toml"
    cfg_file.write_text(textwrap.dedent("""\
        [vm]
        port = "not-a-number"
        step_budget = "abc"

        [openai]
        max_completion_tokens = "nope"
        rate_limit_retries = "still-nope"
        request_interval_seconds = "bad"
        retry_base_delay_seconds = "bad"
        retry_max_delay_seconds = "bad"

        [gemini]
        max_output_tokens = "bad"
        request_interval_seconds = "bad"
        rate_limit_retries = "bad"
        retry_base_delay_seconds = "bad"
        retry_max_delay_seconds = "bad"
    """))
    cfg = Config(config_path=cfg_file)
    assert cfg.vm_port == 22
    assert cfg.vm_step_budget == 50
    assert cfg.openai_max_completion_tokens == 2048
    assert cfg.openai_rate_limit_retries == 6
    assert cfg.openai_request_interval_seconds == 0.0
    assert cfg.openai_retry_base_delay_seconds == 5.0
    assert cfg.openai_retry_max_delay_seconds == 90.0
    assert cfg.gemini_max_output_tokens == 2048
    assert cfg.gemini_request_interval_seconds == 0.0
    assert cfg.gemini_rate_limit_retries == 6
    assert cfg.gemini_retry_base_delay_seconds == 5.0
    assert cfg.gemini_retry_max_delay_seconds == 90.0


# ---------------------------------------------------------------------------
# has_*() helpers
# ---------------------------------------------------------------------------

def test_has_vm_requires_host_user_and_auth(sample_toml: Path):
    cfg = Config(config_path=sample_toml)
    assert cfg.has_vm() is True


def test_has_vm_false_when_missing():
    cfg = Config(config_path=Path("/nonexistent"))
    assert cfg.has_vm() is False


def test_has_vm_with_password(tmp_path: Path):
    cfg_file = tmp_path / "ae_config.toml"
    cfg_file.write_text(textwrap.dedent("""\
        [vm]
        host     = "10.0.0.1"
        user     = "ubuntu"
        password = "secret"
    """))
    cfg = Config(config_path=cfg_file)
    assert cfg.has_vm() is True


def test_has_hotcrp(sample_toml: Path):
    cfg = Config(config_path=sample_toml)
    assert cfg.has_hotcrp() is True


def test_has_hotcrp_false_when_missing():
    cfg = Config(config_path=Path("/nonexistent"))
    assert cfg.has_hotcrp() is False


def test_has_gemini(sample_toml: Path):
    cfg = Config(config_path=sample_toml)
    assert cfg.has_gemini() is True


# ---------------------------------------------------------------------------
# summary()
# ---------------------------------------------------------------------------

def test_summary_with_all(sample_toml: Path):
    cfg = Config(config_path=sample_toml)
    s = cfg.summary()
    assert "10.0.0.1" in s
    assert "mlsys26ae.hotcrp.com" in s


def test_summary_empty():
    cfg = Config(config_path=Path("/nonexistent"))
    assert "no VM or HotCRP configured" in cfg.summary()
