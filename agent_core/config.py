"""Configuration loader — reads ae_config.toml (or .env) for VM and HotCRP settings."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

try:
    import tomllib  # Python 3.11+
except ImportError:
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ImportError:
        tomllib = None  # type: ignore[assignment]

from dotenv import load_dotenv

load_dotenv()

_CONFIG_FILENAME = "ae_config.toml"


def _find_config_file() -> Optional[Path]:
    """Search for ae_config.toml: cwd, then home directory."""
    for directory in [Path.cwd(), Path.home()]:
        candidate = directory / _CONFIG_FILENAME
        if candidate.exists():
            return candidate
    return None


def _load_toml(path: Path) -> dict:
    if tomllib is None:
        return {}
    if not path.exists():
        return {}
    with open(path, "rb") as f:
        return tomllib.load(f)


class Config:
    """
    Merged configuration from ae_config.toml and environment variables.
    Environment variables always take precedence over the config file.
    """

    def __init__(self, config_path: Optional[Path] = None) -> None:
        path = config_path or _find_config_file()
        self._data: dict = _load_toml(path) if path else {}

    def _get(self, section: str, key: str, env_var: str, default: str = "") -> str:
        env_val = os.environ.get(env_var, "")
        if env_val:
            return env_val
        return str(self._data.get(section, {}).get(key, default))

    def _get_int(self, section: str, key: str, env_var: str, default: int) -> int:
        val = self._get(section, key, env_var, "")
        if val:
            try:
                return int(val)
            except ValueError:
                pass
        return default

    def _get_float(self, section: str, key: str, env_var: str, default: float) -> float:
        val = self._get(section, key, env_var, "")
        if val:
            try:
                return float(val)
            except ValueError:
                pass
        return default

    # -- VM settings --

    @property
    def vm_host(self) -> str:
        return self._get("vm", "host", "VM_HOST")

    @property
    def vm_user(self) -> str:
        return self._get("vm", "user", "VM_USER")

    @property
    def vm_key_path(self) -> str:
        return self._get("vm", "key_path", "VM_KEY_PATH")

    @property
    def vm_password(self) -> str:
        return self._get("vm", "password", "VM_PASSWORD")

    @property
    def vm_port(self) -> int:
        return self._get_int("vm", "port", "VM_PORT", 22)

    @property
    def vm_step_budget(self) -> int:
        return self._get_int("vm", "step_budget", "VM_STEP_BUDGET", 50)

    def configured_vm_step_budget(self) -> Optional[int]:
        """VM_STEP_BUDGET as configured (env or ae_config.toml), or None if unset or not an int.

        Unlike ``vm_step_budget`` this does not apply a default, so a caller with
        its own default can tell "not configured" apart from "configured as 50".
        """
        value = self._get("vm", "step_budget", "VM_STEP_BUDGET", "").strip()
        try:
            return int(value) if value else None
        except ValueError:
            return None

    # -- HotCRP settings --

    @property
    def hotcrp_url(self) -> str:
        return self._get("hotcrp", "url", "HOTCRP_URL")

    @property
    def hotcrp_username(self) -> str:
        return self._get("hotcrp", "username", "HOTCRP_USERNAME")

    @property
    def hotcrp_password(self) -> str:
        return self._get("hotcrp", "password", "HOTCRP_PASSWORD")

    # -- OpenAI-compatible backend --

    @property
    def openai_api_key(self) -> str:
        return self._get("openai", "api_key", "OPENAI_API_KEY")

    @property
    def openai_model(self) -> str:
        return self._get("openai", "model", "OPENAI_MODEL", "gpt-4o")

    @property
    def openai_base_url(self) -> str:
        return self._get("openai", "base_url", "OPENAI_BASE_URL")

    @property
    def openai_max_completion_tokens(self) -> int:
        return self._get_int(
            "openai",
            "max_completion_tokens",
            "OPENAI_MAX_COMPLETION_TOKENS",
            2048,
        )

    @property
    def openai_rate_limit_retries(self) -> int:
        return self._get_int(
            "openai",
            "rate_limit_retries",
            "OPENAI_RATE_LIMIT_RETRIES",
            6,
        )

    @property
    def openai_request_interval_seconds(self) -> float:
        return self._get_float(
            "openai",
            "request_interval_seconds",
            "OPENAI_REQUEST_INTERVAL_SECONDS",
            0.0,
        )

    @property
    def openai_retry_base_delay_seconds(self) -> float:
        return self._get_float(
            "openai",
            "retry_base_delay_seconds",
            "OPENAI_RETRY_BASE_DELAY_SECONDS",
            5.0,
        )

    @property
    def openai_retry_max_delay_seconds(self) -> float:
        return self._get_float(
            "openai",
            "retry_max_delay_seconds",
            "OPENAI_RETRY_MAX_DELAY_SECONDS",
            90.0,
        )

    def has_openai(self) -> bool:
        return bool(self.openai_api_key)

    # -- Gemini backend --

    @property
    def gemini_api_key(self) -> str:
        return self._get("gemini", "api_key", "GEMINI_API_KEY")

    @property
    def gemini_model(self) -> str:
        return self._get("gemini", "model", "GEMINI_MODEL", "gemini-2.5-flash")

    @property
    def gemini_max_output_tokens(self) -> int:
        return self._get_int(
            "gemini",
            "max_output_tokens",
            "GEMINI_MAX_OUTPUT_TOKENS",
            2048,
        )

    @property
    def gemini_request_interval_seconds(self) -> float:
        return self._get_float(
            "gemini",
            "request_interval_seconds",
            "GEMINI_REQUEST_INTERVAL_SECONDS",
            0.0,
        )

    @property
    def gemini_rate_limit_retries(self) -> int:
        return self._get_int(
            "gemini",
            "rate_limit_retries",
            "GEMINI_RATE_LIMIT_RETRIES",
            6,
        )

    @property
    def gemini_retry_base_delay_seconds(self) -> float:
        return self._get_float(
            "gemini",
            "retry_base_delay_seconds",
            "GEMINI_RETRY_BASE_DELAY_SECONDS",
            5.0,
        )

    @property
    def gemini_retry_max_delay_seconds(self) -> float:
        return self._get_float(
            "gemini",
            "retry_max_delay_seconds",
            "GEMINI_RETRY_MAX_DELAY_SECONDS",
            90.0,
        )

    def has_gemini(self) -> bool:
        return bool(self.gemini_api_key)

    # -- Anthropic / GitHub --

    @property
    def anthropic_api_key(self) -> str:
        return self._get("anthropic", "api_key", "ANTHROPIC_API_KEY")

    @property
    def anthropic_base_url(self) -> str:
        return self._get("anthropic", "base_url", "ANTHROPIC_BASE_URL")

    @property
    def anthropic_model(self) -> str:
        return self._get("anthropic", "model", "ANTHROPIC_MODEL")

    @property
    def anthropic_max_tokens(self) -> int:
        return self._get_int("anthropic", "max_tokens", "ANTHROPIC_MAX_TOKENS", 8096)

    @property
    def anthropic_rate_limit_retries(self) -> int:
        return self._get_int(
            "anthropic", "rate_limit_retries", "ANTHROPIC_RATE_LIMIT_RETRIES", 6
        )

    @property
    def github_token(self) -> str:
        return self._get("github", "token", "GITHUB_TOKEN")

    def has_vm(self) -> bool:
        return bool(self.vm_host and self.vm_user and (self.vm_key_path or self.vm_password))

    def has_hotcrp(self) -> bool:
        return bool(self.hotcrp_url and self.hotcrp_username and self.hotcrp_password)

    def summary(self) -> str:
        parts = []
        if self.has_vm():
            parts.append(f"VM: {self.vm_user}@{self.vm_host}:{self.vm_port}")
        if self.has_hotcrp():
            parts.append(f"HotCRP: {self.hotcrp_url}")
        return " | ".join(parts) if parts else "(no VM or HotCRP configured)"


def apply_config_env(cfg: Config) -> None:
    """Expose selected config values as env vars for downstream clients/tools.

    Backend detection and the LLM clients read env vars only; this is what
    makes ``ae_config.toml`` keys count for both cli.py and repro_cli.py.
    Existing env vars always win (they take precedence over the config file).
    """
    if cfg.anthropic_api_key and not os.environ.get("ANTHROPIC_API_KEY"):
        os.environ["ANTHROPIC_API_KEY"] = cfg.anthropic_api_key
    if cfg.anthropic_base_url and not os.environ.get("ANTHROPIC_BASE_URL"):
        os.environ["ANTHROPIC_BASE_URL"] = cfg.anthropic_base_url
    if cfg.anthropic_model and not os.environ.get("ANTHROPIC_MODEL"):
        os.environ["ANTHROPIC_MODEL"] = cfg.anthropic_model
    if not os.environ.get("ANTHROPIC_MAX_TOKENS"):
        os.environ["ANTHROPIC_MAX_TOKENS"] = str(cfg.anthropic_max_tokens)
    if not os.environ.get("ANTHROPIC_RATE_LIMIT_RETRIES"):
        os.environ["ANTHROPIC_RATE_LIMIT_RETRIES"] = str(cfg.anthropic_rate_limit_retries)
    if cfg.has_gemini() and not os.environ.get("GEMINI_API_KEY"):
        os.environ["GEMINI_API_KEY"] = cfg.gemini_api_key
    if cfg.gemini_model and not os.environ.get("GEMINI_MODEL"):
        os.environ["GEMINI_MODEL"] = cfg.gemini_model
    if not os.environ.get("GEMINI_MAX_OUTPUT_TOKENS"):
        os.environ["GEMINI_MAX_OUTPUT_TOKENS"] = str(cfg.gemini_max_output_tokens)
    if not os.environ.get("GEMINI_REQUEST_INTERVAL_SECONDS"):
        os.environ["GEMINI_REQUEST_INTERVAL_SECONDS"] = str(
            cfg.gemini_request_interval_seconds
        )
    if not os.environ.get("GEMINI_RATE_LIMIT_RETRIES"):
        os.environ["GEMINI_RATE_LIMIT_RETRIES"] = str(cfg.gemini_rate_limit_retries)
    if not os.environ.get("GEMINI_RETRY_BASE_DELAY_SECONDS"):
        os.environ["GEMINI_RETRY_BASE_DELAY_SECONDS"] = str(
            cfg.gemini_retry_base_delay_seconds
        )
    if not os.environ.get("GEMINI_RETRY_MAX_DELAY_SECONDS"):
        os.environ["GEMINI_RETRY_MAX_DELAY_SECONDS"] = str(
            cfg.gemini_retry_max_delay_seconds
        )
    if cfg.has_openai() and not os.environ.get("OPENAI_API_KEY"):
        os.environ["OPENAI_API_KEY"] = cfg.openai_api_key
    if cfg.openai_base_url and not os.environ.get("OPENAI_BASE_URL"):
        os.environ["OPENAI_BASE_URL"] = cfg.openai_base_url
    if cfg.openai_model and not os.environ.get("OPENAI_MODEL"):
        os.environ["OPENAI_MODEL"] = cfg.openai_model
    if not os.environ.get("OPENAI_MAX_COMPLETION_TOKENS"):
        os.environ["OPENAI_MAX_COMPLETION_TOKENS"] = str(cfg.openai_max_completion_tokens)
    if not os.environ.get("OPENAI_RATE_LIMIT_RETRIES"):
        os.environ["OPENAI_RATE_LIMIT_RETRIES"] = str(cfg.openai_rate_limit_retries)
    if not os.environ.get("OPENAI_REQUEST_INTERVAL_SECONDS"):
        os.environ["OPENAI_REQUEST_INTERVAL_SECONDS"] = str(
            cfg.openai_request_interval_seconds
        )
    if not os.environ.get("OPENAI_RETRY_BASE_DELAY_SECONDS"):
        os.environ["OPENAI_RETRY_BASE_DELAY_SECONDS"] = str(
            cfg.openai_retry_base_delay_seconds
        )
    if not os.environ.get("OPENAI_RETRY_MAX_DELAY_SECONDS"):
        os.environ["OPENAI_RETRY_MAX_DELAY_SECONDS"] = str(
            cfg.openai_retry_max_delay_seconds
        )
    if cfg.github_token and not os.environ.get("GITHUB_TOKEN"):
        os.environ["GITHUB_TOKEN"] = cfg.github_token
