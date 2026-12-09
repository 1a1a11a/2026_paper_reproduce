"""Shared rate-limit detection, backoff, and request pacing for all backends.

Previously each of the three agent classes carried its own copy of this logic,
which is exactly how the review found fixes present in one backend but missing
in the others. Centralizing it keeps the three providers in lock-step.
"""

from __future__ import annotations

import os
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Callable, Optional

_RETRY_DELAY_RE = re.compile(r"(?i)\bretry in\s+([0-9]+(?:\.[0-9]+)?)\s*s\b")
_SECONDS_VALUE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*s?\s*$")


def read_int_env(name: str, default: int, minimum: int = 0) -> int:
    raw = os.environ.get(name)
    if raw:
        try:
            return max(minimum, int(raw))
        except ValueError:
            pass
    return max(minimum, default)


def read_float_env(name: str, default: float, minimum: float = 0.0) -> float:
    raw = os.environ.get(name)
    if raw:
        try:
            return max(minimum, float(raw))
        except ValueError:
            pass
    return max(minimum, default)


def is_rate_limit_error(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code == 429:
        return True

    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) == 429:
        return True

    text = str(exc).lower()
    return (
        "rate limit" in text
        or "quota violation" in text
        or "quotaviolation" in text
        or "error code: 429" in text
    )


# Server-side and network failures that are worth retrying: overload (Anthropic
# 529), gateway/server errors, request timeouts, and dropped connections.
_TRANSIENT_STATUS_CODES = {408, 500, 502, 503, 504, 520, 522, 524, 529}
_TRANSIENT_CLASS_NAMES = {
    "APIConnectionError", "APITimeoutError", "InternalServerError", "ServiceUnavailableError",
    "OverloadedError", "ServerError", "ConnectError", "ConnectTimeout", "ReadTimeout",
    "ReadError", "WriteError", "WriteTimeout", "PoolTimeout", "RemoteProtocolError",
    "ServiceUnavailable", "DeadlineExceeded",
}
_TRANSIENT_MESSAGE_RE = re.compile(
    r"(?i)overloaded|server disconnected|connection (?:reset|aborted|error|refused)"
    r"|upstream connect error|reset before headers|temporarily unavailable"
    r"|service unavailable|bad gateway|gateway time-?out|internal server error"
    r"|error code: 5\d\d"
)


def _status_code(exc: Exception) -> Optional[int]:
    for source in (exc, getattr(exc, "response", None)):
        for attr in ("status_code", "code", "status"):
            value = getattr(source, attr, None)
            if isinstance(value, int) and not isinstance(value, bool) and 100 <= value <= 599:
                return value
    return None


def is_transient_error(exc: Exception) -> bool:
    """Whether a failed LLM call is a temporary server/network problem worth retrying.

    Client errors (bad request, auth, not found) are permanent: retrying them
    only delays the failure. Rate limits are handled by ``is_rate_limit_error``.
    """
    status = _status_code(exc)
    if status is not None:
        return status in _TRANSIENT_STATUS_CODES
    if any(cls.__name__ in _TRANSIENT_CLASS_NAMES for cls in type(exc).__mro__):
        return True
    return bool(_TRANSIENT_MESSAGE_RE.search(str(exc)))


def compute_delay_seconds(
    exc: Exception,
    attempt: int,
    *,
    base_delay_seconds: float,
    max_delay_seconds: float,
) -> float:
    retry_after = retry_after_seconds(exc)
    if retry_after is not None:
        return min(max_delay_seconds, max(base_delay_seconds, retry_after))

    delay = min(max_delay_seconds, base_delay_seconds * (2 ** attempt))
    if "quota" in str(exc).lower():
        delay = min(max_delay_seconds, max(delay, base_delay_seconds * 2))
    return delay


def retry_after_seconds(exc: Exception) -> Optional[float]:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        headers = {}

    retry_after_ms = headers.get("retry-after-ms")
    if retry_after_ms:
        try:
            return max(0.0, float(retry_after_ms) / 1000.0)
        except ValueError:
            pass

    retry_after = headers.get("retry-after")
    if retry_after:
        try:
            return max(0.0, float(retry_after))
        except ValueError:
            try:
                retry_dt = parsedate_to_datetime(retry_after)
                if retry_dt.tzinfo is None:
                    retry_dt = retry_dt.replace(tzinfo=timezone.utc)
                return max(
                    0.0,
                    (retry_dt - datetime.now(tz=timezone.utc)).total_seconds(),
                )
            except Exception:
                pass

    details = getattr(exc, "details", None)
    if isinstance(details, dict):
        error_block = details
        nested_error = details.get("error")
        if isinstance(nested_error, dict):
            error_block = nested_error

        retry_delay = _parse_retry_delay_seconds(error_block.get("retryDelay"))
        if retry_delay is not None:
            return retry_delay

        detail_entries = error_block.get("details", [])
        if isinstance(detail_entries, list):
            for entry in detail_entries:
                if not isinstance(entry, dict):
                    continue
                retry_delay = _parse_retry_delay_seconds(entry.get("retryDelay"))
                if retry_delay is not None:
                    return retry_delay

    message = getattr(exc, "message", None) or str(exc)
    retry_delay = _parse_retry_delay_seconds(message)
    if retry_delay is not None:
        return retry_delay

    return None


def _parse_retry_delay_seconds(value: object) -> Optional[float]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None

    match = _SECONDS_VALUE_RE.match(text)
    if match:
        try:
            return max(0.0, float(match.group(1)))
        except ValueError:
            return None

    match = _RETRY_DELAY_RE.search(text)
    if match:
        try:
            return max(0.0, float(match.group(1)))
        except ValueError:
            return None

    return None


class RateLimitPolicy:
    """Retry-with-backoff + minimum request spacing, shared by every backend.

    ``call`` runs a thunk, retrying rate-limit errors (``<PREFIX>_RATE_LIMIT_RETRIES``)
    and transient server/network failures such as overload or a dropped
    connection (``<PREFIX>_TRANSIENT_RETRIES``), each with its own budget. Other
    failures surface immediately. ``on_retry`` is invoked with a human-readable
    message before each sleep so the caller can log it.
    """

    def __init__(
        self,
        *,
        prefix: str,
        default_retries: int = 6,
        default_base_delay: float = 5.0,
        default_max_delay: float = 90.0,
        default_interval: float = 0.0,
        default_transient_retries: int = 4,
    ) -> None:
        self.retries = read_int_env(f"{prefix}_RATE_LIMIT_RETRIES", default_retries, minimum=0)
        self.transient_retries = read_int_env(
            f"{prefix}_TRANSIENT_RETRIES", default_transient_retries, minimum=0
        )
        self.base_delay = read_float_env(
            f"{prefix}_RETRY_BASE_DELAY_SECONDS", default_base_delay, minimum=0.0
        )
        self.max_delay = max(
            self.base_delay,
            read_float_env(f"{prefix}_RETRY_MAX_DELAY_SECONDS", default_max_delay, minimum=0.0),
        )
        self.interval = read_float_env(
            f"{prefix}_REQUEST_INTERVAL_SECONDS", default_interval, minimum=0.0
        )
        self._label = prefix.capitalize()
        self._last_finished_at = 0.0

    def _wait_for_slot(self, on_retry: Optional[Callable[[str], None]]) -> None:
        if self.interval <= 0 or self._last_finished_at <= 0:
            return
        elapsed = time.monotonic() - self._last_finished_at
        remaining = self.interval - elapsed
        if remaining > 0:
            if on_retry:
                on_retry(f"Waiting {remaining:.1f}s before the next {self._label} request")
            time.sleep(remaining)

    def call(self, fn: Callable[[], object], *, on_retry: Optional[Callable[[str], None]] = None):
        rate_attempts = 0
        transient_attempts = 0
        while True:
            self._wait_for_slot(on_retry)
            try:
                result = fn()
                self._last_finished_at = time.monotonic()
                return result
            except Exception as exc:
                self._last_finished_at = time.monotonic()
                if is_rate_limit_error(exc):
                    if rate_attempts >= self.retries:
                        raise
                    delay = compute_delay_seconds(
                        exc,
                        rate_attempts,
                        base_delay_seconds=self.base_delay,
                        max_delay_seconds=self.max_delay,
                    )
                    message = (
                        f"{self._label} rate limit encountered; retrying in {delay:.1f}s "
                        f"(attempt {rate_attempts + 1}/{self.retries + 1})"
                    )
                    rate_attempts += 1
                elif is_transient_error(exc):
                    if transient_attempts >= self.transient_retries:
                        raise
                    delay = compute_delay_seconds(
                        exc,
                        transient_attempts,
                        base_delay_seconds=self.base_delay,
                        max_delay_seconds=self.max_delay,
                    )
                    detail = " ".join(str(exc).split())[:120] or type(exc).__name__
                    message = (
                        f"{self._label} transient error ({detail}); retrying in {delay:.1f}s "
                        f"(retry {transient_attempts + 1}/{self.transient_retries})"
                    )
                    transient_attempts += 1
                else:
                    raise
                if on_retry:
                    on_retry(message)
                time.sleep(delay)
