"""VM execution tool — SSH-based or local subprocess command execution.

State (the SSH/SFTP connection, step budget, local-mode flag) lives on a
:class:`VMExecutor` instance owned by a :class:`~ae_agent.tools.session.ToolSession`,
so it has an explicit per-review lifetime and cannot leak into the next paper's
review. The pure helpers below (safety filter, timeout runner, proxy tunnel)
are stateless module functions.
"""

from __future__ import annotations

import json
import os
import posixpath
import re
import shlex
import socket
import subprocess
import time
from datetime import datetime, timezone
from typing import Optional

from agent_core.schema import VMContext

try:
    import paramiko
    _PARAMIKO_AVAILABLE = True
except ImportError:
    _PARAMIKO_AVAILABLE = False

# Patterns that should never be executed — guard against LLM hallucinations
_DANGEROUS_PATTERNS = [
    # rm whose target is the filesystem root ("/" or "/*"), any flag order
    re.compile(r"\brm\b[^|;&\n]*\s/(?:\s|\*|;|&|\||#|$)"),
    # rm whose target is the home directory itself or everything in it: "~", "~/",
    # "~//", "~/*", "~/.*", "~/{*,.*}", "~/..", "~/../$USER", "$HOME", "${HOME}",
    # "${HOME:?}"/*, quoted or not. Scoped paths under it
    # (~/repro_workspace/build) stay allowed.
    re.compile(
        r"\brm\b[^|;&\n]*\s[\"']?(?:~|\$HOME\b|\$\{HOME(?:[:?+=-][^}]*)?\})[\"']?"
        r"(?:/+[\"']?(?:\.\.?|\*|\.\*|\{[^}\s]*\}|\$\{?(?:USER|LOGNAME)\}?|\$\(whoami\))?[\"']?)*"
        r"(?=\s|;|&|\||#|$)"
    ),
    re.compile(r"\bmkfs\b"),                            # format filesystem
    re.compile(r"\bdd\s+[^|;&\n]*of=/dev/"),            # overwrite block device
    re.compile(r":\(\)\{.*\|.*\};:"),                   # fork bomb
    re.compile(r"\bchmod\s+-R\s+777\s+/\s*$"),          # chmod -R 777 /
    # pipe-to-shell (the \b after sh avoids matching e.g. "| shasum")
    re.compile(r"\bcurl\b[^|;&\n]*\|\s*(?:sudo\s+)?(?:ba|z|da)?sh\b"),
    re.compile(r"\bwget\b[^|;&\n]*\|\s*(?:sudo\s+)?(?:ba|z|da)?sh\b"),
    # shutdown words only in command position, not inside prose/echo arguments
    re.compile(r"(?:^|[;&|]\s*|\bsudo\s+)(?:shutdown|reboot|halt|poweroff)\b"),
]

# Env vars that must not leak into local-mode subprocesses: artifact code is
# untrusted and could exfiltrate reviewer credentials with a plain `env`.
_BLOCKED_ENV_PREFIXES = ("HOTCRP_", "ANTHROPIC_", "OPENAI_", "GEMINI_", "VM_", "CLAUDE_")
_BLOCKED_ENV_EXACT = {"GITHUB_TOKEN"}

# Reviewer-machine files the model must never read or upload: the same threat
# model as _sanitized_local_env — uploading ~/.ssh keys or the HotCRP config to
# the artifact VM (or reading them into the transcript) leaks credentials to
# untrusted artifact code.
_SENSITIVE_BASENAMES = {".env", ".netrc", "ae_config.toml", "credentials"}
_SENSITIVE_PATH_MARKERS = (
    "/.ssh/",
    "/.aws/",
    "/.config/gh/",
    "/.docker/config.json",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
)


def _is_sensitive_reviewer_path(path: str) -> bool:
    expanded = os.path.abspath(os.path.expanduser(str(path or ""))).lower()
    if os.path.basename(expanded) in _SENSITIVE_BASENAMES:
        return True
    if expanded.endswith(".pem"):
        return True
    return any(marker in expanded for marker in _SENSITIVE_PATH_MARKERS)

_SSH_POLL_INTERVAL_SECONDS = 0.1
_LOCAL_HOST_ALIASES = ("local", "localhost", "127.0.0.1")
_MAX_OUTPUT_CHARS = 6000
# Share of the output cap kept from the start of the output; the rest is the
# end, where results, summaries and tracebacks are printed.
_CLAMP_HEAD_CHARS = 2000
_DEFAULT_STEP_BUDGET = 50
_DEFAULT_COMMAND_TIMEOUT_SECONDS = 300
_MAX_COMMAND_TIMEOUT_SECONDS = 4 * 60 * 60


def _clamp_output(text: str) -> str:
    """Cap one command's captured output before it enters the transcript.

    Applied on every return path — a timed-out training run can emit hundreds
    of megabytes, which must never reach the model transcript or checkpoint.
    Both ends are kept: the head shows what started, and the tail holds the
    final metrics line or traceback that the verdict usually depends on.
    """
    if len(text) <= _MAX_OUTPUT_CHARS:
        return text
    head = text[:_CLAMP_HEAD_CHARS]
    tail = text[-(_MAX_OUTPUT_CHARS - _CLAMP_HEAD_CHARS):]
    omitted = len(text) - len(head) - len(tail)
    return f"{head}\n... ({omitted} chars omitted of {len(text)} total) ...\n{tail}"


def _coerce_positive_int(raw: object) -> Optional[int]:
    """Parse a model-supplied count (int, float or numeric string); None if unusable."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = int(float(str(raw).strip()))
    except (TypeError, ValueError, OverflowError):
        return None
    return value if value > 0 else None


def _coerce_timeout(raw: object) -> int:
    """Turn a model-supplied ``timeout_seconds`` into a bounded positive integer.

    Models send ``null``, strings and floats. ``None`` used to mean "wait
    forever", and a string only failed *after* the process had started (an
    orphaned, unbounded command). Anything unusable gets the default.
    """
    value = _coerce_positive_int(raw)
    if value is None:
        return _DEFAULT_COMMAND_TIMEOUT_SECONDS
    return min(value, _MAX_COMMAND_TIMEOUT_SECONDS)


def _home_relative(path: str) -> Optional[str]:
    """For "~", "~/x", "$HOME/x" or "${HOME}/x" return the part after home ("" or "x")."""
    for prefix in ("~", "$HOME", "${HOME}"):
        if path == prefix:
            return ""
        if path.startswith(prefix + "/"):
            return path[len(prefix) + 1:].lstrip("/")
    return None


def _remote_shell_path(path: str) -> str:
    """Quote a remote path for the shell while still expanding a leading "~".

    ``shlex.quote("~/repo")`` yields ``'~/repo'``, which the remote shell never
    expands, so ``cd`` fails. Only the home prefix is expanded (via ``$HOME``);
    no other variables are, so a path cannot smuggle a command or a secret in.
    """
    rest = _home_relative(path)
    if rest is None:
        return shlex.quote(path)
    return '"$HOME"' + (f"/{shlex.quote(rest)}" if rest else "")


def _sanitized_local_env() -> dict[str, str]:
    """Environment for local-mode subprocesses with reviewer secrets removed."""
    return {
        key: value
        for key, value in os.environ.items()
        if key not in _BLOCKED_ENV_EXACT and not key.startswith(_BLOCKED_ENV_PREFIXES)
    }


def _kill_process_group(proc: "subprocess.Popen") -> None:
    """Kill a timed-out local command's whole process group (fallback: the shell)."""
    import signal

    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _channel_flag(method: object) -> bool:
    """Safely read Paramiko channel readiness helpers."""
    if not callable(method):
        return False
    try:
        value = method()
    except Exception:
        return False
    return isinstance(value, bool) and value


def _drain_channel(
    channel: object, ready_attr: str, recv_attr: str, chunks: list[bytes]
) -> None:
    """Drain everything currently buffered on one channel stream.

    Draining fully each poll matters: one 4KB recv per 0.1s sleep caps
    throughput at ~40KB/s, so a chatty command fills paramiko's transport
    window, blocks remotely, and hits the timeout despite being healthy.
    """
    recv = getattr(channel, recv_attr, None)
    if not callable(recv):
        return
    while _channel_flag(getattr(channel, ready_attr, None)):
        try:
            chunk = recv(65536)
        except Exception:
            return
        if not chunk:
            return
        chunks.append(chunk)


def _run_ssh_command_with_timeout(
    client: "paramiko.SSHClient",
    command: str,
    *,
    timeout_seconds: int,
) -> tuple[str, str, int, bool]:
    """Run one SSH command and enforce a total wall-clock timeout."""
    _, stdout_ch, stderr_ch = client.exec_command(command, timeout=max(1, timeout_seconds))
    channel = stdout_ch.channel
    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []
    start = time.monotonic()

    while True:
        _drain_channel(channel, "recv_ready", "recv", stdout_chunks)
        _drain_channel(channel, "recv_stderr_ready", "recv_stderr", stderr_chunks)

        if _channel_flag(getattr(channel, "exit_status_ready", None)):
            break

        if getattr(channel, "closed", False) is True:
            # Re-check: the exit status arrives just before the close frame,
            # so a completed command must not be misread as a drop.
            if _channel_flag(getattr(channel, "exit_status_ready", None)):
                break
            # Dropped connection: report it as such instead of spinning for
            # the full timeout and mislabeling it "Command timed out".
            return (
                b"".join(stdout_chunks).decode("utf-8", errors="replace"),
                b"".join(stderr_chunks).decode("utf-8", errors="replace")
                + "\n[SSH connection closed before the command finished]",
                -1,
                False,
            )

        if time.monotonic() - start >= timeout_seconds:
            try:
                channel.close()
            except Exception:
                pass
            stdout_chunks.append(stdout_ch.read() or b"")
            stderr_chunks.append(stderr_ch.read() or b"")
            return (
                b"".join(stdout_chunks).decode("utf-8", errors="replace"),
                b"".join(stderr_chunks).decode("utf-8", errors="replace"),
                -1,
                True,
            )

        time.sleep(_SSH_POLL_INTERVAL_SECONDS)

    stdout_chunks.append(stdout_ch.read() or b"")
    stderr_chunks.append(stderr_ch.read() or b"")
    exit_code = channel.recv_exit_status()
    return (
        b"".join(stdout_chunks).decode("utf-8", errors="replace"),
        b"".join(stderr_chunks).decode("utf-8", errors="replace"),
        exit_code,
        False,
    )


def _make_proxy_socket(host: str, port: int) -> "Optional[socket.socket]":
    """Open a TCP CONNECT tunnel through an HTTP proxy (HTTP_PROXY / HTTPS_PROXY).

    Returns None when no proxy is configured or the CONNECT fails.
    """
    import base64
    from urllib.parse import unquote, urlsplit

    proxy_url = os.environ.get("HTTP_PROXY") or os.environ.get("HTTPS_PROXY") or ""
    if not proxy_url:
        return None

    parsed = urlsplit(proxy_url)
    if not parsed.hostname or not parsed.port:
        return None
    proxy_host, proxy_port = parsed.hostname, parsed.port

    # Percent-decode credentials (e.g. p%40ss → p@ss) before Basic auth.
    creds = None
    if parsed.username:
        creds = unquote(parsed.username)
        if parsed.password is not None:
            creds += ":" + unquote(parsed.password)

    sock = socket.create_connection((proxy_host, proxy_port), timeout=15)
    try:
        auth_header = ""
        if creds:
            auth_header = (
                f"Proxy-Authorization: Basic {base64.b64encode(creds.encode()).decode()}\r\n"
            )
        sock.sendall(
            f"CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n{auth_header}\r\n".encode()
        )
        resp = b""
        while b"\r\n\r\n" not in resp:
            chunk = sock.recv(4096)
            if not chunk:
                break
            resp += chunk
        if b"200" not in resp.split(b"\r\n")[0]:
            sock.close()
            return None
        return sock
    except Exception:
        sock.close()
        raise


class VMExecutor:
    """Owns one review's execution environment (SSH connection or local mode).

    The step budget is a per-run cap, not a per-connection one: commands are
    counted across disconnects and reconnects, and the budget configured for
    the run (``VMContext.step_budget``) cannot be raised by the model through
    ``vm_connect(step_budget=...)`` — only lowered.
    """

    def __init__(
        self,
        vm_context: Optional[VMContext] = None,
        *,
        default_cwd: Optional[str] = None,
    ) -> None:
        self._ssh: Optional["paramiko.SSHClient"] = None
        self._sftp: Optional["paramiko.SFTPClient"] = None
        # Commands run on the current connection, and on earlier connections of
        # this run; together they are the run's steps_used.
        self._step_count = 0
        self._steps_prior = 0
        self._step_budget = _DEFAULT_STEP_BUDGET
        self._local_mode = False
        # Where commands run when the model gives no cwd: the run's workspace
        # (local path in local mode, remote path such as ~/repro_workspace over SSH).
        self._default_cwd = str(default_cwd) if default_cwd else None
        self._default_vm_context: Optional[dict[str, object]] = None
        self._configured_budget: Optional[int] = None
        if vm_context is not None:
            self._default_vm_context = {
                "host": vm_context.host,
                "user": vm_context.user,
                "key_path": vm_context.key_path,
                "password": vm_context.password,
                "step_budget": vm_context.step_budget,
                "port": vm_context.port,
            }
            self._configured_budget = _coerce_positive_int(vm_context.step_budget)
        self._budget_cap: Optional[int] = self._configured_budget

    # -- run-scoped step accounting -----------------------------------------

    @property
    def steps_used(self) -> int:
        """Commands run so far in this run, across all connections."""
        return self._steps_prior + self._step_count

    @property
    def budget_remaining(self) -> int:
        return max(0, self._step_budget - self.steps_used)

    def restore_steps_used(self, steps_used: int) -> None:
        """Seed the run's command count (resume from a checkpoint)."""
        self._steps_prior = max(0, int(steps_used or 0))
        self._step_count = 0

    def ensure_remaining_steps(self, minimum: int) -> None:
        """Guarantee at least ``minimum`` more commands for this run.

        Used once, for the post-run integrity audit, so the auditor can inspect
        the workspace even when the main loop spent the whole budget.
        """
        needed = self.steps_used + max(0, int(minimum))
        if self._step_budget < needed:
            self._step_budget = needed
        if self._budget_cap is not None and self._budget_cap < needed:
            self._budget_cap = needed

    def _resolve_budget(self, requested: object) -> int:
        value = _coerce_positive_int(requested)
        if self._budget_cap is None:
            return value if value is not None else _DEFAULT_STEP_BUDGET
        return self._budget_cap if value is None else min(value, self._budget_cap)

    # -- teardown -----------------------------------------------------------

    def _release_connection(self) -> None:
        """Close the live connection but keep the run's step accounting."""
        if self._sftp is not None:
            try:
                self._sftp.close()
            except Exception:
                pass
        if self._ssh is not None:
            try:
                self._ssh.close()
            except Exception:
                pass
        self._ssh = None
        self._sftp = None
        self._local_mode = False
        self._steps_prior += self._step_count
        self._step_count = 0

    def close(self) -> None:
        """Tear down any open connection. Called when the ToolSession closes."""
        self._release_connection()
        self._steps_prior = 0
        self._step_count = 0
        self._budget_cap = self._configured_budget

    # -- helpers ------------------------------------------------------------

    def _require_ssh(self) -> "paramiko.SSHClient":
        if self._ssh is None:
            raise RuntimeError("VM not connected. Call vm_connect first.")
        return self._ssh

    def _require_sftp(self) -> "paramiko.SFTPClient":
        if self._sftp is None:
            self._sftp = self._require_ssh().open_sftp()
        return self._sftp

    def _local_workspace(self) -> Optional[str]:
        if not self._default_cwd:
            return None
        base = os.path.abspath(os.path.expanduser(self._default_cwd))
        os.makedirs(base, exist_ok=True)
        return base

    def _resolve_local_path(self, path: object) -> str:
        """Local-mode path: "~"/$HOME expanded, relative paths under the workspace."""
        text = str(path or "")
        rest = _home_relative(text)
        if rest is not None:
            return os.path.join(os.path.expanduser("~"), rest) if rest else os.path.expanduser("~")
        if not os.path.isabs(text):
            base = self._local_workspace()
            if base:
                return os.path.join(base, text) if text else base
        return text

    def _local_cwd(self, cwd: object) -> Optional[str]:
        if cwd is None or str(cwd).strip() == "":
            return self._local_workspace()
        return self._resolve_local_path(str(cwd).strip())

    def _ssh_command(self, command: str, cwd: object) -> str:
        """Prefix the command with a ``cd`` into cwd (or the remote workspace)."""
        if cwd is not None and str(cwd).strip():
            target = str(cwd).strip()
            if (
                self._default_cwd
                and not target.startswith("/")
                and _home_relative(target) is None
            ):
                target = posixpath.join(self._default_cwd, target)
            return f"cd {_remote_shell_path(target)} && {command}"
        if self._default_cwd:
            workspace = _remote_shell_path(self._default_cwd)
            return f"mkdir -p {workspace} && cd {workspace} && {command}"
        return command

    def _resolve_remote_path(self, path: object) -> str:
        """SFTP path: SFTP starts in the home directory and never expands "~"."""
        text = str(path or "")
        rest = _home_relative(text)
        if rest is not None:
            return rest or "."
        if text.startswith("/") or not self._default_cwd:
            return text
        base_rest = _home_relative(self._default_cwd)
        base = self._default_cwd if base_rest is None else (base_rest or ".")
        return text if base == "." else posixpath.join(base, text)

    # -- tool methods -------------------------------------------------------

    def connect(
        self,
        host: str = "",
        user: str = "",
        key_path: str = "",
        password: str = "",
        step_budget: Optional[int] = None,
        port: Optional[int] = None,
    ) -> str:
        """Open a connection to the artifact review execution environment.

        Special value host="local" runs all commands via subprocess on the
        current machine (no SSH). For remote hosts, supports SSH key auth
        (key_path) and password auth (password), tunneling through an HTTP proxy
        when HTTP_PROXY / HTTPS_PROXY is set.
        """
        connection_source = "explicit"
        if not host and not user and self._default_vm_context is not None:
            host = str(self._default_vm_context.get("host", ""))
            user = str(self._default_vm_context.get("user", ""))
            key_path = key_path or str(self._default_vm_context.get("key_path", ""))
            password = password or str(self._default_vm_context.get("password", ""))
            if port is None:
                port = int(self._default_vm_context.get("port", 22))
            connection_source = "configured"

        if not host or not user:
            return json.dumps(
                {"error": "VM host/user not provided and no configured review VM is available."}
            )

        # The run's configured budget is a cap: the model may lower it, never raise it.
        step_budget = self._resolve_budget(step_budget)
        port = _coerce_positive_int(port) or 22

        # Instance state (mode, budget, live connection) is only committed
        # once the new connection succeeds: a failed reconnect must leave the
        # previous working session — and its remaining step budget — intact.

        # ---- LOCAL MODE ----
        if host.lower() in _LOCAL_HOST_ALIASES:
            # Refuse to silently downgrade to local when a *remote* VM is the
            # configured target for this run. This is what masked the tilde bug:
            # SSH failed, the model called vm_connect(host="local"), and the
            # untrusted artifact ran on the reviewer's machine — defeating the
            # VM's isolation. An intentional local run sets the configured host
            # to "local" (via --vm-host local / no VM configured), which is
            # allowed below.
            configured_host = str((self._default_vm_context or {}).get("host", "")).lower()
            if configured_host and configured_host not in _LOCAL_HOST_ALIASES:
                return json.dumps(
                    {
                        "error": (
                            f"refusing to run locally: this run is configured to use remote VM "
                            f"'{configured_host}'. Call vm_connect() with no arguments to reach it, "
                            f"or report a blocker — do not fall back to the local machine."
                        ),
                        "connection_source": connection_source,
                    }
                )
            self._release_connection()  # tear down any previous SSH connection
            self._local_mode = True
            self._step_budget = step_budget
            info: dict[str, str] = {}
            for cmd, key in [
                ("uname -a", "uname"),
                ("df -h /", "disk"),
                ("free -h", "memory"),
                ("python3 --version 2>&1", "python"),
                ("docker --version 2>&1", "docker"),
            ]:
                try:
                    r = subprocess.run(
                        cmd, shell=True, capture_output=True, text=True,
                        errors="replace", timeout=10, env=_sanitized_local_env(),
                    )
                    info[key] = (r.stdout + r.stderr).strip()
                except Exception:
                    info[key] = "(unavailable)"
            try:
                workdir = self._local_workspace()
            except OSError:
                workdir = None
            return json.dumps(
                {
                    "status": "connected",
                    "mode": "local",
                    "connection_source": connection_source,
                    **self._budget_summary(),
                    **({"workdir": workdir} if workdir else {}),
                    "system_info": info,
                },
                indent=2,
            )

        # ---- REMOTE SSH MODE ----
        if not _PARAMIKO_AVAILABLE:
            return json.dumps({"error": "paramiko is not installed. Run: pip install paramiko"})

        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

        sock = _make_proxy_socket(host, port)
        connect_kwargs: dict = dict(
            hostname=host,
            port=port,
            username=user,
            timeout=20,
            allow_agent=False,
            look_for_keys=False,
        )
        if sock is not None:
            connect_kwargs["sock"] = sock
        if password:
            connect_kwargs["password"] = password
        elif key_path:
            # paramiko does NOT expand "~" or env vars in key_filename, so a
            # configured VM_KEY_PATH=~/.ssh/id_rsa fails with FileNotFoundError
            # ("No such file or directory: '~/.ssh/id_rsa'"). The connect then
            # errors and the agent silently falls back to local execution — the
            # run looks remote (the banner prints the configured host) but the
            # artifact actually runs on the reviewer's machine. Expand here.
            connect_kwargs["key_filename"] = os.path.expanduser(os.path.expandvars(key_path))

        try:
            client.connect(**connect_kwargs)
        except Exception as e:
            if sock is not None:
                try:
                    sock.close()
                except Exception:
                    pass
            # Close the half-open SSH client so it doesn't leak a socket/transport.
            try:
                client.close()
            except Exception:
                pass
            return json.dumps(
                {"error": f"SSH connection failed: {e}", "connection_source": connection_source}
            )

        self._release_connection()  # release any previous connection before adopting the new one
        self._ssh = client
        self._sftp = None
        self._local_mode = False
        self._step_budget = step_budget

        ssh_info: dict[str, str] = {}
        for cmd, key in [
            ("uname -a", "uname"),
            ("df -h /", "disk"),
            ("free -h", "memory"),
            ("python3 --version 2>&1", "python"),
            ("docker --version 2>&1", "docker"),
        ]:
            try:
                stdout_text, _, _, timed_out = _run_ssh_command_with_timeout(
                    client, cmd, timeout_seconds=10
                )
                ssh_info[key] = "(unavailable)" if timed_out else stdout_text.strip()
            except Exception:
                ssh_info[key] = "(unavailable)"

        return json.dumps(
            {
                "status": "connected",
                "mode": "ssh",
                "connection_source": connection_source,
                **self._budget_summary(),
                **({"workdir": self._default_cwd} if self._default_cwd else {}),
                "system_info": ssh_info,
            },
            indent=2,
        )

    def _budget_summary(self) -> dict[str, int]:
        return {
            "step_budget": self._step_budget,
            "steps_used": self.steps_used,
            "budget_remaining": self.budget_remaining,
        }

    def run_command(
        self,
        command: str,
        cwd: Optional[str] = None,
        timeout_seconds: object = _DEFAULT_COMMAND_TIMEOUT_SECONDS,
    ) -> str:
        """Execute a shell command on the execution environment (local or SSH)."""
        if not self._local_mode and self._ssh is None:
            return json.dumps({"error": "VM not connected. Call vm_connect first."})

        if not isinstance(command, str) or not command.strip():
            return json.dumps({"error": "command must be a non-empty shell command string"})

        if self.steps_used >= self._step_budget:
            return json.dumps(
                {
                    "error": "step_budget_exceeded",
                    "steps_used": self.steps_used,
                    "budget": self._step_budget,
                    "message": (
                        "No commands remain for this run. Stop running commands and write the "
                        "final report from the evidence you already have."
                    ),
                }
            )

        timeout_seconds = _coerce_timeout(timeout_seconds)

        for pattern in _DANGEROUS_PATTERNS:
            if pattern.search(command):
                return json.dumps(
                    {"error": f"Command blocked by safety filter: {command[:80]}"}
                )

        self._step_count += 1
        step_number = self.steps_used
        timestamp = datetime.now(tz=timezone.utc).isoformat()

        # ---- LOCAL MODE ----
        if self._local_mode:
            start = time.monotonic()
            try:
                run_cwd = self._local_cwd(cwd)
                # start_new_session puts the shell in its own process group so a
                # timeout can kill the whole tree (make -j, training runs, ...),
                # not just the top-level /bin/sh. It is POSIX-only — on Windows
                # it raises, so set it conditionally (the timeout kill already
                # falls back to proc.kill there).
                popen_kwargs: dict = dict(
                    shell=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    cwd=run_cwd,
                    env=_sanitized_local_env(),
                )
                if os.name == "posix":
                    popen_kwargs["start_new_session"] = True
                proc = subprocess.Popen(command, **popen_kwargs)
                timed_out = False
                try:
                    stdout_bytes, stderr_bytes = proc.communicate(timeout=timeout_seconds)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    _kill_process_group(proc)
                    try:
                        stdout_bytes, stderr_bytes = proc.communicate(timeout=5)
                    except subprocess.TimeoutExpired as drain_exc:
                        # A grandchild that escaped the process group can hold the
                        # pipes open indefinitely — take whatever was captured and
                        # release the pipes instead of hanging.
                        stdout_bytes = getattr(drain_exc, "stdout", None) or b""
                        stderr_bytes = getattr(drain_exc, "stderr", None) or b""
                        for pipe in (proc.stdout, proc.stderr):
                            try:
                                if pipe is not None:
                                    pipe.close()
                            except Exception:
                                pass
                stdout_data = (stdout_bytes or b"").decode("utf-8", errors="replace")
                stderr_data = (stderr_bytes or b"").decode("utf-8", errors="replace")
                exit_code = proc.returncode
            except Exception as e:
                duration = time.monotonic() - start
                return json.dumps(
                    {
                        "command": command,
                        "cwd": cwd,
                        "stdout": "",
                        "stderr": str(e),
                        "exit_code": -1,
                        "duration_seconds": round(duration, 3),
                        "timestamp": timestamp,
                        "success": False,
                        "step_number": step_number,
                        "budget_remaining": self.budget_remaining,
                        "error": str(e),
                    },
                    indent=2,
                )
            if timed_out:
                duration = time.monotonic() - start
                return json.dumps(
                    {
                        "command": command,
                        "cwd": cwd,
                        "stdout": _clamp_output(stdout_data),
                        "stderr": (
                            (_clamp_output(stderr_data) + "\n") if stderr_data else ""
                        ) + f"Command timed out after {timeout_seconds}s",
                        "exit_code": -1,
                        "duration_seconds": round(duration, 3),
                        "timestamp": timestamp,
                        "success": False,
                        "step_number": step_number,
                        "budget_remaining": self.budget_remaining,
                    },
                    indent=2,
                )
            duration = time.monotonic() - start

        # ---- SSH MODE ----
        else:
            full_command = self._ssh_command(command, cwd)
            start = time.monotonic()
            try:
                stdout_data, stderr_data, exit_code, timed_out = _run_ssh_command_with_timeout(
                    self._ssh,  # type: ignore[arg-type]
                    full_command,
                    timeout_seconds=timeout_seconds,
                )
            except Exception as e:
                duration = time.monotonic() - start
                return json.dumps(
                    {
                        "command": command,
                        "cwd": cwd,
                        "stdout": "",
                        "stderr": str(e),
                        "exit_code": -1,
                        "duration_seconds": round(duration, 3),
                        "timestamp": timestamp,
                        "success": False,
                        "step_number": step_number,
                        "budget_remaining": self.budget_remaining,
                        "error": str(e),
                    },
                    indent=2,
                )
            if timed_out:
                duration = time.monotonic() - start
                return json.dumps(
                    {
                        "command": command,
                        "cwd": cwd,
                        "stdout": _clamp_output(stdout_data),
                        "stderr": (
                            (_clamp_output(stderr_data) + "\n") if stderr_data else ""
                        ) + f"Command timed out after {timeout_seconds}s",
                        "exit_code": -1,
                        "duration_seconds": round(duration, 3),
                        "timestamp": timestamp,
                        "success": False,
                        "step_number": step_number,
                        "budget_remaining": self.budget_remaining,
                    },
                    indent=2,
                )
            duration = time.monotonic() - start

        success = exit_code == 0
        stdout_data = _clamp_output(stdout_data)
        stderr_data = _clamp_output(stderr_data)

        return json.dumps(
            {
                "command": command,
                "cwd": cwd,
                "stdout": stdout_data,
                "stderr": stderr_data,
                "exit_code": exit_code,
                "duration_seconds": round(duration, 3),
                "timestamp": timestamp,
                "success": success,
                "step_number": step_number,
                "budget_remaining": self.budget_remaining,
            },
            indent=2,
        )

    def upload_file(self, local_path: str, remote_path: str) -> str:
        """Upload a local file to the VM via SFTP (or copy, in local mode)."""
        if _is_sensitive_reviewer_path(local_path):
            return json.dumps(
                {"error": f"Upload blocked by safety filter (credential file): {local_path}"}
            )
        if self._local_mode:
            import shutil
            try:
                dest_path = self._resolve_local_path(remote_path)
                if _is_sensitive_reviewer_path(dest_path):
                    return json.dumps(
                        {"error": f"Upload blocked by safety filter (credential file): {remote_path}"}
                    )
                dest_dir = os.path.dirname(dest_path)
                if dest_dir:
                    os.makedirs(dest_dir, exist_ok=True)
                shutil.copy2(local_path, dest_path)
                size = os.path.getsize(dest_path)
                return json.dumps(
                    {
                        "status": "copied",
                        "local_path": local_path,
                        "remote_path": remote_path,
                        "size_bytes": size,
                    }
                )
            except Exception as e:
                return json.dumps({"error": str(e)})

        if not _PARAMIKO_AVAILABLE:
            return json.dumps({"error": "paramiko not installed"})
        try:
            sftp = self._require_sftp()
            target = self._resolve_remote_path(remote_path)
            sftp.put(local_path, target)
            stat = sftp.stat(target)
            return json.dumps(
                {
                    "status": "uploaded",
                    "local_path": local_path,
                    "remote_path": remote_path,
                    "size_bytes": stat.st_size,
                }
            )
        except Exception as e:
            return json.dumps(
                {"error": str(e), "local_path": local_path, "remote_path": remote_path}
            )

    def read_file(self, remote_path: str, max_chars: object = 8000) -> str:
        """Read a file on the execution environment. Always returns a JSON string."""
        max_chars = _coerce_positive_int(max_chars) or 8000
        if self._local_mode:
            # In local mode "remote" paths are reviewer-machine paths: reading
            # a credential file would put it straight into the transcript.
            local_path = self._resolve_local_path(remote_path)
            if _is_sensitive_reviewer_path(remote_path) or _is_sensitive_reviewer_path(local_path):
                return json.dumps(
                    {"error": f"Read blocked by safety filter (credential file): {remote_path}"}
                )
            try:
                # Read only a little past the limit — the content is truncated to
                # max_chars anyway, so a huge log/dataset can't OOM us.
                with open(local_path, "r", errors="replace") as f:
                    content = f.read(max_chars + 1)
                if len(content) > max_chars:
                    content = content[:max_chars] + f"\n... (truncated at {max_chars} chars)"
                return json.dumps({"content": content, "remote_path": remote_path})
            except Exception as e:
                return json.dumps({"error": str(e), "remote_path": remote_path})

        if not _PARAMIKO_AVAILABLE:
            return json.dumps({"error": "paramiko not installed"})
        try:
            sftp = self._require_sftp()
            with sftp.open(self._resolve_remote_path(remote_path), "r") as f:
                # Bound the bytes pulled over the network. max_chars*4 covers the
                # worst-case 4-byte UTF-8, so we never under-read below max_chars.
                content = f.read(max_chars * 4).decode("utf-8", errors="replace")
            if len(content) > max_chars:
                content = content[:max_chars] + f"\n... (truncated at {max_chars} chars)"
            return json.dumps({"content": content, "remote_path": remote_path})
        except Exception as e:
            return json.dumps({"error": str(e), "remote_path": remote_path})

    def disconnect(self) -> str:
        """Close the connection (SSH) or reset local mode state."""
        steps_used = self.steps_used

        if self._local_mode:
            self._release_connection()
            return json.dumps(
                {
                    "status": "disconnected",
                    "mode": "local",
                    "total_steps_used": steps_used,
                    "budget_remaining": self.budget_remaining,
                }
            )

        if not _PARAMIKO_AVAILABLE:
            return json.dumps({"error": "paramiko not installed"})

        try:
            if self._sftp:
                self._sftp.close()
        except Exception:
            pass
        try:
            if self._ssh:
                self._ssh.close()
        except Exception:
            pass

        self._ssh = None
        self._sftp = None
        self._release_connection()

        return json.dumps(
            {
                "status": "disconnected",
                "mode": "ssh",
                "total_steps_used": steps_used,
                "budget_remaining": self.budget_remaining,
            }
        )
