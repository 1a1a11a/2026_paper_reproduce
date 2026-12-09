"""Regression tests for VMExecutor hardening.

Each test pins down a concrete failure observed in the executor before the fix:

* the per-run step budget could be reset (disconnect/reconnect) or raised by the
  model (``vm_connect(step_budget=1000)``), so ``--step-budget`` was not a cap;
* a ``timeout_seconds`` the model sent as ``null`` meant "wait forever", and a
  string value crashed *after* the process started, orphaning it;
* long output kept only its head, dropping the final results/tracebacks;
* local commands defaulted to the CLI's own directory (where ``.env`` lives),
  not the run's workspace, and ``~`` in ``cwd`` was never expanded;
* ``rm -rf ~`` / ``rm -rf $HOME`` passed the safety filter.
"""

from __future__ import annotations

import json
import os
import time
from unittest.mock import MagicMock

import pytest

import agent_core.tools.vm as vm_module
from agent_core.schema import VMContext
from agent_core.tools.vm import VMExecutor, _clamp_output


def _local(budget: int = 5, workdir: str | None = None) -> VMExecutor:
    ex = VMExecutor(VMContext(host="local", user="local", step_budget=budget), default_cwd=workdir)
    assert json.loads(ex.connect())["status"] == "connected"
    return ex


def _run(ex: VMExecutor, command: str, **kwargs) -> dict:
    return json.loads(ex.run_command(command, **kwargs))


# ---------------------------------------------------------------------------
# step budget is a per-run cap
# ---------------------------------------------------------------------------

def test_budget_survives_disconnect_and_reconnect():
    ex = _local(budget=2)
    assert _run(ex, "true")["exit_code"] == 0
    ex.disconnect()
    ex.connect()
    assert _run(ex, "true")["exit_code"] == 0
    # Two commands already ran in this run: reconnecting must not grant more.
    assert _run(ex, "true")["error"] == "step_budget_exceeded"


def test_model_cannot_raise_configured_budget():
    ex = VMExecutor(VMContext(host="local", user="local", step_budget=3))
    data = json.loads(ex.connect(step_budget=1000))
    assert data["step_budget"] == 3
    data = json.loads(ex.connect(host="local", user="me", step_budget=999))
    assert data["step_budget"] == 3


def test_model_may_lower_budget():
    ex = VMExecutor(VMContext(host="local", user="local", step_budget=10))
    assert json.loads(ex.connect(step_budget=4))["step_budget"] == 4


def test_step_numbers_are_cumulative_across_reconnects():
    ex = _local(budget=5)
    assert _run(ex, "true")["step_number"] == 1
    ex.disconnect()
    ex.connect()
    out = _run(ex, "true")
    assert out["step_number"] == 2
    assert out["budget_remaining"] == 3


def test_connect_reports_steps_used_and_remaining():
    ex = _local(budget=4)
    _run(ex, "true")
    data = json.loads(ex.connect())
    assert data["steps_used"] == 1
    assert data["budget_remaining"] == 3


def test_restore_steps_used_on_resume():
    ex = VMExecutor(VMContext(host="local", user="local", step_budget=3))
    ex.restore_steps_used(3)
    ex.connect()
    assert _run(ex, "true")["error"] == "step_budget_exceeded"


def test_ensure_remaining_steps_tops_up_only_when_needed():
    ex = _local(budget=3)
    for _ in range(3):
        _run(ex, "true")
    ex.ensure_remaining_steps(2)
    assert _run(ex, "true")["exit_code"] == 0
    assert _run(ex, "true")["exit_code"] == 0
    assert _run(ex, "true")["error"] == "step_budget_exceeded"

    roomy = _local(budget=10)
    roomy.ensure_remaining_steps(2)  # already has 10 left: no change
    assert json.loads(roomy.connect())["step_budget"] == 10


def test_close_resets_run_state():
    ex = _local(budget=1)
    _run(ex, "true")
    ex.close()
    assert ex.steps_used == 0


# ---------------------------------------------------------------------------
# timeouts
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    (None, 300), ("", 300), ("abc", 300), ("120", 120), (45.7, 45), ("90.5", 90),
    (0, 300), (-5, 300), (10 ** 9, vm_module._MAX_COMMAND_TIMEOUT_SECONDS), (True, 300),
])
def test_coerce_timeout(raw, expected):
    assert vm_module._coerce_timeout(raw) == expected


def test_null_timeout_uses_default_instead_of_waiting_forever(monkeypatch):
    ex = _local()
    seen = {}
    real_popen = vm_module.subprocess.Popen

    class _SpyPopen(real_popen):
        def communicate(self, input=None, timeout=None):
            seen.setdefault("timeout", timeout)
            return super().communicate(input=input, timeout=timeout)

    monkeypatch.setattr(vm_module.subprocess, "Popen", _SpyPopen)
    out = _run(ex, "echo hi", timeout_seconds=None)
    assert out["exit_code"] == 0
    assert seen["timeout"] == 300


def test_string_timeout_runs_command_instead_of_orphaning_it(tmp_path):
    ex = _local()
    marker = tmp_path / "ran"
    out = _run(ex, f"touch {marker}", timeout_seconds="30")
    assert out["exit_code"] == 0 and "error" not in out
    assert marker.exists()


def test_timeout_still_enforced_after_coercion():
    ex = _local()
    started = time.monotonic()
    out = _run(ex, "sleep 5", timeout_seconds="1")
    assert time.monotonic() - started < 4.5
    assert out["exit_code"] == -1
    assert "timed out" in out["stderr"]


# ---------------------------------------------------------------------------
# output clamping keeps the tail (results, tracebacks) as well as the head
# ---------------------------------------------------------------------------

def test_clamp_output_keeps_head_and_tail():
    text = "BANNER\n" + "\n".join(f"step {i}" for i in range(5000)) + "\nFINAL: speedup 2.34x"
    clamped = _clamp_output(text)
    assert clamped.startswith("BANNER")
    assert clamped.rstrip().endswith("FINAL: speedup 2.34x")
    assert "omitted" in clamped
    assert len(clamped) < vm_module._MAX_OUTPUT_CHARS + 200


def test_clamp_output_short_text_unchanged():
    assert _clamp_output("ok\n") == "ok\n"


def test_long_command_output_keeps_final_result_line():
    ex = _local()
    out = _run(ex, "seq 1 20000; echo 'RESULT throughput=987'")
    assert "RESULT throughput=987" in out["stdout"]


# ---------------------------------------------------------------------------
# working directory
# ---------------------------------------------------------------------------

def test_local_commands_default_to_the_run_workspace(tmp_path):
    workdir = tmp_path / "ws"
    ex = _local(workdir=str(workdir))
    out = _run(ex, "pwd")
    assert os.path.realpath(out["stdout"].strip()) == os.path.realpath(workdir)
    assert workdir.is_dir()  # created on demand


def test_relative_cwd_resolves_against_workspace(tmp_path):
    workdir = tmp_path / "ws"
    (workdir / "repo").mkdir(parents=True)
    ex = _local(workdir=str(workdir))
    out = _run(ex, "pwd", cwd="repo")
    assert os.path.realpath(out["stdout"].strip()) == os.path.realpath(workdir / "repo")


def test_tilde_cwd_is_expanded_locally(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    ex = _local()
    out = _run(ex, "pwd", cwd="~")
    assert out["exit_code"] == 0
    assert os.path.realpath(out["stdout"].strip()) == os.path.realpath(tmp_path)


def test_local_read_file_resolves_relative_to_workspace(tmp_path):
    workdir = tmp_path / "ws"
    (workdir / "repo").mkdir(parents=True)
    (workdir / "repo" / "results.json").write_text('{"speedup": 2.1}')
    ex = _local(workdir=str(workdir))
    data = json.loads(ex.read_file("repo/results.json"))
    assert data["content"] == '{"speedup": 2.1}'


def test_coerces_string_max_chars_in_read_file(tmp_path):
    target = tmp_path / "f.txt"
    target.write_text("abcdef")
    ex = _local()
    data = json.loads(ex.read_file(str(target), max_chars="3"))
    assert data["content"].startswith("abc") and "truncated" in data["content"]


def _ssh_executor(default_cwd=None):
    mock_ssh = MagicMock()
    stdout, stderr, channel = MagicMock(), MagicMock(), MagicMock()
    stdout.read.return_value = b"ok"
    stderr.read.return_value = b""
    channel.exit_status_ready.return_value = True
    channel.recv_exit_status.return_value = 0
    channel.recv_ready.return_value = False
    channel.recv_stderr_ready.return_value = False
    stdout.channel = channel
    mock_ssh.exec_command.return_value = (MagicMock(), stdout, stderr)
    ex = VMExecutor(default_cwd=default_cwd)
    ex._ssh = mock_ssh
    return ex, mock_ssh


def test_ssh_tilde_cwd_expands_to_home():
    ex, ssh = _ssh_executor()
    ex.run_command("ls", cwd="~/repro_workspace/repo")
    sent = ssh.exec_command.call_args[0][0]
    assert "'~/" not in sent  # a quoted tilde never expands
    assert '"$HOME"' in sent and "repro_workspace/repo" in sent


def test_ssh_commands_default_to_remote_workspace():
    ex, ssh = _ssh_executor(default_cwd="~/repro_workspace")
    ex.run_command("git clone https://github.com/o/r")
    sent = ssh.exec_command.call_args[0][0]
    assert sent.startswith("mkdir -p ")
    assert '"$HOME"/repro_workspace' in sent.replace("'", "")
    assert sent.endswith("git clone https://github.com/o/r")


def test_ssh_without_default_cwd_runs_bare_command():
    ex, ssh = _ssh_executor()
    ex.run_command("ls -la")
    assert ssh.exec_command.call_args[0][0] == "ls -la"


def test_sftp_paths_strip_tilde_and_resolve_relative():
    ex, _ = _ssh_executor(default_cwd="~/repro_workspace")
    assert ex._resolve_remote_path("~/data/x.csv") == "data/x.csv"
    assert ex._resolve_remote_path("repo/out.json") == "repro_workspace/repo/out.json"
    assert ex._resolve_remote_path("/abs/path") == "/abs/path"


# ---------------------------------------------------------------------------
# safety filter: deleting the home directory
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("command", [
    "rm -rf ~",
    "rm -rf ~/",
    "rm -rf ~/*",
    "rm -rf $HOME",
    'rm -rf "$HOME"',
    "rm -rf ${HOME}/",
    "cd /tmp && sudo rm -fr ~ ",
    "rm -rf ~//",
    "rm -rf ~/.*",
    'rm -rf "${HOME:?}"/*',
    "rm -rf ~/{*,.*}",
    "rm -rf ~/..",
    "rm -rf ~/../$USER",
])
def test_home_directory_deletion_is_blocked(command):
    ex = _local()
    out = _run(ex, command)
    assert "blocked by safety filter" in out["error"]


@pytest.mark.parametrize("command", [
    "rm -rf ~/repro_workspace/build",
    "rm -rf $HOME/repro_workspace/tmp",
    "rm -rf ./build",
    "echo ~",
    "rm -rf ~/.cache/torch",
    "rm -rf ${HOME}/work/tmp",
    "rm -rf $HOMEDIR",
])
def test_scoped_deletions_under_home_are_allowed(command):
    for pattern in vm_module._DANGEROUS_PATTERNS:
        assert not pattern.search(command), (command, pattern.pattern)
