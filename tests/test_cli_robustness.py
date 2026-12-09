"""Regression tests for the CLI's input handling and the dashboard's request guard."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

import repro_cli
from agent_core.llm.transcript import LLMResponse, ToolCall
from paper_agent.agent import ReproAgent
from repro_cli import cli
from tests.pdf_fixture import make_pdf_bytes, write_sample_paper

VALID = {"overall_verdict": "partially_reproducible", "confidence": "medium",
         "summary": "Built the artifact; one of two claims matched."}


class _Scripted:
    name = "fake"
    model = "fake-model"

    def __init__(self, script):
        self._script = list(script)

    def generate(self, **kwargs):
        return self._script.pop(0)


def _text(text):
    return LLMResponse(text=text, tool_calls=[], stop_reason="complete")


def _capture_run(monkeypatch):
    """Patch the agent so the CLI's arguments to ReproAgent.run are captured."""
    captured: dict = {}

    class _Agent:
        action_logger = None

        def run(self, **kwargs):
            captured.update(kwargs)
            raise RuntimeError("STOP_AFTER_CAPTURE")

    monkeypatch.setattr(repro_cli, "_build_agent", lambda max_iterations: _Agent())
    return captured


@pytest.fixture(autouse=True)
def _isolated_config(monkeypatch, tmp_path):
    # Keep the developer's .env / ae_config.toml out of these tests.
    for var in ("VM_HOST", "VM_USER", "VM_KEY_PATH", "VM_PASSWORD", "VM_PORT", "VM_STEP_BUDGET"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)


def _invoke(tmp_path, *extra):
    pdf = write_sample_paper(str(tmp_path / "paper.pdf"))
    return CliRunner().invoke(cli, ["run", "--pdf", pdf, "--no-pdf-report",
                                    "-o", str(tmp_path / "r.md"), *extra])


def test_step_budget_defaults_to_60(monkeypatch, tmp_path):
    captured = _capture_run(monkeypatch)
    _invoke(tmp_path)
    assert captured["step_budget"] == 60
    assert captured["vm_context"].step_budget == 60


def test_step_budget_falls_back_to_configured_vm_step_budget(monkeypatch, tmp_path):
    monkeypatch.setenv("VM_STEP_BUDGET", "7")
    captured = _capture_run(monkeypatch)
    _invoke(tmp_path)
    assert captured["step_budget"] == 7
    assert captured["vm_context"].step_budget == 7


def test_step_budget_flag_wins_over_config(monkeypatch, tmp_path):
    monkeypatch.setenv("VM_STEP_BUDGET", "7")
    captured = _capture_run(monkeypatch)
    _invoke(tmp_path, "--step-budget", "25")
    assert captured["step_budget"] == 25


@pytest.mark.parametrize("flag", ["--max-iterations", "--step-budget"])
def test_non_positive_budgets_are_rejected(monkeypatch, tmp_path, flag):
    _capture_run(monkeypatch)
    result = _invoke(tmp_path, flag, "0")
    assert result.exit_code != 0
    assert "STOP_AFTER_CAPTURE" not in str(result.exception or "")


def test_local_run_uses_local_workdir(monkeypatch, tmp_path):
    captured = _capture_run(monkeypatch)
    _invoke(tmp_path, "--workdir", str(tmp_path / "ws"))
    assert captured["workdir"] == str((tmp_path / "ws").resolve())


def test_ssh_run_uses_remote_workdir(monkeypatch, tmp_path):
    captured = _capture_run(monkeypatch)
    probe = MagicMock()
    probe.connect.return_value = json.dumps({"status": "connected", "mode": "ssh"})
    with patch("agent_core.tools.vm.VMExecutor", return_value=probe):
        _invoke(tmp_path, "--vm-host", "gpu.example.edu", "--vm-user", "x")
    # The local workspace path means nothing on the remote machine.
    assert captured["workdir"] == "~/repro_workspace"


def test_ssh_remote_workdir_flag(monkeypatch, tmp_path):
    captured = _capture_run(monkeypatch)
    probe = MagicMock()
    probe.connect.return_value = json.dumps({"status": "connected", "mode": "ssh"})
    with patch("agent_core.tools.vm.VMExecutor", return_value=probe):
        _invoke(tmp_path, "--vm-host", "gpu.example.edu", "--vm-user", "x",
                "--remote-workdir", "/scratch/me/ws")
    assert captured["workdir"] == "/scratch/me/ws"


@pytest.mark.parametrize("url, expected", [
    ("https://arxiv.org/abs/2401.01234", "https://arxiv.org/pdf/2401.01234"),
    ("https://arxiv.org/abs/2401.01234v2", "https://arxiv.org/pdf/2401.01234v2"),
    ("http://www.arxiv.org/abs/cs/0101001", "http://www.arxiv.org/pdf/cs/0101001"),
    ("https://arxiv.org/pdf/2401.01234.pdf", "https://arxiv.org/pdf/2401.01234.pdf"),
    ("https://openreview.net/pdf?id=abc", "https://openreview.net/pdf?id=abc"),
])
def test_arxiv_abs_urls_are_rewritten(url, expected):
    assert repro_cli._normalize_pdf_url(url) == expected


class _FakeStream:
    def __init__(self, body: bytes):
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        return None

    def iter_bytes(self):
        yield self._body


def test_downloaded_html_is_rejected_with_clear_error(monkeypatch, tmp_path):
    monkeypatch.setattr(repro_cli.httpx, "stream",
                        lambda *a, **k: _FakeStream(b"<!doctype html><html>Sign in</html>"))
    result = CliRunner().invoke(cli, ["run", "--pdf", "https://example.com/paper",
                                      "--workdir", str(tmp_path / "ws")])
    assert result.exit_code != 0
    assert "not a PDF" in result.output


def test_downloaded_pdf_is_accepted(monkeypatch, tmp_path):
    captured = _capture_run(monkeypatch)
    pdf_bytes = make_pdf_bytes(["A Paper Title For Testing", "Abstract", "We do things."])
    monkeypatch.setattr(repro_cli.httpx, "stream", lambda *a, **k: _FakeStream(pdf_bytes))
    CliRunner().invoke(cli, ["run", "--pdf", "https://arxiv.org/abs/2401.01234", "--no-pdf-report",
                             "--workdir", str(tmp_path / "ws"), "-o", str(tmp_path / "r.md")])
    assert captured["pdf_source"] == "https://arxiv.org/abs/2401.01234"


def test_cli_writes_reports_end_to_end(monkeypatch, tmp_path):
    def build(max_iterations):
        agent = ReproAgent(_Scripted([_text(f"<repro_report>{json.dumps(VALID)}</repro_report>")]),
                           max_iterations=max_iterations)
        agent.enable_subagents = False
        return agent

    monkeypatch.setattr(repro_cli, "_build_agent", build)
    result = _invoke(tmp_path, "--vm-host", "local", "--workdir", str(tmp_path / "ws"))
    assert result.exit_code == 0, result.output
    md = (tmp_path / "r.md").read_text()
    data = json.loads((tmp_path / "r.json").read_text())
    assert "Partially Reproducible" in md
    assert data["overall_verdict"] == "partially_reproducible"
    assert not (tmp_path / "r.checkpoint.json").exists()


def test_cli_writes_fallback_report_when_agent_never_reports(monkeypatch, tmp_path):
    def build(max_iterations):
        call = ToolCall(id="c1", name="read_local_pdf", arguments={"section_hint": "abstract"})
        script = [LLMResponse(text="", tool_calls=[call], stop_reason="tool_calls")]
        script += [_text("still reading")] * 2
        agent = ReproAgent(_Scripted(script), max_iterations=1)
        agent.enable_subagents = False
        return agent

    monkeypatch.setattr(repro_cli, "_build_agent", build)
    result = _invoke(tmp_path, "--vm-host", "local", "--workdir", str(tmp_path / "ws"))
    assert result.exit_code == 0, result.output
    data = json.loads((tmp_path / "r.json").read_text())
    assert data["overall_verdict"] == "inconclusive"
    # The closing hint, not just the agent's own log line, tells the user how to retry.
    output = " ".join(result.output.split())
    assert "Re-run the same command with --resume" in output
    assert (tmp_path / "r.checkpoint.json").exists()


# ---------------------------------------------------------------------------
# dashboard: only same-origin JSON POSTs may launch runs
# ---------------------------------------------------------------------------

def _headers(**kw):
    base = {"Host": "127.0.0.1:8765", "Content-Type": "application/json"}
    base.update({k.replace("_", "-"): v for k, v in kw.items()})
    return {k: v for k, v in base.items() if v is not None}


def test_dashboard_accepts_its_own_json_posts():
    import dashboard

    assert dashboard.trusted_post(_headers())
    assert dashboard.trusted_post(_headers(Origin="http://127.0.0.1:8765"))
    assert dashboard.trusted_post(_headers(Host="localhost:9000", Origin="http://localhost:9000"))
    assert dashboard.trusted_post(_headers(**{"Content_Type": "application/json; charset=utf-8"}))


@pytest.mark.parametrize("headers", [
    _headers(**{"Content_Type": "text/plain;charset=UTF-8"}),  # CORS "simple" cross-site POST
    _headers(**{"Content_Type": None}),
    _headers(Origin="https://evil.example"),
    _headers(Origin="null"),
    _headers(Host="evil.example:8765"),  # DNS rebinding
])
def test_dashboard_rejects_cross_site_posts(headers):
    import dashboard

    assert not dashboard.trusted_post(headers)


def test_dashboard_report_format_is_whitelisted():
    import dashboard

    assert dashboard.report_path({"out": "/tmp/x/run.md"}, "json").name == "run.json"
    assert dashboard.report_path({"out": "/tmp/x/run.md"}, "checkpoint.json") is None
    assert dashboard.report_path({"out": "/tmp/x/run.md"}, "../../etc/passwd") is None


@pytest.mark.parametrize("params, error", [
    ({"pdf": "", "mode": "reproduce"}, "no PDF"),
    ({"pdf": 12, "mode": "nonsense"}, "unknown mode"),
    ({"pdf": "p.pdf", "step_budget": "x"}, "integers"),
    ({"pdf": "p.pdf", "step_budget": 0}, "at least 1"),
    ({"pdf": "p.pdf", "max_iterations": -3}, "at least 1"),
])
def test_dashboard_rejects_bad_run_requests_before_launching(monkeypatch, params, error):
    import dashboard

    launched = []
    monkeypatch.setattr(dashboard.subprocess, "Popen", lambda *a, **k: launched.append(a))
    result = dashboard.start_run(params)
    assert error in result.get("error", "")
    assert not launched
