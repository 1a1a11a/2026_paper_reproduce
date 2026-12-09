"""End-to-end run against a real local artifact: real tool session, scripted model.

Every other agent test mocks the tool session. This one drives ReproAgent through
the real ReproToolSession / VMExecutor in local mode, so the pieces that only
fail in combination are exercised together: commands default to the workspace,
relative paths resolve there, stderr and file reads reach the adjudicator, the
step budget and step numbers carry across a reconnect, review sub-agents'
commands land in the execution log, and the checkpoint is cleared at the end.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import threading

import pytest

from agent_core.llm.transcript import LLMResponse, ToolCall
from agent_core.schema import VMContext
from paper_agent.agent import ReproAgent
from paper_agent.report import format_markdown
from tests.pdf_fixture import write_sample_paper

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")

_BENCH = '''\
import json, os, sys
os.makedirs("results", exist_ok=True)
with open("results/metrics.json", "w") as f:
    json.dump({"speedup": 2.07}, f)
print("loading model...")
print("INFO speedup 2.1x over baseline", file=sys.stderr)
'''

CLAIM = "FastMatMul is 2.1x faster than the baseline kernel"

_AUDIT = "evaluation-integrity auditor"
_VERIFY = "reproduction adjudicator"
_CRITIC = "reproducibility-report reviewer"


def _make_artifact(path) -> None:
    path.mkdir()
    (path / "bench.py").write_text(_BENCH)
    (path / "README.md").write_text("Run `python bench.py`.\n")
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"}
    for cmd in (["git", "init", "-q"], ["git", "add", "."], ["git", "commit", "-qm", "artifact"]):
        subprocess.run(cmd, cwd=path, env=env, check=True, capture_output=True)


def _tool(call_id, name, args, text=""):
    return LLMResponse(text=text, tool_calls=[ToolCall(id=call_id, name=name, arguments=args)],
                       stop_reason="tool_calls")


def _text(text):
    return LLMResponse(text=text, tool_calls=[], stop_reason="complete")


class ArtifactBackend:
    """Main loop: a scripted session. Sub-agents: routed by their system prompt."""

    name = "fake"
    model = "fake-model"

    def __init__(self, main):
        self._main = list(main)
        self._lock = threading.Lock()
        self.prompts: dict[str, list[str]] = {}

    def generate(self, *, system, transcript, tools, max_tokens, on_retry=None):
        user = transcript[0].text if transcript else ""
        turns = sum(1 for t in transcript if t.role == "assistant")
        with self._lock:
            for key, marker in (("audit", _AUDIT), ("verify", _VERIFY), ("critic", _CRITIC)):
                if marker in system and turns == 0:
                    self.prompts.setdefault(key, []).append(user)
            if _AUDIT in system:
                # Like a real model told the run may have disconnected: reconnect, grep, report.
                if turns == 0:
                    return _tool("a1", "vm_connect", {})
                if turns == 1:
                    return _tool("a2", "vm_run_command", {"command": "grep -rn speedup artifact"})
                return _text('<integrity>{"concerns": [], "overall_assessment": "bench.py '
                             'recomputes the metric.", "scope_note": "grep only"}</integrity>')
            if _VERIFY in system:
                return _text('<verdict>{"status": "reproduced", "confidence": "high", '
                             '"evidence": ["2.07x measured"]}</verdict>')
            if _CRITIC in system:
                return _text('<critique>{"concerns": [], "overstated": false}</critique>')
            if "specialist" in system:
                return _text("no structured output")
            return self._main.pop(0)


def _main_script(source_repo):
    report = {
        "overall_verdict": "reproducible",
        "confidence": "medium",
        "summary": "Cloned the artifact and ran bench.py; it measured 2.07x against the claimed 2.1x.",
        "repository": {"url": str(source_repo), "cloned": True},
        "claim_verdicts": [{"claim": CLAIM, "status": "reproduced",
                            "evidence": ["bench.py: speedup 2.1x; metrics.json: 2.07"]}],
        "reproduction_steps": ["git clone", "python bench.py"],
    }
    python = shlex.quote(sys.executable)
    return [
        _tool("m1", "vm_connect", {}),
        _tool("m2", "vm_run_command", {"command": f"git clone -q {shlex.quote(str(source_repo))} artifact"}),
        _tool("m3", "vm_run_command", {"command": f"cd artifact && {python} bench.py"}),
        _tool("m4", "vm_read_file", {"remote_path": "artifact/results/metrics.json"}),
        # The report arrives alongside the closing disconnect, then a short sign-off.
        _tool("m5", "vm_disconnect", {}, text=f"<repro_report>{json.dumps(report)}</repro_report>"),
        _text("Done."),
    ]


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    source = tmp_path / "upstream" / "fastmatmul"
    source.parent.mkdir()
    _make_artifact(source)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    # A command that ignored the workspace would land in the process cwd.
    monkeypatch.chdir(elsewhere)
    backend = ArtifactBackend(_main_script(source))
    checkpoint = tmp_path / "run.checkpoint.json"
    report = ReproAgent(backend, max_iterations=20).run(
        mode="reproduce_deep",
        pdf_path=write_sample_paper(str(tmp_path / "paper.pdf")),
        pdf_source="paper.pdf",
        paper_title="FastMatMul",
        workdir=str(workspace),
        vm_context=VMContext(host="local", user="local", step_budget=10),
        step_budget=10,
        checkpoint_path=str(checkpoint),
    )
    return {"report": report, "backend": backend, "workspace": workspace,
            "elsewhere": elsewhere, "checkpoint": checkpoint}


def test_commands_run_in_the_workspace(scenario):
    assert (scenario["workspace"] / "artifact" / "results" / "metrics.json").exists()
    assert list(scenario["elsewhere"].iterdir()) == []


def test_adjudicator_sees_stderr_and_file_evidence(scenario):
    prompt = scenario["backend"].prompts["verify"][0]
    assert CLAIM in prompt
    assert "2.1x over baseline" in prompt  # printed to stderr
    assert "2.07" in prompt  # read back with vm_read_file


def test_auditor_reconnects_and_its_command_is_logged(scenario):
    report = scenario["report"]
    log = report.execution_log
    assert [entry.command.split()[0] for entry in log] == ["git", "cd", "grep"]
    audit = log[-1]
    assert audit.source == "audit_integrity" and audit.success
    assert "speedup" in audit.stdout
    # Step numbers continue across the auditor's reconnect.
    assert [entry.step_number for entry in log] == [1, 2, 3]
    assert "recomputes" in report.integrity_assessment
    assert "integrity auditor" in format_markdown(report)


def test_report_and_checkpoint(scenario):
    report = scenario["report"]
    assert report.overall_verdict == "reproducible"
    assert [v.status for v in report.claim_verdicts] == ["reproduced"]
    assert not scenario["checkpoint"].exists()
