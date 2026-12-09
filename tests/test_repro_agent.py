"""Tests for the ReproAgent loop using a scripted fake backend."""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import paper_agent.agent as agent_module
from paper_agent.agent import ReproAgent, _configured_request_interval, _redact
from paper_agent.schema import ReproReport
from agent_core.llm.transcript import LLMResponse, ToolCall

VALID_PAYLOAD = {
    "paper": {"title": "FastMatMul", "authors": ["Jane"]},
    "repository": {"url": "https://github.com/example/fastmatmul", "found_via": "stated in paper",
                   "cloned": True, "commit": "abc123", "license_spdx": "MIT"},
    "paper_claims": ["2.5x speedup"],
    "evaluation_plan": [{"step": "run benchmark", "status": "completed", "detail": "40ms vs 100ms"}],
    "claim_verdicts": [{"claim": "2.5x speedup", "status": "reproduced", "confidence": "high",
                        "evidence": ["2.4x measured"], "notes": ""}],
    "reproduction_steps": ["git clone ...", "python run_benchmark.py"],
    "environment": {"os": "Linux", "python": "3.11"},
    "overall_verdict": "reproducible",
    "confidence": "high",
    "summary": "Reproduced the main speedup claim within tolerance.",
    "blockers": [],
    "recommendations": ["Pin versions."],
}
VALID_TEXT = f"<repro_report>{json.dumps(VALID_PAYLOAD)}</repro_report>"
MALFORMED_TEXT = '<repro_report>{"overall_verdict": "reproducible" "summary": "x"}</repro_report>'


class FakeBackend:
    name = "fake"

    def __init__(self, responses, model="fake-model"):
        self.model = model
        self._responses = list(responses)
        self.calls: list[dict] = []

    def generate(self, *, system, transcript, tools, max_tokens, on_retry=None):
        self.calls.append({"tools": list(tools), "turns": len(transcript), "system": system})
        return self._responses.pop(0)


def _text(text, stop="complete"):
    return LLMResponse(text=text, tool_calls=[], stop_reason=stop)


def _tool(call_id, name, args, stop="tool_calls"):
    return LLMResponse(
        text="", tool_calls=[ToolCall(id=call_id, name=name, arguments=args)], stop_reason=stop
    )


def _run(agent, dispatch_returns=None, mode="reproduce"):
    # These tests script only the MAIN loop's responses, so turn off the
    # sub-agent prep phase (it has dedicated tests below).
    agent.enable_subagents = False
    session = MagicMock()
    session.dispatch.side_effect = (
        (lambda name, inp: dispatch_returns) if isinstance(dispatch_returns, str)
        else (dispatch_returns or (lambda name, inp: '{"ok": true}'))
    )
    with patch.object(agent_module, "ReproToolSession", return_value=session):
        report = agent.run(
            mode=mode,
            pdf_path="/tmp/paper.pdf",
            pdf_source="paper.pdf",
            paper_title="FastMatMul",
            workdir="/tmp/workspace",
            step_budget=30,
        )
    return report, session


def test_run_happy_path():
    backend = FakeBackend([_text(VALID_TEXT)])
    report, session = _run(ReproAgent(backend))
    assert isinstance(report, ReproReport)
    assert report.overall_verdict == "reproducible"
    assert report.repository.url == "https://github.com/example/fastmatmul"
    assert report.claim_verdicts[0].status == "reproduced"
    session.close.assert_called_once()  # session always torn down


def test_mode_selects_system_prompt():
    shallow = FakeBackend([_text(VALID_TEXT)])
    _run(ReproAgent(shallow), mode="reproduce")
    sys_shallow = shallow.calls[0]["system"]
    assert "follow the repository's own instructions" in sys_shallow

    deep = FakeBackend([_text(VALID_TEXT)])
    _run(ReproAgent(deep), mode="reproduce_deep")
    sys_deep = deep.calls[0]["system"]
    assert "DEEP mode" in sys_deep
    assert "evaluation plan" in sys_deep.lower()
    # The deep-only framing must not leak into the standard mode.
    assert "DEEP mode" not in sys_shallow

    # In BOTH modes, step 1 must be about finding the repository — by reading the
    # paper (the link is usually printed there) with a web-search fallback.
    for system in (sys_shallow, sys_deep):
        assert "### 1." in system
        step1 = system.split("### 1.", 1)[1].split("### 2.", 1)[0].lower()
        assert "repositor" in step1  # step 1 is about the repo
        assert "read_local_pdf" in step1 or "read the paper" in step1  # via reading the paper
        assert "search_github_repositories" in step1 or "web_search" in step1  # search fallback


def test_tool_use_then_complete_records_trace():
    backend = FakeBackend([
        _tool("c1", "web_search", {"query": "fastmatmul github"}),
        _text(VALID_TEXT),
    ])
    report, session = _run(ReproAgent(backend), dispatch_returns='{"results": []}')
    assert len(report.tool_trace) == 1
    assert report.tool_trace[0]["tool"] == "web_search"
    session.dispatch.assert_called_once_with("web_search", {"query": "fastmatmul github"})


def test_tool_calls_answered_even_when_truncated():
    backend = FakeBackend([
        _tool("c1", "read_local_pdf", {"section_hint": "abstract"}, stop="truncated"),
        _text(VALID_TEXT),
    ])
    report, session = _run(ReproAgent(backend), dispatch_returns='{"ok": 1}')
    assert isinstance(report, ReproReport)
    session.dispatch.assert_called_once()


def test_stops_on_truncation_without_tool_calls():
    backend = FakeBackend([_text(VALID_TEXT, stop="truncated")])
    report, _ = _run(ReproAgent(backend))
    assert isinstance(report, ReproReport)
    assert len(backend.calls) == 1  # did not re-loop


def test_repairs_malformed_json():
    backend = FakeBackend([_text(MALFORMED_TEXT), _text(VALID_TEXT)])
    report, _ = _run(ReproAgent(backend))
    assert isinstance(report, ReproReport)
    assert report.summary.startswith("Reproduced")


def test_redact_hides_quoted_secrets_with_spaces():
    # Quoted values with spaces must be fully redacted, not just up to the space.
    out = _redact('export API_KEY="secret with spaces" && run')
    assert "[redacted]" in out and "secret" not in out and "spaces" not in out
    out = _redact("deploy --password 'my pass phrase'")
    assert "[redacted]" in out and "phrase" not in out
    # Unquoted assignment still redacted; ordinary commands untouched.
    assert _redact("MY_TOKEN=abc123 make") .startswith("MY_TOKEN=[redacted]")
    assert _redact("echo hello world") == "echo hello world"


def test_wrap_up_margin_scales_with_iteration_cap():
    # Default cap keeps the full fixed margin.
    assert ReproAgent(FakeBackend([]), max_iterations=200).wrap_up_at == 160
    # A small user-set cap must not wrap up almost immediately.
    assert ReproAgent(FakeBackend([]), max_iterations=45).wrap_up_at == 34
    assert ReproAgent(FakeBackend([]), max_iterations=8).wrap_up_at == 6


def _tagged(tag, obj):
    return _text(f"<{tag}>{json.dumps(obj)}</{tag}>")


def _run_with_subagents(backend, mode):
    session = MagicMock()
    session.dispatch.side_effect = lambda name, inp: '{"ok": true}'
    agent = ReproAgent(backend)  # sub-agents enabled (default)
    with patch.object(agent_module, "ReproToolSession", return_value=session):
        return agent.run(
            mode=mode, pdf_path="/tmp/p.pdf", pdf_source="p.pdf",
            paper_title="X", workdir="/w", step_budget=10,
        )


_SUMMARY = _tagged("paper_summary", {
    "title": "FastMatMul", "authors": ["Jane"], "problem": "P", "approach": "A",
    "key_results": ["2.5x speedup"], "artifact_scope": "S",
})
_REPO = _tagged("repository", {
    "url": "https://github.com/example/fastmatmul", "found_via": "stated in paper",
    "license_spdx": "MIT", "confidence": "high", "evidence": ["matches"],
})
_CLAIMS = _tagged("claims", {"claims": ["claim A", "claim B"]})
_ENV = _tagged("environment", {
    "install_steps": ["pip install -r requirements.txt"], "run_command": "python run.py",
    "quick_test": "pytest -q", "hardware": "1 GPU", "key_scripts": ["bench.py"], "notes": "",
})
_VERDICT = _tagged("verdict", {
    "status": "reproduced", "confidence": "high", "evidence": ["measured 2.4x"], "notes": "within tolerance",
})
_CRITIQUE = _tagged("critique", {"concerns": ["The license was never checked."], "overstated": False})
_INTEGRITY = _tagged("integrity", {
    "concerns": [], "overall_assessment": "Artifact looks straight.", "scope_note": "static-only",
})

# Distinctive markers in each sub-agent's system prompt, used to route responses.
_SUMMARIZE_MARKER = "paper-summarization specialist"
_REPO_MARKER = "repository-discovery specialist"
_CLAIMS_MARKER = "claims-extraction specialist"
_ENV_MARKER = "artifact-environment specialist"
_VERIFY_MARKER = "reproduction adjudicator"
_CRITIQUE_MARKER = "reproducibility-report reviewer"
_INTEGRITY_MARKER = "evaluation-integrity auditor"

# The three sub-agents that run concurrently in the prep phase (env-inspect runs
# after them, and verify/critique run post-loop, so they are excluded here).
_CONCURRENT_PREP_MARKERS = (_SUMMARIZE_MARKER, _REPO_MARKER, _CLAIMS_MARKER)


class RoutingBackend:
    """Thread-safe backend that routes responses by a system-prompt marker.

    Because the sub-agents now run concurrently, an ordered response queue would
    race and mis-deliver; routing on the (distinct) system prompt is order- and
    thread-independent.
    """

    name = "fake"
    model = "fake-model"

    def __init__(self, main_response, overrides=None):
        self._main = main_response
        # Overrides win (checked first), so a test can swap one sub-agent's reply.
        self._routes = list((overrides or {}).items()) + [
            (_SUMMARIZE_MARKER, _SUMMARY),
            (_REPO_MARKER, _REPO),
            (_CLAIMS_MARKER, _CLAIMS),
            (_ENV_MARKER, _ENV),
            (_VERIFY_MARKER, _VERDICT),
            (_CRITIQUE_MARKER, _CRITIQUE),
            (_INTEGRITY_MARKER, _INTEGRITY),
        ]
        self._lock = threading.Lock()
        self.calls: list[str] = []
        self.records: list[dict] = []  # {system, user} per call

    def generate(self, *, system, transcript, tools, max_tokens, on_retry=None):
        user = transcript[0].text if transcript else ""
        with self._lock:
            self.calls.append(system)
            self.records.append({"system": system, "user": user})
        for marker, response in self._routes:
            if marker in system:
                return response
        return self._main


def test_subagents_get_the_agents_output_cap():
    caps: dict[str, int] = {}

    class CapBackend(RoutingBackend):
        def generate(self, *, system, transcript, tools, max_tokens, on_retry=None):
            marker = next((m for m, _ in self._routes if m in system), "main")
            with self._lock:
                caps[marker] = max_tokens
            return super().generate(system=system, transcript=transcript, tools=tools,
                                    max_tokens=max_tokens, on_retry=on_retry)

    backend = CapBackend(_text(VALID_TEXT))
    session = MagicMock()
    session.dispatch.side_effect = lambda name, inp: '{"ok": true}'
    agent = ReproAgent(backend, max_tokens=5000)
    with patch.object(agent_module, "ReproToolSession", return_value=session):
        agent.run(mode="reproduce_deep", pdf_path="/tmp/p.pdf", pdf_source="p.pdf",
                  paper_title="X", workdir="/w", step_budget=10)
    # Every sub-agent that ran asked for the same room as the main loop.
    assert {_SUMMARIZE_MARKER, _REPO_MARKER, _CLAIMS_MARKER, _ENV_MARKER,
            _VERIFY_MARKER, _CRITIQUE_MARKER, _INTEGRITY_MARKER, "main"} <= set(caps)
    assert set(caps.values()) == {5000}


def _hit(calls, marker):
    return any(marker in c for c in calls)


def test_subagents_run_and_merge_reproduce_mode():
    backend = RoutingBackend(_text(VALID_TEXT))
    report = _run_with_subagents(backend, mode="reproduce")
    assert report.paper_summary is not None
    assert report.paper_summary.key_results == ["2.5x speedup"]
    assert report.repository.url == "https://github.com/example/fastmatmul"
    # env-inspector ran (repo found) and its plan is on the report
    assert _hit(backend.calls, _ENV_MARKER)
    assert report.environment_plan is not None
    assert report.environment_plan.run_command == "python run.py"
    # report critic ran and folded in its self-critique
    assert _hit(backend.calls, _CRITIQUE_MARKER)
    assert report.self_critique == ["The license was never checked."]
    # claims + per-claim verification are deep-only
    assert not _hit(backend.calls, _CLAIMS_MARKER)
    assert not _hit(backend.calls, _VERIFY_MARKER)


def test_integrity_audit_runs_and_records_concerns():
    concern = {
        "category": "hardcoded_or_cached_results", "severity": "high", "confidence": "high",
        "description": "plot.py re-plots a committed results.csv instead of recomputing",
        "evidence": ["scripts/plot.py:12"], "affected_claims": ["2.5x speedup"],
    }
    backend = RoutingBackend(_text(VALID_TEXT), overrides={
        _INTEGRITY_MARKER: _tagged("integrity", {
            "concerns": [concern],
            "overall_assessment": "The speedup is re-plotted from committed data.",
            "scope_note": "static-only",
        }),
    })
    report = _run_with_subagents(backend, mode="reproduce")
    # The auditor runs in both modes (unlike claims/verify), before the critic.
    assert _hit(backend.calls, _INTEGRITY_MARKER)
    assert len(report.integrity_concerns) == 1
    c = report.integrity_concerns[0]
    assert c.category == "hardcoded_or_cached_results"
    assert c.severity == "high" and c.confidence == "high"
    assert c.affected_claims == ["2.5x speedup"]
    # Assessment folds in the scope note.
    assert "re-plotted" in report.integrity_assessment
    assert "static-only" in report.integrity_assessment


def test_subagents_extract_claims_only_in_deep_mode():
    backend = RoutingBackend(_text(VALID_TEXT))
    report = _run_with_subagents(backend, mode="reproduce_deep")
    assert "claim A" in report.paper_claims and "claim B" in report.paper_claims
    # all three concurrent prep sub-agents ran, plus env-inspect
    for marker in (_SUMMARIZE_MARKER, _REPO_MARKER, _CLAIMS_MARKER, _ENV_MARKER):
        assert _hit(backend.calls, marker)
    # per-claim adjudication ran and produced verdicts for every claim
    assert _hit(backend.calls, _VERIFY_MARKER)
    assert len(report.claim_verdicts) == len(report.paper_claims)
    assert all(v.status == "reproduced" for v in report.claim_verdicts)

    # reproduce mode must NOT run the claims or per-claim-verify sub-agents.
    backend2 = RoutingBackend(_text(VALID_TEXT))
    _run_with_subagents(backend2, mode="reproduce")
    assert not _hit(backend2.calls, _CLAIMS_MARKER)
    assert not _hit(backend2.calls, _VERIFY_MARKER)


def test_subagent_repo_url_merged_when_main_agent_omits_it():
    payload = {**VALID_PAYLOAD, "repository": {"url": None, "found_via": "not found"}}
    backend = RoutingBackend(_text(f"<repro_report>{json.dumps(payload)}</repro_report>"))
    report = _run_with_subagents(backend, mode="reproduce")
    # main agent left repo empty; the sub-agent's finding fills it in.
    assert report.repository.url == "https://github.com/example/fastmatmul"


def test_subagents_run_concurrently():
    """A barrier that only releases once all three sub-agents are simultaneously
    inside generate() — proving they run in parallel, not sequentially."""
    barrier = threading.Barrier(3, timeout=5)

    class BarrierBackend:
        name = "fake"
        model = "fake-model"

        def __init__(self):
            self.calls: list[str] = []
            self._lock = threading.Lock()

        def generate(self, *, system, transcript, tools, max_tokens, on_retry=None):
            # Only the three concurrent prep sub-agents synchronize on the barrier
            # (env-inspect and the post-loop sub-agents run outside the batch).
            if any(m in system for m in _CONCURRENT_PREP_MARKERS):
                barrier.wait()
            with self._lock:
                self.calls.append(system)
            if _SUMMARIZE_MARKER in system:
                return _SUMMARY
            if _REPO_MARKER in system:
                return _REPO
            if _CLAIMS_MARKER in system:
                return _CLAIMS
            return _text(VALID_TEXT)

    report = _run_with_subagents(BarrierBackend(), mode="reproduce_deep")
    # If the sub-agents ran sequentially, the barrier would time out, each
    # sub-agent would swallow the error and return its default, and none of
    # these would be populated. Their presence proves concurrent execution.
    assert report.paper_summary is not None
    assert report.repository.url == "https://github.com/example/fastmatmul"
    assert "claim A" in report.paper_claims


def test_report_critic_downgrades_overstated_verdict():
    # VALID_TEXT reports "reproducible"/"high"; an overstated-critique must
    # downgrade both (and only downgrade — never upgrade).
    overstated = _text("<critique>" + json.dumps({
        "concerns": ["No measured value supports a 'reproducible' verdict."],
        "overstated": True,
        "suggested_verdict": "partially_reproducible",
        "suggested_confidence": "low",
    }) + "</critique>")
    backend = RoutingBackend(_text(VALID_TEXT), overrides={_CRITIQUE_MARKER: overstated})
    report = _run_with_subagents(backend, mode="reproduce")
    assert report.overall_verdict == "partially_reproducible"
    assert report.confidence == "low"
    assert report.self_critique  # concerns folded in


def test_report_critic_never_upgrades_verdict():
    # A critic that suggests a MORE positive verdict must be ignored.
    payload = {**VALID_PAYLOAD, "overall_verdict": "inconclusive", "confidence": "low"}
    upgrade = _text("<critique>" + json.dumps({
        "concerns": [], "overstated": True,
        "suggested_verdict": "reproducible", "suggested_confidence": "high",
    }) + "</critique>")
    backend = RoutingBackend(
        _text(f"<repro_report>{json.dumps(payload)}</repro_report>"),
        overrides={_CRITIQUE_MARKER: upgrade},
    )
    report = _run_with_subagents(backend, mode="reproduce")
    assert report.overall_verdict == "inconclusive"  # not upgraded
    assert report.confidence == "low"


def test_evidence_digest_summarizes_execution_log():
    from datetime import datetime, timezone

    from paper_agent.agent import _evidence_digest
    from paper_agent.schema import CommandLogEntry, PaperInfo, ReproReport

    report = ReproReport(
        mode="reproduce_deep", paper=PaperInfo(title="T"),
        execution_log=[
            CommandLogEntry(command="python bench.py", stdout="throughput 2.4x", stderr="",
                            exit_code=0, duration_seconds=1.0,
                            timestamp=datetime.now(tz=timezone.utc), success=True, step_number=1),
        ],
        timestamp=datetime.now(tz=timezone.utc), agent_model="m",
    )
    digest = _evidence_digest(report)
    assert "python bench.py" in digest and "2.4x" in digest and "exit 0" in digest


def test_evidence_digest_keeps_late_benchmark_results():
    """Regression: a benchmark's measured value must reach the claim adjudicator
    even when it runs *after* the setup phase. The old digest kept only the first
    40 commands, so later results were dropped and every deep-mode verdict
    collapsed to not_attempted despite the run having built and measured the code.
    """
    from datetime import datetime, timezone

    from paper_agent.agent import _evidence_digest
    from paper_agent.schema import CommandLogEntry, PaperInfo, ReproReport

    now = datetime.now(tz=timezone.utc)

    def _entry(i: int, cmd: str, out: str) -> CommandLogEntry:
        return CommandLogEntry(
            command=cmd, stdout=out, stderr="", exit_code=0, duration_seconds=1.0,
            timestamp=now, success=True, step_number=i,
        )

    # 60 setup commands, then the benchmark (index 60 — past the old 40 cutoff).
    log = [_entry(i, f"sudo apt install pkg{i}", "ok") for i in range(60)]
    log.append(_entry(60, "./skysync_f_test old new 0", "client sync time 1.769s speedup 2.34x"))

    report = ReproReport(
        mode="reproduce_deep", paper=PaperInfo(title="T"),
        execution_log=log, timestamp=now, agent_model="m",
    )
    digest = _evidence_digest(report)
    assert "skysync_f_test" in digest      # the benchmark command is visible
    assert "2.34x" in digest               # and its measured value survived truncation
    assert len(digest) < 30000             # still bounded


class _ConstBackend:
    """Stateless backend: returns the same response to every call (thread-safe)."""
    name = "fake"
    model = "fake-model"

    def __init__(self, response):
        self._response = response
        self.calls = 0

    def generate(self, *, system, transcript, tools, max_tokens, on_retry=None):
        self.calls += 1
        return self._response


def _verdict_text(obj):
    return _text(f"<verdict>{json.dumps(obj)}</verdict>")


def _deep_report(claim_verdicts, paper_claims=("C1",)):
    from datetime import datetime, timezone
    from paper_agent.schema import PaperInfo
    return ReproReport(
        mode="reproduce_deep", paper=PaperInfo(title="T"),
        paper_claims=list(paper_claims), claim_verdicts=claim_verdicts,
        timestamp=datetime.now(tz=timezone.utc), agent_model="m",
    )


def test_verify_claims_preserves_prior_when_adjudicator_never_verdicts():
    from paper_agent.schema import ClaimVerdict
    agent = ReproAgent(_ConstBackend(_text("no verdict at all")))
    report = _deep_report([ClaimVerdict(
        claim="C1", status="reproduced", confidence="high",
        evidence=["measured 2.1x speedup"], notes="matches paper 2x")])
    agent._verify_claims(MagicMock(), report, [])
    # A good prior must NOT be erased when the adjudicator cannot conclude.
    assert report.claim_verdicts[0].status == "reproduced"
    assert report.claim_verdicts[0].evidence == ["measured 2.1x speedup"]


def test_verify_claims_uses_fresh_verdict_over_prior():
    from paper_agent.schema import ClaimVerdict
    fresh = _verdict_text({"status": "not_reproduced", "confidence": "high",
                           "evidence": ["measured 0.9x"], "notes": "below paper"})
    agent = ReproAgent(_ConstBackend(fresh))
    report = _deep_report([ClaimVerdict(
        claim="C1", status="reproduced", confidence="high",
        evidence=["measured 2.1x speedup"], notes="matches paper 2x")])
    agent._verify_claims(MagicMock(), report, [])
    # A real adjudicator verdict overrides the (optimistic) main-run prior.
    assert report.claim_verdicts[0].status == "not_reproduced"


def test_verify_claims_no_prior_falls_back_to_not_attempted():
    agent = ReproAgent(_ConstBackend(_text("no verdict")))
    report = _deep_report([])  # no prior verdicts to preserve
    agent._verify_claims(MagicMock(), report, [])
    assert report.claim_verdicts[0].status == "not_attempted"
    assert report.claim_verdicts[0].claim == "C1"


def test_verify_claims_matches_prior_by_normalized_text():
    from paper_agent.schema import ClaimVerdict
    agent = ReproAgent(_ConstBackend(_text("no verdict")))
    # prior claim text differs from the paper_claims entry only by case/whitespace
    report = _deep_report(
        [ClaimVerdict(claim="C1 speedup  is 2x", status="reproduced", confidence="high",
                      evidence=["2.1x"], notes="ok")],
        paper_claims=["c1 speedup is 2x"],
    )
    agent._verify_claims(MagicMock(), report, [])
    assert report.claim_verdicts[0].status == "reproduced"
    assert report.claim_verdicts[0].evidence == ["2.1x"]


def test_configured_request_interval():
    assert _configured_request_interval(RoutingBackend(_text(VALID_TEXT))) == 0.0  # no policy
    paced = RoutingBackend(_text(VALID_TEXT))
    paced._policy = SimpleNamespace(interval=2.5)
    assert _configured_request_interval(paced) == 2.5
    zero = RoutingBackend(_text(VALID_TEXT))
    zero._policy = SimpleNamespace(interval=0)
    assert _configured_request_interval(zero) == 0.0


class _ThreadRecordingBackend(RoutingBackend):
    """RoutingBackend that records which thread each sub-agent call runs on."""

    def __init__(self, main_response, interval):
        super().__init__(main_response)
        self._policy = SimpleNamespace(interval=interval)
        self.subagent_threads: set[int] = set()

    def generate(self, *, system, transcript, tools, max_tokens, on_retry=None):
        if any(m in system for m in _CONCURRENT_PREP_MARKERS):
            with self._lock:
                self.subagent_threads.add(threading.get_ident())
        return super().generate(
            system=system, transcript=transcript, tools=tools,
            max_tokens=max_tokens, on_retry=on_retry,
        )


def test_prep_serializes_when_request_spacing_configured():
    # With a configured interval, sub-agents must run on the calling thread
    # (sequentially), preserving RateLimitPolicy's pacing.
    backend = _ThreadRecordingBackend(_text(VALID_TEXT), interval=1.0)
    report = _run_with_subagents(backend, mode="reproduce_deep")
    assert backend.subagent_threads == {threading.get_ident()}
    assert report.repository.url == "https://github.com/example/fastmatmul"  # still works


def test_prep_parallelizes_when_no_spacing_configured():
    backend = _ThreadRecordingBackend(_text(VALID_TEXT), interval=0.0)
    _run_with_subagents(backend, mode="reproduce_deep")
    # No spacing → sub-agents run on pool worker threads, off the calling thread.
    assert threading.get_ident() not in backend.subagent_threads
    assert len(backend.subagent_threads) >= 1


def test_serialized_prep_hands_summary_title_to_discovery():
    # In the serialized path the summary is available before discovery runs, so the
    # repo/claims sub-agents should search by the summarized title ("FastMatMul"),
    # not the poor pre-scan title passed in by the caller ("X").
    backend = RoutingBackend(_text(VALID_TEXT))
    backend._policy = SimpleNamespace(interval=1.0)  # serialized
    _run_with_subagents(backend, mode="reproduce_deep")
    repo_users = [r["user"] for r in backend.records if _REPO_MARKER in r["system"]]
    claims_users = [r["user"] for r in backend.records if _CLAIMS_MARKER in r["system"]]
    assert any("FastMatMul" in u for u in repo_users)
    assert any("FastMatMul" in u for u in claims_users)


def test_execution_log_built_from_vm_commands():
    vm_output = json.dumps({
        "command": "python run_benchmark.py", "stdout": "2.4x", "stderr": "",
        "exit_code": 0, "duration_seconds": 2.0, "success": True, "step_number": 1,
    })
    backend = FakeBackend([
        _tool("c1", "vm_run_command", {"command": "python run_benchmark.py"}),
        _text(VALID_TEXT),
    ])
    report, _ = _run(ReproAgent(backend), dispatch_returns=vm_output)
    assert len(report.execution_log) == 1
    assert report.execution_log[0].command == "python run_benchmark.py"


def test_tool_start_suffix_logs_full_command_untruncated():
    # The action log must show the exact command being run, not a 220-char preview.
    from paper_agent.agent import _tool_start_suffix

    cmd = ("cd /a/very/long/workspace/" + "x" * 300
           + " && git clone --depth 1 https://github.com/owner/repo.git")
    suffix = _tool_start_suffix("vm_run_command", {"command": cmd})
    assert f"command={cmd}" in suffix
    assert "..." not in suffix  # not truncated


def test_tool_start_suffix_still_redacts_secrets():
    # Full command, but secret values are still redacted out of the log.
    from paper_agent.agent import _tool_start_suffix

    suffix = _tool_start_suffix("vm_run_command", {"command": "export API_KEY=supersecret && ./run"})
    assert "supersecret" not in suffix
    assert "[redacted]" in suffix
    assert "./run" in suffix
