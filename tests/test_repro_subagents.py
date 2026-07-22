"""Tests for the preparation sub-agents (summarize / find-repo / extract-claims)."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

from agent_core.llm.transcript import LLMResponse, ToolCall
from paper_agent.subagents import (
    audit_integrity,
    critique_report,
    extract_claims,
    find_repository,
    inspect_environment,
    run_tool_subagent,
    summarize_paper,
    verify_claim,
)


class FakeBackend:
    name = "fake"
    model = "fake-model"

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls: list[dict] = []

    def generate(self, *, system, transcript, tools, max_tokens, on_retry=None):
        self.calls.append({
            "tools": [t["name"] for t in tools],
            "system": system,
            "user": transcript[0].text if transcript else "",
        })
        return self._responses.pop(0)


def _text(text, stop="complete"):
    return LLMResponse(text=text, tool_calls=[], stop_reason=stop)


def _tool(call_id, name, args):
    return LLMResponse(
        text="", tool_calls=[ToolCall(id=call_id, name=name, arguments=args)], stop_reason="tool_calls"
    )


def _tagged(tag, obj):
    return _text(f"<{tag}>{json.dumps(obj)}</{tag}>")


# -- summarize_paper --------------------------------------------------------

def test_summarize_paper_parses_and_restricts_tools():
    backend = FakeBackend([_tagged("paper_summary", {
        "title": "T", "authors": ["A"], "problem": "P", "approach": "AP",
        "key_results": ["2x faster"], "artifact_scope": "S",
    })])
    out = summarize_paper(backend, MagicMock(), paper_title="fallback")
    assert out["problem"] == "P"
    assert out["key_results"] == ["2x faster"]
    assert out["title"] == "T"
    # The summarizer may only read the PDF — no search/VM tools.
    assert backend.calls[0]["tools"] == ["read_local_pdf"]


def test_summarize_paper_defaults_on_missing_tag():
    out = summarize_paper(FakeBackend([_text("no json at all")]), MagicMock(), paper_title="fallback")
    assert out["title"] == "fallback"  # falls back to the provided title
    assert out["key_results"] == []


# -- find_repository --------------------------------------------------------

def test_find_repository_parses_and_offers_search_tools():
    backend = FakeBackend([_tagged("repository", {
        "url": "https://github.com/o/r", "found_via": "stated in paper", "license_spdx": "MIT",
        "confidence": "high", "evidence": ["names match"],
    })])
    out = find_repository(backend, MagicMock(), paper_title="T")
    assert out["url"] == "https://github.com/o/r"
    assert out["license_spdx"] == "MIT"
    offered = backend.calls[0]["tools"]
    assert "read_local_pdf" in offered
    assert "search_github_repositories" in offered and "web_search" in offered


def test_find_repository_normalizes_null_url():
    out = find_repository(
        FakeBackend([_tagged("repository", {"url": "null", "found_via": "not found"})]),
        MagicMock(), paper_title="T",
    )
    assert out["url"] is None
    assert out["found_via"] == "not found"


def test_find_repository_hint_appears_in_prompt():
    backend = FakeBackend([_tagged("repository", {"url": "https://github.com/o/r"})])
    find_repository(
        backend, MagicMock(), paper_title="T",
        link_hints={"github": ["https://github.com/o/r"]}, repo_hint="https://gitlab.com/o/r",
    )
    user = backend.calls[0]["user"]
    assert "https://github.com/o/r" in user  # detected link hint surfaced
    assert "https://gitlab.com/o/r" in user  # user-provided repo hint surfaced


def test_find_repository_receives_abstract_when_title_is_unknown():
    # The pre-scan title can be poor; the abstract carries the real title/name so a
    # search-by-title discovery still works when the repo URL is not printed.
    backend = FakeBackend([_tagged("repository", {"url": "https://github.com/o/r"})])
    find_repository(
        backend, MagicMock(), paper_title="(unknown title)",
        abstract="FastMatMul: A Faster Kernel, by Jane. We achieve 2.5x speedup.",
    )
    assert "FastMatMul" in backend.calls[0]["user"]


def test_extract_claims_receives_abstract():
    backend = FakeBackend([_tagged("claims", {"claims": ["c1"]})])
    extract_claims(
        backend, MagicMock(), paper_title="T",
        abstract="FastMatMul achieves a 2.5x speedup over NumPy.",
    )
    assert "2.5x speedup" in backend.calls[0]["user"]


# -- extract_claims ---------------------------------------------------------

def test_extract_claims_parses_list():
    out = extract_claims(
        FakeBackend([_tagged("claims", {"claims": ["c1", "c2", "c3"]})]),
        MagicMock(), paper_title="T",
    )
    assert out == ["c1", "c2", "c3"]


def test_extract_claims_empty_on_missing():
    out = extract_claims(FakeBackend([_text("no claims block")]), MagicMock(), paper_title="T")
    assert out == []


# -- run_tool_subagent ------------------------------------------------------

def test_run_tool_subagent_dispatches_then_finishes():
    backend = FakeBackend([
        _tool("c1", "read_local_pdf", {"section_hint": "abstract"}),
        _text("<paper_summary>{}</paper_summary>"),
    ])
    session = MagicMock()
    session.dispatch.return_value = '{"content": "abstract text"}'
    trace: list[dict] = []
    out = run_tool_subagent(
        backend, session, system="s", user="u",
        allowed_tools=["read_local_pdf"], tool_trace=trace, label="summarize_paper",
    )
    session.dispatch.assert_called_once_with("read_local_pdf", {"section_hint": "abstract"})
    assert trace[0]["subagent"] == "summarize_paper"
    assert trace[0]["tool"] == "read_local_pdf"
    assert "paper_summary" in out


def test_run_tool_subagent_blocks_disallowed_tool():
    backend = FakeBackend([
        _tool("c1", "vm_run_command", {"command": "rm -rf /"}),
        _text("done"),
    ])
    session = MagicMock()
    run_tool_subagent(
        backend, session, system="s", user="u",
        allowed_tools=["read_local_pdf"], tool_trace=[], label="summarize_paper",
    )
    # A tool outside the sub-agent's allow-list is never dispatched to the session.
    session.dispatch.assert_not_called()


# -- inspect_environment ----------------------------------------------------

def test_inspect_environment_parses():
    backend = FakeBackend([_tagged("environment", {
        "install_steps": ["pip install -r requirements.txt"],
        "run_command": "python run.py", "quick_test": "pytest -q",
        "dependencies": ["torch"], "key_scripts": ["bench.py"], "hardware": "1 GPU", "notes": "n",
    })])
    out = inspect_environment(backend, MagicMock(), repo_url="https://github.com/o/r")
    assert out["install_steps"] == ["pip install -r requirements.txt"]
    assert out["run_command"] == "python run.py"
    assert out["hardware"] == "1 GPU"
    # It may inspect the repo but not run anything.
    offered = backend.calls[0]["tools"]
    assert "fetch_github_repo" in offered and "fetch_file_content" in offered
    assert not any(t.startswith("vm_") for t in offered)


def test_inspect_environment_defaults_on_missing_tag():
    out = inspect_environment(FakeBackend([_text("no env block")]), MagicMock(), repo_url="https://github.com/o/r")
    assert out["install_steps"] == [] and out["run_command"] == ""


# -- verify_claim -----------------------------------------------------------

def test_verify_claim_parses_verdict():
    backend = FakeBackend([_tagged("verdict", {
        "status": "partially_reproduced", "confidence": "medium",
        "evidence": ["measured 178 tests, not 200"], "notes": "count discrepancy",
    })])
    out = verify_claim(backend, MagicMock(), claim="over 200 tests pass", evidence_digest="pytest -> 178 passed")
    assert out["status"] == "partially_reproduced"
    assert out["confidence"] == "medium"
    assert out["claim"] == "over 200 tests pass"
    # Only read_local_pdf is offered — the adjudicator does not run code.
    assert backend.calls[0]["tools"] == ["read_local_pdf"]


def test_verify_claim_fallback_on_missing_verdict():
    # Both the first attempt and the forced verdict-only retry emit no verdict ->
    # unresolved fallback (the marker lets the caller preserve the main-run prior).
    out = verify_claim(
        FakeBackend([_text("no verdict"), _text("still none")]),
        MagicMock(), claim="c", evidence_digest="",
    )
    assert out["status"] == "not_attempted"
    assert out["claim"] == "c"
    assert out["_unresolved"] is True


def test_verify_claim_retries_verdict_only_on_parse_miss():
    # First attempt browses the PDF and ends without a verdict; the retry supplies it.
    session = MagicMock()
    session.dispatch.return_value = "some pdf text"
    backend = FakeBackend([
        _tool("c1", "read_local_pdf", {"section_hint": "full"}),
        _text("still reading, no verdict yet"),
        _tagged("verdict", {"status": "reproduced", "confidence": "high",
                            "evidence": ["2.1x"], "notes": "ok"}),
    ])
    out = verify_claim(backend, session, claim="2x speedup", evidence_digest="$ bench -> 2.1x")
    assert out["status"] == "reproduced"
    assert "_unresolved" not in out
    assert backend.calls[-1]["tools"] == []  # retry forced a tool-free, verdict-only turn


def test_verify_claim_valid_verdict_first_try_no_retry():
    backend = FakeBackend([_tagged("verdict", {"status": "not_reproduced", "confidence": "high",
                                               "evidence": ["0.9x"], "notes": "below"})])
    out = verify_claim(backend, MagicMock(), claim="c", evidence_digest="e")
    assert out["status"] == "not_reproduced"
    assert len(backend.calls) == 1  # parsed on the first attempt, no retry fired


def test_verify_claim_evidence_and_prior_in_prompt():
    backend = FakeBackend([_tagged("verdict", {"status": "reproduced"})])
    verify_claim(
        backend, MagicMock(), claim="2x speedup",
        evidence_digest="$ python bench.py -> 1.9x", prior="status=reproduced; evidence=...",
    )
    user = backend.calls[0]["user"]
    assert "1.9x" in user and "provisional finding" in user


# -- critique_report --------------------------------------------------------

def test_critique_report_parses():
    backend = FakeBackend([_tagged("critique", {
        "concerns": ["License never checked", "Claim 2 lacks a measured value"],
        "overstated": True, "suggested_verdict": "partially_reproducible", "suggested_confidence": "low",
    })])
    out = critique_report(backend, MagicMock(), report_json='{"overall_verdict": "reproducible"}')
    assert out["concerns"] == ["License never checked", "Claim 2 lacks a measured value"]
    assert out["overstated"] is True
    assert out["suggested_verdict"] == "partially_reproducible"
    assert out["suggested_confidence"] == "low"
    assert backend.calls[0]["tools"] == []  # no tools — pure review


def test_critique_report_sound_report():
    backend = FakeBackend([_tagged("critique", {"concerns": [], "overstated": False})])
    out = critique_report(backend, MagicMock(), report_json="{}")
    assert out["concerns"] == [] and out["overstated"] is False
    assert out["suggested_verdict"] == ""


# -- audit_integrity --------------------------------------------------------

def test_audit_integrity_parses_normalizes_and_offers_investigation_tools():
    backend = FakeBackend([_tagged("integrity", {
        "concerns": [
            {
                "category": "Hardcoded / cached results", "severity": "critical",
                "confidence": "high", "description": "plot.py re-plots a committed results.csv",
                "evidence": ["scripts/plot.py:12", "data/results.csv committed"],
                "affected_claims": ["3x speedup"],
            },
            # Dropped: no description.
            {"category": "x", "severity": "meh", "confidence": "?", "description": ""},
        ],
        "overall_assessment": "Headline speedup is re-plotted from committed data.",
        "scope_note": "No VM; static-only.",
    })])
    out = audit_integrity(
        backend, MagicMock(), repo_url="https://github.com/o/r",
        claims=["3x speedup"], evidence_digest="$ python plot.py -> wrote fig.png",
    )
    assert len(out["concerns"]) == 1  # empty-description concern dropped
    concern = out["concerns"][0]
    assert concern["category"] == "hardcoded_cached_results"  # normalized
    assert concern["severity"] == "high"  # "critical" -> high
    assert concern["confidence"] == "high"
    assert concern["affected_claims"] == ["3x speedup"]
    assert out["overall_assessment"].startswith("Headline speedup")
    assert out["scope_note"] == "No VM; static-only."
    # Unlike the no-tool judges, the auditor may investigate the repo AND run code.
    offered = backend.calls[0]["tools"]
    assert "fetch_github_repo" in offered and "fetch_file_content" in offered
    assert "vm_run_command" in offered


def test_audit_integrity_defaults_on_missing_tag():
    out = audit_integrity(FakeBackend([_text("no integrity block")]), MagicMock())
    assert out["concerns"] == []
    assert out["overall_assessment"] == "" and out["scope_note"] == ""


def test_audit_integrity_clean_artifact_is_valid():
    backend = FakeBackend([_tagged("integrity", {
        "concerns": [], "overall_assessment": "Artifact looks straight.", "scope_note": "Full run.",
    })])
    out = audit_integrity(backend, MagicMock(), repo_url="https://github.com/o/r")
    assert out["concerns"] == []
    assert out["overall_assessment"] == "Artifact looks straight."


def test_audit_integrity_threads_claims_and_evidence_into_prompt():
    backend = FakeBackend([_tagged("integrity", {"concerns": []})])
    audit_integrity(
        backend, MagicMock(), repo_url="https://github.com/o/r",
        claims=["3x speedup on MLPerf"], evidence_digest="$ python bench.py -> 1.1x",
        environment_plan={"run_command": "bash reproduce.sh", "hardware": "8xA100"},
    )
    user = backend.calls[0]["user"]
    assert "3x speedup on MLPerf" in user
    assert "1.1x" in user
    assert "reproduce.sh" in user
