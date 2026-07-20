"""Tests for parsing/normalizing the <repro_report> JSON."""

from __future__ import annotations

import json

import pytest

from paper_agent.parsing import (
    build_report,
    extract_report_json,
    extract_tagged_json,
    load_report_payload,
)
from paper_agent.schema import ReproReport

VALID_PAYLOAD = {
    "paper": {"title": "FastMatMul", "authors": ["Jane Researcher"]},
    "repository": {
        "url": "https://github.com/example/fastmatmul",
        "found_via": "stated in paper",
        "cloned": True,
        "commit": "abc1234",
        "license_spdx": "MIT",
    },
    "paper_claims": ["2.5x speedup over NumPy on 1024x1024 matmul"],
    "evaluation_plan": [
        {"step": "clone and build", "status": "completed", "detail": "built cleanly"},
        {"step": "run benchmark", "status": "completed", "detail": "40ms vs 100ms"},
    ],
    "claim_verdicts": [
        {
            "claim": "2.5x speedup over NumPy",
            "status": "reproduced",
            "confidence": "high",
            "evidence": ["measured 2.4x (40ms vs 96ms)"],
            "notes": "within 5% tolerance",
        }
    ],
    "reproduction_steps": ["git clone https://github.com/example/fastmatmul", "python run_benchmark.py"],
    "environment": {"os": "Linux", "python": "3.11"},
    "overall_verdict": "reproducible",
    "confidence": "high",
    "summary": "We cloned the repo, built it, and reproduced the 2.5x speedup within tolerance.",
    "blockers": [],
    "recommendations": ["Pin dependency versions in requirements.txt."],
}


def _wrapped(payload: dict) -> str:
    return f"Here is my report.\n<repro_report>{json.dumps(payload)}</repro_report>"


def _no_retry(_text, _err, _attempt):
    return None


# -- extraction -------------------------------------------------------------

def test_extract_from_tags():
    text = _wrapped(VALID_PAYLOAD)
    extracted = extract_report_json(text)
    assert json.loads(extracted)["overall_verdict"] == "reproducible"


def test_extract_balanced_fallback_without_tags():
    text = "prose { not json } then " + json.dumps(VALID_PAYLOAD)
    extracted = extract_report_json(text)
    # The first balanced object is the decoy; ensure we can still json-load *something*.
    assert extracted is not None


def test_extract_tagged_json_generic():
    assert json.loads(extract_tagged_json('x <claims>{"claims": []}</claims> y', "claims")) == {"claims": []}
    # falls back to a balanced object if the tag is absent
    assert json.loads(extract_tagged_json('noise {"a": 1} more', "repository")) == {"a": 1}
    assert extract_tagged_json("nothing here", "claims") is None


def test_extract_unclosed_tag_uses_trailing_text():
    text = "<repro_report>" + json.dumps(VALID_PAYLOAD)
    extracted = extract_report_json(text)
    assert json.loads(extracted)["summary"].startswith("We cloned")


# -- load + validate --------------------------------------------------------

def test_load_valid_payload():
    raw = load_report_payload(full_text=_wrapped(VALID_PAYLOAD), retry_json=_no_retry)
    assert raw["overall_verdict"] == "reproducible"
    assert raw["repository"]["url"] == "https://github.com/example/fastmatmul"
    assert len(raw["claim_verdicts"]) == 1


def test_missing_summary_triggers_repair_then_succeeds():
    bad = dict(VALID_PAYLOAD)
    bad = {**VALID_PAYLOAD, "summary": ""}
    calls = {"n": 0}

    def retry(_text, _err, _attempt):
        calls["n"] += 1
        return f"<repro_report>{json.dumps(VALID_PAYLOAD)}</repro_report>"

    raw = load_report_payload(full_text=_wrapped(bad), retry_json=retry)
    assert raw["summary"].startswith("We cloned")
    assert calls["n"] == 1


def test_unrepairable_raises():
    with pytest.raises(ValueError):
        load_report_payload(full_text="no json at all", retry_json=_no_retry)


# -- normalization ----------------------------------------------------------

def test_verdict_alias_normalized():
    payload = {**VALID_PAYLOAD, "overall_verdict": "partial"}
    raw = load_report_payload(full_text=_wrapped(payload), retry_json=_no_retry)
    assert raw["overall_verdict"] == "partially_reproducible"


def test_claim_status_alias_normalized():
    payload = {
        **VALID_PAYLOAD,
        "claim_verdicts": [{"claim": "x", "status": "pass", "confidence": "strong", "evidence": []}],
    }
    raw = load_report_payload(full_text=_wrapped(payload), retry_json=_no_retry)
    assert raw["claim_verdicts"][0]["status"] == "reproduced"
    assert raw["claim_verdicts"][0]["confidence"] == "high"


def test_null_repo_url_becomes_none():
    payload = {**VALID_PAYLOAD, "repository": {"url": "null", "found_via": "not found"}}
    raw = load_report_payload(full_text=_wrapped(payload), retry_json=_no_retry)
    assert raw["repository"]["url"] is None


def test_plan_step_as_bare_string():
    payload = {**VALID_PAYLOAD, "evaluation_plan": ["just clone it"]}
    raw = load_report_payload(full_text=_wrapped(payload), retry_json=_no_retry)
    assert raw["evaluation_plan"][0]["step"] == "just clone it"
    assert raw["evaluation_plan"][0]["status"] == "skipped"


def test_environment_string_coerced_to_dict():
    payload = {**VALID_PAYLOAD, "environment": "Ubuntu 22.04, Python 3.11"}
    raw = load_report_payload(full_text=_wrapped(payload), retry_json=_no_retry)
    assert raw["environment"]["notes"].startswith("Ubuntu")


# -- assembly ---------------------------------------------------------------

def test_build_report_from_payload():
    raw = load_report_payload(full_text=_wrapped(VALID_PAYLOAD), retry_json=_no_retry)
    tool_trace = [
        {
            "tool": "vm_run_command",
            "input": {"command": "python run_benchmark.py"},
            "output": json.dumps(
                {
                    "command": "python run_benchmark.py",
                    "stdout": "2.4x speedup",
                    "stderr": "",
                    "exit_code": 0,
                    "duration_seconds": 1.2,
                    "success": True,
                    "step_number": 1,
                }
            ),
            "status": "ok",
        }
    ]
    report = build_report(
        raw=raw, mode="reproduce", pdf_source="paper.pdf", tool_trace=tool_trace, model="fake-model"
    )
    assert isinstance(report, ReproReport)
    assert report.mode == "reproduce"
    assert report.paper.source == "paper.pdf"

    deep = build_report(
        raw=raw, mode="reproduce_deep", pdf_source="paper.pdf", tool_trace=[], model="m"
    )
    assert deep.mode == "reproduce_deep"
    assert report.overall_verdict == "reproducible"
    assert len(report.execution_log) == 1
    assert report.execution_log[0].success is True
    # tool_trace output body is stripped from the stored trace.
    assert "output" not in report.tool_trace[0]
