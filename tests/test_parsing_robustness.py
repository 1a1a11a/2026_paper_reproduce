"""Regression tests for report/sub-agent output parsing.

Real model output is messier than the happy path: the tag is mentioned in prose
before the real block, the JSON sits in a Markdown fence, a trailing comma slips
in, and verdicts arrive as "partially reproduced" or "confirmed". Before these
fixes each of those either crashed the run, triggered a context-free "repair"
that invented content, or silently flipped a verdict to not_attempted.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from agent_core.llm.transcript import LLMResponse, ToolCall
from paper_agent.parsing import (
    clean_repo_url,
    extract_report_json,
    extract_tagged_json,
    load_report_payload,
    looks_like_report,
    normalize_claim_status,
    normalize_step_status,
    normalize_verdict,
)
from paper_agent.subagents import (
    _parse_tag,
    extract_claims,
    find_repository,
    run_tool_subagent,
    verify_claim,
)

PAYLOAD = {"overall_verdict": "reproducible", "confidence": "high", "summary": "Ran it; matched."}


def _no_retry(*_args):
    return None


def _load(text: str) -> dict:
    return load_report_payload(full_text=text, retry_json=_no_retry)


# ---------------------------------------------------------------------------
# tagged-JSON extraction
# ---------------------------------------------------------------------------

def test_prose_mention_of_tag_before_real_block():
    text = f"I'll now write the <repro_report> block.\n<repro_report>{json.dumps(PAYLOAD)}</repro_report>"
    assert _load(text)["overall_verdict"] == "reproducible"


def test_code_fence_inside_tag():
    text = f"<repro_report>\n```json\n{json.dumps(PAYLOAD, indent=2)}\n```\n</repro_report>"
    assert _load(text)["summary"].startswith("Ran it")


def test_code_fence_without_tag():
    text = f"Final report:\n```json\n{json.dumps(PAYLOAD)}\n```"
    assert _load(text)["overall_verdict"] == "reproducible"


def test_trailing_commas_are_tolerated():
    text = '<repro_report>{"overall_verdict": "reproducible", "summary": "ok", "blockers": ["a",],}</repro_report>'
    raw = _load(text)
    assert raw["blockers"] == ["a"]


def test_trailing_comma_inside_string_is_preserved():
    text = '<repro_report>{"overall_verdict": "inconclusive", "summary": "lists [a,] and {b,}",}</repro_report>'
    assert "[a,]" in _load(text)["summary"]


def test_last_valid_block_wins_over_an_earlier_draft():
    draft = {"overall_verdict": "reproducible", "summary": "draft"}
    final = {"overall_verdict": "partially_reproducible", "summary": "final answer"}
    text = (f"Draft: <repro_report>{json.dumps(draft)}</repro_report>\n"
            f"Corrected: <repro_report>{json.dumps(final)}</repro_report>")
    assert _load(text)["summary"] == "Final answer."


def test_balanced_fallback_prefers_parseable_report_object():
    text = 'I ran it with {batch: 32} then {"overall_verdict": "reproducible", "summary": "x"}'
    assert json.loads(extract_report_json(text))["overall_verdict"] == "reproducible"


def test_extract_tagged_json_still_returns_raw_content_for_repair():
    # Unparseable content inside the tag must still be returned, so the repair
    # prompt can show the model what to fix.
    raw = extract_tagged_json('<claims>{"claims": ["a" "b"]}</claims>', "claims")
    assert raw == '{"claims": ["a" "b"]}'


# ---------------------------------------------------------------------------
# looks_like_report (main-loop "is this the final report?" check)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "Next I'll run the benchmark with config {\"batch\": 32} and compare.",
    "I will output the <repro_report> once the benchmark finishes.",
    "Plan: {step 1} clone, {step 2} build.",
    "",
])
def test_planning_text_is_not_a_report(text):
    assert not looks_like_report(text)


@pytest.mark.parametrize("text", [
    f"<repro_report>{json.dumps(PAYLOAD)}</repro_report>",
    '<repro_report>{"overall_verdict": "reproducible" "summary": "x"}</repro_report>',  # malformed
    '<repro_report>\n{"overall_verdict": "reproducible", "summary": "trunc',  # truncated
    json.dumps(PAYLOAD),
])
def test_report_candidates_are_recognized(text):
    assert looks_like_report(text)


# ---------------------------------------------------------------------------
# normalization
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("partially reproduced", "partially_reproducible"),
    ("Partially Reproducible", "partially_reproducible"),
    ("mostly reproducible", "partially_reproducible"),
    ("reproducible with caveats", "partially_reproducible"),
    ("non-reproducible", "not_reproducible"),
    ("unreproducible", "not_reproducible"),
    ("not reproduced", "not_reproducible"),
    ("Reproducible.", "reproducible"),
    ("fully reproduced", "reproducible"),
    ("unclear", "inconclusive"),
    (None, "inconclusive"),
    # Mentioning reproduction is not claiming it: open outcomes stay inconclusive.
    ("reproducibility unknown", "inconclusive"),
    ("inconclusive - reproduction blocked", "inconclusive"),
    ("reproduction pending", "inconclusive"),
    ("replication unclear", "inconclusive"),
    ("reproduction in progress", "inconclusive"),
    ("reproduction not attempted", "inconclusive"),
    ("reproducibility: high", "inconclusive"),
    ("could not reproduce", "not_reproducible"),
    ("artifact not runnable, not reproducible", "not_reproducible"),
    ("partially reproducible; remaining experiments pending", "partially_reproducible"),
    ("reproduction successful", "reproducible"),
    # "no" inside an agreeing qualifier is not a negative outcome.
    ("Reproducible (no major deviations)", "reproducible"),
    ("reproduced with no issues", "reproducible"),
    ("reproducibility not verified", "inconclusive"),
])
def test_normalize_verdict(raw, expected):
    assert normalize_verdict(raw) == expected


@pytest.mark.parametrize("raw, expected", [
    ("verified", "reproduced"),
    ("confirmed", "reproduced"),
    ("holds", "reproduced"),
    ("partially verified", "partially_reproduced"),
    ("partially_reproducible", "partially_reproduced"),
    ("refuted", "not_reproduced"),
    ("contradicted", "not_reproduced"),
    ("does not hold", "not_reproduced"),
    # Not verified is an open outcome, like "unverified" (it used to be negative).
    ("not verified", "not_attempted"),
    ("not confirmed", "not_attempted"),
    ("could not be verified", "not_attempted"),
    ("reproduced (no significant difference)", "reproduced"),
    ("reproduced, but numbers do not match", "not_reproduced"),
    ("not tested", "not_attempted"),
    ("blocked", "not_attempted"),
    ("inconclusive", "not_attempted"),
    ("Reproduced.", "reproduced"),
    ("not fully reproduced", "partially_reproduced"),
    ("reproduction in progress", "not_attempted"),
])
def test_normalize_claim_status(raw, expected):
    assert normalize_claim_status(raw) == expected


def test_normalize_claim_status_unrecognized_uses_default():
    assert normalize_claim_status("banana") == "not_attempted"
    assert normalize_claim_status("banana", default=None) is None
    assert normalize_claim_status("", default=None) is None


@pytest.mark.parametrize("raw, expected", [
    ("succeeded", "completed"), ("successful", "completed"), ("passed", "completed"),
    ("failure", "failed"), ("errored", "failed"), ("timed out", "failed"),
    ("partially completed", "partial"), ("incomplete", "partial"),
    ("not run", "skipped"), ("pending", "skipped"), ("not completed", "skipped"),
])
def test_normalize_step_status(raw, expected):
    assert normalize_step_status(raw) == expected


def test_claim_verdict_accepts_alternate_claim_keys():
    payload = {**PAYLOAD, "claim_verdicts": [{"statement": "2x speedup", "status": "confirmed"}]}
    raw = _load(f"<repro_report>{json.dumps(payload)}</repro_report>")
    assert raw["claim_verdicts"][0]["claim"] == "2x speedup"
    assert raw["claim_verdicts"][0]["status"] == "reproduced"


# ---------------------------------------------------------------------------
# sub-agent parsing
# ---------------------------------------------------------------------------

class _Backend:
    name = "fake"
    model = "fake-model"

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls: list[dict] = []

    def generate(self, *, system, transcript, tools, max_tokens, on_retry=None):
        self.calls.append({"tools": [t["name"] for t in tools], "transcript": list(transcript)})
        return self._responses.pop(0)


def _text(text, stop="complete"):
    return LLMResponse(text=text, tool_calls=[], stop_reason=stop)


def _tool(call_id, name, args):
    return LLMResponse(text="", tool_calls=[ToolCall(id=call_id, name=name, arguments=args)],
                       stop_reason="tool_calls")


def test_parse_tag_handles_prose_mention():
    text = 'Here is the <verdict> you asked for:\n<verdict>{"status": "reproduced"}</verdict>'
    assert _parse_tag(text, "verdict") == {"status": "reproduced"}


def test_parse_tag_handles_fence_and_trailing_comma():
    text = '<verdict>\n```json\n{"status": "reproduced",}\n```\n</verdict>'
    assert _parse_tag(text, "verdict") == {"status": "reproduced"}


@pytest.mark.parametrize("status, expected", [
    ("reproducible", "reproduced"),
    ("partially_reproducible", "partially_reproduced"),
    ("Reproduced.", "reproduced"),
    ("confirmed", "reproduced"),
    ("refuted", "not_reproduced"),
])
def test_verify_claim_understands_status_aliases(status, expected):
    backend = _Backend([_text(f'<verdict>{json.dumps({"status": status})}</verdict>')])
    out = verify_claim(backend, MagicMock(), claim="2x speedup", evidence_digest="$ bench -> 2.1x")
    assert out["status"] == expected
    assert "_unresolved" not in out


def test_verify_claim_unrecognized_status_is_unresolved_not_a_verdict():
    # A verdict block whose status cannot be read must not overwrite the main
    # run's own verdict with a fabricated not_attempted.
    backend = _Backend([
        _text('<verdict>{"status": "banana", "notes": "?"}</verdict>'),
        _text('<verdict>{"confidence": "high"}</verdict>'),
    ])
    out = verify_claim(backend, MagicMock(), claim="c", evidence_digest="e")
    assert out["_unresolved"] is True


@pytest.mark.parametrize("url", [
    "not found", "N/A - no repository", "none found", "unknown", "", "null",
    "the authors did not release code",
])
def test_find_repository_rejects_non_urls(url):
    backend = _Backend([_text(f"<repository>{json.dumps({'url': url})}</repository>")])
    out = find_repository(backend, MagicMock(), paper_title="T")
    assert out["url"] is None
    assert out["found_via"] == "not found"


@pytest.mark.parametrize("url, expected", [
    ("github.com/owner/repo", "https://github.com/owner/repo"),
    ("https://github.com/o/r.", "https://github.com/o/r"),
    ("<https://github.com/o/r>", "https://github.com/o/r"),
    ("https://gitlab.example.edu/group/proj).", "https://gitlab.example.edu/group/proj"),
])
def test_find_repository_cleans_urls(url, expected):
    backend = _Backend([_text(f"<repository>{json.dumps({'url': url, 'found_via': 'stated in paper'})}</repository>")])
    assert find_repository(backend, MagicMock(), paper_title="T")["url"] == expected


def test_extract_claims_dedupes_caps_and_reads_dict_items():
    claims = [{"claim": "2x speedup on A100"}, "2x  speedup on a100", "90% accuracy on ImageNet"]
    claims += [f"claim number {i} with 1.{i}x gain" for i in range(30)]
    backend = _Backend([_text(f"<claims>{json.dumps({'claims': claims})}</claims>")])
    out = extract_claims(backend, MagicMock(), paper_title="T")
    assert out[0] == "2x speedup on A100"
    assert sum(1 for c in out if "speedup on" in c.lower()) == 1
    assert "90% accuracy on ImageNet" in out
    assert len(out) <= 12
    assert not any(c.startswith("{") for c in out)


def test_subagent_finalizes_when_tool_budget_runs_out():
    # A sub-agent still calling tools on its last iteration used to return an
    # empty text (no block) — the whole sub-agent's work was silently lost.
    session = MagicMock()
    session.dispatch.return_value = '{"content": "pdf text"}'
    backend = _Backend([
        _tool("c1", "read_local_pdf", {"section_hint": "abstract"}),
        _tool("c2", "read_local_pdf", {"section_hint": "results"}),
        _text('<paper_summary>{"problem": "P"}</paper_summary>'),
    ])
    text = run_tool_subagent(
        backend, session, system="s", user="u", allowed_tools=["read_local_pdf"],
        tool_trace=[], label="summarize_paper", max_iterations=2,
        final_prompt="Output the <paper_summary> block now.",
    )
    assert _parse_tag(text, "paper_summary") == {"problem": "P"}
    final_turn = backend.calls[-1]["transcript"][-1]
    assert "Output the <paper_summary> block now." in final_turn.text
    assert final_turn.tool_results  # the last tool results were still delivered


def test_subagent_finalization_ignores_further_tool_calls():
    session = MagicMock()
    session.dispatch.return_value = "{}"
    backend = _Backend([
        _tool("c1", "read_local_pdf", {}),
        _tool("c2", "read_local_pdf", {}),  # still calling tools when asked to finish
    ])
    text = run_tool_subagent(
        backend, session, system="s", user="u", allowed_tools=["read_local_pdf"],
        tool_trace=[], label="x", max_iterations=1, final_prompt="finish",
    )
    assert text == ""
    assert session.dispatch.call_count == 1  # the finalization tool call was never run


def test_subagent_recovers_from_a_reply_cut_off_at_the_output_cap():
    # A long <integrity>/<critique> block truncated at max_tokens parses as
    # nothing; the sub-agent is asked once for a complete, shorter block.
    backend = _Backend([
        _text('<verdict>{"status": "reproduced", "notes": "very long', stop="truncated"),
        _text('<verdict>{"status": "reproduced"}</verdict>'),
    ])
    out = verify_claim(backend, MagicMock(), claim="c", evidence_digest="e")
    assert out["status"] == "reproduced"
    assert "cut off" in backend.calls[-1]["transcript"][-1].text


@pytest.mark.parametrize("suggested, expected", [
    ("Not reproducible.", "not_reproducible"),
    ("partially reproducible", "partially_reproducible"),
    ("inconclusive", "inconclusive"),
    ("banana", ""),
    ("", ""),
])
def test_critique_suggested_verdict_is_normalized(suggested, expected):
    from paper_agent.subagents import critique_report

    block = {"concerns": ["x"], "overstated": True, "suggested_verdict": suggested}
    backend = _Backend([_text(f"<critique>{json.dumps(block)}</critique>")])
    out = critique_report(backend, MagicMock(), report_json="{}")
    assert out["suggested_verdict"] == expected


@pytest.mark.parametrize("text, expected", [
    ("Not found; the only candidate (https://github.com/foo/bar) does not match the paper", None),
    ("none (searched github.com/search?q=fastmatmul)", None),
    ("Could not find an official repo; closest: https://github.com/x/y", None),
    ("https://github.com/search?q=fastmatmul", None),
    ("github.com/topics/matmul", None),
    ("https://github.com/foo/bar (no license file)", "https://github.com/foo/bar"),
    ("Stated in paper: github.com/foo/bar", "https://github.com/foo/bar"),
    ("[repo](https://github.com/foo/bar).", "https://github.com/foo/bar"),
])
def test_clean_repo_url_does_not_return_a_rejected_or_non_repo_url(text, expected):
    assert clean_repo_url(text) == expected
