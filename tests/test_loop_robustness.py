"""Regression tests for the ReproAgent loop, finalization, and review stage.

The scenarios here are the ones that used to lose or fabricate a run's result:

* a single provider hiccup (Gemini ``MALFORMED_FUNCTION_CALL`` -> stop reason
  "other", or a response cut at the token limit) ended the whole run;
* when the iteration cap was hit mid-investigation, the final report was
  requested in a fresh, three-turn conversation with none of the run's evidence,
  so the model invented a verdict;
* when no report could be parsed, the run raised and every gathered command,
  sub-agent finding, and measurement was thrown away;
* review sub-agents worked from partial evidence (no stderr, no files read with
  ``vm_read_file``, a critic that never saw the execution log) and their own
  commands never reached the report.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

import paper_agent.agent as agent_module
from agent_core.checkpoint import Checkpoint, load_checkpoint, save_checkpoint
from agent_core.llm.transcript import LLMResponse, ToolCall, Turn
from paper_agent.agent import (
    ReproAgent,
    _cap_verdict_to_claims,
    _claims_match,
    _evidence_digest,
    _run_fingerprint,
    _title_tokens,
)
from paper_agent.prompts import FINALIZE_MESSAGE
from paper_agent.schema import ClaimVerdict, CommandLogEntry, PaperInfo, ReproReport

NOW = datetime.now(tz=timezone.utc)

VALID = {
    "paper": {"title": "FastMatMul", "authors": ["Jane"]},
    "repository": {"url": "https://github.com/example/fastmatmul", "found_via": "stated in paper",
                   "cloned": True},
    "paper_claims": ["2.5x speedup over NumPy"],
    "claim_verdicts": [{"claim": "2.5x speedup over NumPy", "status": "reproduced",
                        "confidence": "high", "evidence": ["2.4x measured"]}],
    "overall_verdict": "reproducible",
    "confidence": "high",
    "summary": "Built and ran the benchmark; measured 2.4x.",
}
VALID_TEXT = f"<repro_report>{json.dumps(VALID)}</repro_report>"
CONTEXT_FREE_REPAIR_OPENER = "Produce the final <repro_report> JSON for this run."


def _text(text, stop="complete"):
    return LLMResponse(text=text, tool_calls=[], stop_reason=stop)


def _tool(call_id, name="vm_run_command", args=None):
    return LLMResponse(
        text="", tool_calls=[ToolCall(id=call_id, name=name, arguments=args or {"command": "make"})],
        stop_reason="tool_calls",
    )


class Scripted:
    """Main-loop backend: pops scripted responses and records every request."""

    name = "fake"
    model = "fake-model"

    def __init__(self, script):
        self._script = list(script)
        self.requests: list[dict] = []

    def generate(self, *, system, transcript, tools, max_tokens, on_retry=None):
        self.requests.append({
            "transcript": [Turn(role=t.role, text=t.text, tool_calls=list(t.tool_calls),
                                tool_results=list(t.tool_results)) for t in transcript],
            "tools": list(tools),
        })
        return self._script.pop(0)


def _vm_ok(command="make", stdout="ok", stderr="", step=1):
    return json.dumps({"command": command, "cwd": None, "stdout": stdout, "stderr": stderr,
                       "exit_code": 0, "duration_seconds": 1.0, "timestamp": NOW.isoformat(),
                       "success": True, "step_number": step})


def _run(backend, *, max_iterations=200, dispatch=None, checkpoint_path=None, resume=False,
         mode="reproduce"):
    agent = ReproAgent(backend, max_iterations=max_iterations)
    agent.enable_subagents = False
    session = MagicMock()
    session.dispatch.side_effect = dispatch or (lambda name, args: _vm_ok(args.get("command", "")))
    with patch.object(agent_module, "ReproToolSession", return_value=session):
        report = agent.run(
            mode=mode, pdf_path="/nonexistent/paper.pdf", pdf_source="paper.pdf",
            paper_title="FastMatMul", workdir="/w", step_budget=10,
            checkpoint_path=checkpoint_path, resume=resume,
        )
    return report, session


def _user_texts(request) -> list[str]:
    return [t.text for t in request["transcript"] if t.role == "user" and t.text]


# ---------------------------------------------------------------------------
# stop reasons other than "complete"
# ---------------------------------------------------------------------------

def test_other_stop_reason_mid_run_is_nudged_not_fatal():
    backend = Scripted([_tool("c1"), _text("", stop="other"), _tool("c2"), _text(VALID_TEXT)])
    report, session = _run(backend)
    assert report.overall_verdict == "reproducible"
    assert session.dispatch.call_count == 2  # the run continued after the hiccup
    nudge = _user_texts(backend.requests[2])[-1]
    assert "ended unexpectedly" in nudge


def test_tool_calls_stop_reason_without_calls_is_nudged():
    backend = Scripted([_text("", stop="tool_calls"), _text(VALID_TEXT)])
    report, _ = _run(backend)
    assert report.overall_verdict == "reproducible"
    assert len(backend.requests) == 2


def test_truncated_report_is_regenerated_with_full_context():
    cut = '<repro_report>{"paper": {"title": "FastMatMul"}, "overall_verdict": "repro'
    backend = Scripted([_tool("c1"), _text(cut, stop="truncated"), _text(VALID_TEXT)])
    report, _ = _run(backend)
    assert report.overall_verdict == "reproducible"
    last = backend.requests[-1]
    assert "cut off" in _user_texts(last)[-1]
    # The regeneration saw the run's evidence (the tool result), not a bare repair prompt.
    assert any(t.tool_results for t in last["transcript"])
    assert all(r["transcript"][0].text != CONTEXT_FREE_REPAIR_OPENER for r in backend.requests)


def test_planning_text_with_braces_is_nudged_not_treated_as_report():
    plan = 'Next I will run the benchmark with {"batch": 32} and compare to the paper.'
    backend = Scripted([_text(plan), _text(VALID_TEXT)])
    report, _ = _run(backend)
    assert report.overall_verdict == "reproducible"
    assert "<repro_report>" in _user_texts(backend.requests[1])[-1]


def test_nudges_are_bounded():
    backend = Scripted([_text("thinking...")] * 4 + [_text("still nothing")] * 2)
    report, _ = _run(backend)
    # 1 + 3 nudged retries in the loop, then two finalization attempts.
    assert len(backend.requests) == 6
    assert report.overall_verdict == "inconclusive"


# ---------------------------------------------------------------------------
# finalization: the final report is always requested WITH the run's evidence
# ---------------------------------------------------------------------------

def test_iteration_cap_requests_report_with_full_transcript():
    backend = Scripted([_tool("c1"), _tool("c2"), _tool("c3"), _text(VALID_TEXT)])
    report, session = _run(backend, max_iterations=3)
    assert report.overall_verdict == "reproducible"
    final = backend.requests[-1]
    assert final["transcript"][0].text != CONTEXT_FREE_REPAIR_OPENER
    assert sum(1 for t in final["transcript"] if t.tool_results) == 3
    assert FINALIZE_MESSAGE in final["transcript"][-1].text
    assert session.dispatch.call_count == 3


def test_finalization_refuses_stray_tool_calls():
    backend = Scripted([_tool("c1"), _tool("c2"), _tool("c3-stray"), _text(VALID_TEXT)])
    report, session = _run(backend, max_iterations=2)
    assert report.overall_verdict == "reproducible"
    assert session.dispatch.call_count == 2  # the finalization-time tool call never ran
    refusal = backend.requests[-1]["transcript"][-1].tool_results[0].content
    assert "disabled" in refusal


def test_context_free_repair_never_invents_a_missing_report():
    backend = Scripted([_tool("c1"), _tool("c2"), _text("I am still investigating."),
                        _text("Almost there.")])
    report, _ = _run(backend, max_iterations=2)
    assert all(r["transcript"][0].text != CONTEXT_FREE_REPAIR_OPENER for r in backend.requests)
    assert report.overall_verdict == "inconclusive"


def test_unrecoverable_report_yields_fallback_report_with_evidence(tmp_path):
    ckpt = tmp_path / "run.checkpoint.json"
    backend = Scripted([_tool("c1", args={"command": "python bench.py"}),
                        _tool("c2", args={"command": "python eval.py"}),
                        _text("no report"), _text("still no report")])
    report, _ = _run(backend, max_iterations=2, checkpoint_path=str(ckpt))
    assert report.overall_verdict == "inconclusive"
    assert report.confidence == "low"
    assert any("did not produce" in b for b in report.blockers)
    assert [e.command for e in report.execution_log] == ["python bench.py", "python eval.py"]
    # The checkpoint is kept so `--resume` can retry just the final report.
    assert ckpt.exists()


def test_repair_backend_error_degrades_to_fallback():
    class Flaky(Scripted):
        def generate(self, **kwargs):
            if not self._script:
                raise RuntimeError("API down")
            return super().generate(**kwargs)

    malformed = '<repro_report>{"overall_verdict": "reproducible" "summary": "x"}</repro_report>'
    report, _ = _run(Flaky([_text(malformed)]))
    assert report.overall_verdict == "inconclusive"


def test_successful_run_clears_checkpoint(tmp_path):
    ckpt = tmp_path / "run.checkpoint.json"
    _run(Scripted([_tool("c1"), _text(VALID_TEXT)]), checkpoint_path=str(ckpt))
    assert not ckpt.exists()


# ---------------------------------------------------------------------------
# step budget
# ---------------------------------------------------------------------------

def test_step_budget_exhaustion_triggers_wrap_up():
    exhausted = json.dumps({"error": "step_budget_exceeded", "steps_used": 10, "budget": 10})
    backend = Scripted([_tool("c1"), _text(VALID_TEXT)])
    report, _ = _run(backend, dispatch=lambda name, args: exhausted)
    assert report.overall_verdict == "reproducible"
    wrap = backend.requests[1]["transcript"][-1].text
    assert "budget" in wrap.lower() and "<repro_report>" in wrap


def test_resume_restores_vm_steps_used(tmp_path):
    ckpt = tmp_path / "run.checkpoint.json"
    trace = [
        {"tool": "vm_run_command", "input": {"command": f"c{i}"}, "output": _vm_ok(f"c{i}", step=i)}
        for i in range(1, 4)
    ] + [{"tool": "vm_run_command", "input": {"command": "x"},
          "output": json.dumps({"error": "step_budget_exceeded"})}]
    fingerprint = _run_fingerprint("reproduce", "paper.pdf", None, "")
    save_checkpoint(str(ckpt), Checkpoint(
        transcript=[Turn(role="user", text="start")], tool_trace=trace, iteration=1,
        wrap_up_sent=False, last_text="", fingerprint=fingerprint,
    ))
    _, session = _run(Scripted([_text(VALID_TEXT)]), checkpoint_path=str(ckpt), resume=True)
    session.vm.restore_steps_used.assert_called_once_with(3)


def test_fingerprint_depends_on_pdf_content(tmp_path):
    a = agent_module._file_digest(_write(tmp_path / "a.pdf", b"%PDF paper A"))
    b = agent_module._file_digest(_write(tmp_path / "b.pdf", b"%PDF paper B"))
    assert a and b and a != b
    assert _run_fingerprint("reproduce", "paper.pdf", None, a) != _run_fingerprint(
        "reproduce", "paper.pdf", None, b)
    assert agent_module._file_digest(str(tmp_path / "missing.pdf")) == ""


def _write(path, data: bytes) -> str:
    path.write_bytes(data)
    return str(path)


# ---------------------------------------------------------------------------
# evidence digest
# ---------------------------------------------------------------------------

def _entry(i, cmd, stdout="", stderr="", exit_code=0):
    return CommandLogEntry(command=cmd, stdout=stdout, stderr=stderr, exit_code=exit_code,
                           duration_seconds=1.0, timestamp=NOW, success=exit_code == 0,
                           step_number=i)


def _report(**kw):
    base = dict(mode="reproduce_deep", paper=PaperInfo(title="T"), timestamp=NOW, agent_model="m")
    base.update(kw)
    return ReproReport(**base)


def test_digest_includes_stderr_even_when_stdout_present():
    report = _report(execution_log=[
        _entry(1, "python bench.py", stdout="loading model...", stderr="INFO throughput 2.31x"),
    ])
    digest = _evidence_digest(report)
    assert "loading model" in digest and "2.31x" in digest


def test_digest_keeps_the_tail_of_long_output():
    noisy = "\n".join(f"epoch {i} loss 0.{i}" for i in range(400)) + "\nFINAL accuracy 91.3%"
    digest = _evidence_digest(_report(execution_log=[_entry(1, "python train.py", stdout=noisy)]))
    assert "FINAL accuracy 91.3%" in digest


def test_digest_includes_files_read_with_vm_read_file():
    trace = [
        {"tool": "vm_run_command", "input": {"command": "python bench.py"},
         "output": _vm_ok("python bench.py", stdout="done")},
        {"tool": "vm_read_file", "input": {"remote_path": "repo/results/metrics.json"},
         "output": json.dumps({"content": '{"speedup": 2.07}', "remote_path": "repo/results/metrics.json"})},
    ]
    digest = _evidence_digest(_report(), trace)
    assert "python bench.py" in digest
    assert "repo/results/metrics.json" in digest and "2.07" in digest


# ---------------------------------------------------------------------------
# review stage (sub-agents enabled)
# ---------------------------------------------------------------------------

_AUDIT = "evaluation-integrity auditor"
_VERIFY = "reproduction adjudicator"
_CRITIC = "reproducibility-report reviewer"


class ReviewBackend:
    """Routes sub-agent prompts; the main loop runs a short scripted session."""

    name = "fake"
    model = "fake-model"

    def __init__(self, main, verdicts=None, audit_commands=("grep -rn 2.1x repo",)):
        self._main = list(main)
        self._verdicts = verdicts or {}
        self._audit_commands = list(audit_commands)
        self._lock = threading.Lock()
        self.prompts: dict[str, list[str]] = {}

    def generate(self, *, system, transcript, tools, max_tokens, on_retry=None):
        user = transcript[0].text if transcript else ""
        with self._lock:
            for key, marker in (("audit", _AUDIT), ("verify", _VERIFY), ("critic", _CRITIC)):
                if marker in system:
                    self.prompts.setdefault(key, []).append(user)
            if _AUDIT in system:
                if self._audit_commands and not any(t.tool_results for t in transcript[-1:]):
                    cmd = self._audit_commands.pop(0)
                    return _tool("audit-1", "vm_run_command", {"command": cmd})
                return _text('<integrity>{"concerns": [], "overall_assessment": "Looks straight.",'
                             ' "scope_note": "grep only"}</integrity>')
            if _VERIFY in system:
                status = next((s for c, s in self._verdicts.items() if c in user), "reproduced")
                return _text(f'<verdict>{json.dumps({"status": status, "confidence": "high"})}</verdict>')
            if _CRITIC in system:
                return _text('<critique>{"concerns": ["checked"], "overstated": false}</critique>')
            if "specialist" in system:
                return _text("no structured output")
            return self._main.pop(0)


def _review_dispatch(name, args):
    if name == "vm_run_command":
        cmd = args.get("command", "")
        return _vm_ok(cmd, stdout="loading...", stderr="INFO speedup 2.1x over baseline")
    if name == "vm_read_file":
        return json.dumps({"content": '{"speedup": 2.07}', "remote_path": args.get("remote_path")})
    return '{"ok": true}'


def _run_review(backend, mode="reproduce_deep", workdir="/w/repro_workspace"):
    session = MagicMock()
    session.dispatch.side_effect = _review_dispatch
    with patch.object(agent_module, "ReproToolSession", return_value=session) as ctor:
        report = ReproAgent(backend).run(
            mode=mode, pdf_path="/nonexistent.pdf", pdf_source="p.pdf", paper_title="T",
            workdir=workdir, step_budget=10,
        )
    return report, session, ctor


def _main_script(payload):
    return [
        _tool("m1", "vm_run_command", {"command": "python bench.py"}),
        _tool("m2", "vm_read_file", {"remote_path": "repo/results/metrics.json"}),
        _text(f"<repro_report>{json.dumps(payload)}</repro_report>"),
    ]


def test_session_receives_workdir():
    _, _, ctor = _run_review(ReviewBackend(_main_script(VALID)))
    assert ctor.call_args.kwargs["workdir"] == "/w/repro_workspace"


def test_auditor_is_told_the_workdir_and_gets_a_step_allowance():
    backend = ReviewBackend(_main_script(VALID))
    _, session, _ = _run_review(backend)
    assert "/w/repro_workspace" in backend.prompts["audit"][0]
    session.vm.ensure_remaining_steps.assert_called_once()


def test_adjudicators_see_stderr_and_read_file_evidence():
    backend = ReviewBackend(_main_script(VALID))
    _run_review(backend)
    prompt = backend.prompts["verify"][0]
    assert "2.1x over baseline" in prompt  # printed to stderr
    assert "2.07" in prompt  # read with vm_read_file


def test_review_subagent_commands_reach_the_report():
    backend = ReviewBackend(_main_script(VALID))
    report, _, _ = _run_review(backend)
    commands = [(e.command, e.source) for e in report.execution_log]
    assert ("python bench.py", "") in commands
    assert ("grep -rn 2.1x repo", "audit_integrity") in commands
    assert any(e.get("subagent") == "audit_integrity" for e in report.tool_trace)
    assert all("output" not in e for e in report.tool_trace)


def test_critic_sees_compact_report_and_execution_evidence():
    payload = {**VALID, "blockers": ["GPU missing: the 8xA100 run was skipped"]}
    backend = ReviewBackend(_main_script(payload))
    _run_review(backend, mode="reproduce")
    prompt = backend.prompts["critic"][0]
    assert "GPU missing" in prompt
    assert "python bench.py" in prompt and "2.1x over baseline" in prompt
    assert '"tool_trace"' not in prompt and '"execution_log"' not in prompt


def test_deep_mode_overall_verdict_capped_by_adjudicated_claims():
    backend = ReviewBackend(_main_script(VALID), verdicts={"2.5x speedup": "not_reproduced"})
    report, _, _ = _run_review(backend)
    assert report.claim_verdicts[0].status == "not_reproduced"
    assert report.overall_verdict == "not_reproducible"
    assert any("capped" in c for c in report.self_critique)


def test_reproduce_mode_verdict_is_not_capped():
    payload = {**VALID, "claim_verdicts": [{"claim": "2.5x speedup over NumPy",
                                            "status": "not_attempted"}]}
    report, _, _ = _run_review(ReviewBackend(_main_script(payload)), mode="reproduce")
    assert report.overall_verdict == "reproducible"


def _verdicts(*statuses):
    return [ClaimVerdict(claim=f"claim {i}", status=s) for i, s in enumerate(statuses)]


def test_cap_verdict_rules():
    cases = [
        ("reproducible", ("reproduced", "reproduced"), "reproducible"),
        ("reproducible", ("reproduced", "not_attempted"), "partially_reproducible"),
        ("reproducible", ("partially_reproduced",), "partially_reproducible"),
        ("reproducible", ("not_reproduced", "not_attempted"), "not_reproducible"),
        ("partially_reproducible", ("not_attempted", "not_attempted"), "inconclusive"),
        ("not_reproducible", ("reproduced",), "not_reproducible"),  # never upgrades
        ("inconclusive", ("reproduced",), "inconclusive"),
    ]
    for overall, statuses, expected in cases:
        report = _report(overall_verdict=overall, claim_verdicts=_verdicts(*statuses))
        _cap_verdict_to_claims(report)
        assert report.overall_verdict == expected, (overall, statuses)
    empty = _report(overall_verdict="reproducible")
    assert _cap_verdict_to_claims(empty) is None
    assert empty.overall_verdict == "reproducible"


FASTMATMUL = "FastMatMul: A Faster Matrix Multiplication Kernel"


def test_claims_match_requires_same_numbers_and_strong_overlap():
    assert _claims_match("FastMatMul achieves a 2.5x speedup over NumPy on 1024x1024",
                         "2.5x speedup over NumPy on 1024x1024 matmul", _title_tokens(FASTMATMUL))
    assert _claims_match("2x Speedup on A100.", "2x speedup on a100")
    assert not _claims_match("2.5x speedup over NumPy on 1024x1024",
                             "1.8x speedup over NumPy on 4096x4096")
    assert not _claims_match("2.5x speedup on GPU", "2.5x speedup on CPU")
    assert not _claims_match("90% top-1 accuracy on ImageNet", "3x lower training cost")


def test_verify_claims_matches_paraphrased_prior():
    class NoVerdict:
        name = "fake"
        model = "m"

        def generate(self, **kwargs):
            return _text("no verdict")

    agent = ReproAgent(NoVerdict())
    report = _report(
        paper=PaperInfo(title=FASTMATMUL),
        paper_claims=["2.5x speedup over NumPy on 1024x1024 matmul"],
        claim_verdicts=[ClaimVerdict(claim="FastMatMul achieves a 2.5x speedup over NumPy on 1024x1024",
                                     status="reproduced", confidence="high", evidence=["2.4x"])],
    )
    agent._verify_claims(MagicMock(), report, [])
    assert len(report.claim_verdicts) == 1
    assert report.claim_verdicts[0].status == "reproduced"
    assert report.claim_verdicts[0].evidence == ["2.4x"]


def test_verify_claims_keeps_main_verdicts_for_unlisted_claims():
    backend = ReviewBackend([], verdicts={"Memory use": "partially_reproduced"})
    agent = ReproAgent(backend)
    report = _report(
        paper_claims=["2.5x speedup over NumPy"],
        claim_verdicts=[ClaimVerdict(claim="Memory use drops by 40%", status="reproduced")],
    )
    agent._verify_claims(MagicMock(), report, [])
    claims = [v.claim for v in report.claim_verdicts]
    assert claims == ["2.5x speedup over NumPy", "Memory use drops by 40%"]
    assert report.claim_verdicts[1].status == "partially_reproduced"
    assert "Memory use drops by 40%" in report.paper_claims


def test_merge_prep_dedupes_near_duplicate_claims():
    agent = ReproAgent(ReviewBackend([]))
    report = _report(paper_claims=["2x Speedup on A100."])
    agent._merge_prep(report, {"claims": ["2x speedup on a100", "40% less memory"]})
    assert report.paper_claims == ["2x Speedup on A100.", "40% less memory"]


def test_claims_match_rejects_claims_differing_in_a_key_word():
    assert not _claims_match("Training throughput improves by 2x on 8 GPUs",
                             "Inference throughput improves by 2x on 8 GPUs")
    assert not _claims_match("claim A", "claim B")


def test_claims_match_keeps_claims_with_extra_scope_apart():
    # A word only one claim has is extra scope, not a paraphrase.
    title = _title_tokens("FastMatMul: A Faster Matrix Multiplication Kernel")
    assert not _claims_match("2x speedup over NumPy on GPU",
                             "2x speedup over NumPy on CPU and GPU", title)
    assert not _claims_match("2.5x speedup over NumPy",
                             "FastMatMul achieves a 2.5x speedup over NumPy on large matrices", title)
    # The method's name (from the title), a plural, or a restating verb is not scope.
    assert _claims_match("FastMatMul delivers a 2.1x speedup over the baseline",
                         "2.1x speedup over the baseline", title)
    assert _claims_match("2x speedup on 8 GPUs", "2x speedup on 8 GPU")
    assert not _claims_match("FastMatMul delivers a 2.1x speedup over the baseline",
                             "2.1x speedup over the baseline")  # no title: name unknown


@pytest.mark.parametrize("a, b", [
    ("Model X outperforms BERT on GLUE", "Model X outperforms BERT on SuperGLUE"),
    ("90% accuracy on MNIST", "90% accuracy on Fashion-MNIST"),
    ("85% top-1 accuracy on ImageNet", "85% top-1 accuracy on ImageNet-21k"),
    ("2x faster training on 8 GPUs", "2x faster pretraining on 8 GPUs"),
    ("Training takes 2 hours on 8 GPUs", "Training takes 8 hours on 2 GPUs"),
])
def test_claims_match_rejects_compounds_and_swapped_numbers(a, b):
    assert not _claims_match(a, b)


@pytest.mark.parametrize("a, b, title", [
    ("on 8 GPUs, a 2x speed-up", "2x speedup on 8 GPUs", ""),
    ("This method reaches a 2x speedup", "2x speedup", ""),
    ("Llama 2 reaches 70% on MMLU", "70% on MMLU", "Llama 2: Open Foundation and Fine-Tuned Chat Models"),
])
def test_claims_match_tolerates_wording(a, b, title):
    assert _claims_match(a, b, _title_tokens(title))


def test_verify_claims_assigns_exact_restatements_before_paraphrases():
    class NoVerdict:
        name = "fake"
        model = "m"

        def generate(self, **kwargs):
            return _text("no verdict")

    report = _report(
        paper=PaperInfo(title=FASTMATMUL),
        paper_claims=["FastMatMul: 2x speedup on 8 GPUs", "2x speedup on 8 GPUs"],
        claim_verdicts=[
            ClaimVerdict(claim="2x speedup on 8 GPUs", status="not_reproduced"),
            ClaimVerdict(claim="FastMatMul: 2x speedup on 8 GPUs", status="reproduced"),
        ],
    )
    ReproAgent(NoVerdict())._verify_claims(MagicMock(), report, [])
    # The first verdict paraphrase-matches the first claim, but names the second exactly.
    assert {v.claim: v.status for v in report.claim_verdicts} == {
        "FastMatMul: 2x speedup on 8 GPUs": "reproduced",
        "2x speedup on 8 GPUs": "not_reproduced",
    }


def test_digest_keeps_outputs_and_its_budget_on_a_long_run():
    trace = []
    for i in range(110):
        cmd = (f"cd artifact && python scripts/run_experiment.py --config configs/exp_{i:03d}.yaml "
               f"--seed {i} --out results/{i}")
        out = "MEASURED 2.07x speedup" if i == 109 else f"step {i} ok"
        trace.append({"tool": "vm_run_command", "input": {"command": cmd}, "output": json.dumps(
            {"command": cmd, "exit_code": 0, "stdout": out, "stderr": "", "step_number": i + 1})})
    digest = _evidence_digest(_report(), trace, max_chars=10000)
    # The one-line trace of 110 commands no longer crowds out every output.
    assert "MEASURED 2.07x" in digest
    assert "earlier step(s) omitted" in digest
    assert len(digest) <= 10000


def test_merge_prep_keeps_a_broader_extracted_claim():
    agent = ReproAgent(ReviewBackend([]))
    report = _report(paper_claims=["2x speedup over NumPy on GPU"])
    agent._merge_prep(report, {"claims": ["2x speedup over NumPy on CPU and GPU"]})
    assert report.paper_claims == ["2x speedup over NumPy on GPU",
                                   "2x speedup over NumPy on CPU and GPU"]


def test_verify_claims_does_not_lend_a_narrow_verdict_to_a_broader_claim():
    backend = ReviewBackend([], verdicts={"CPU and GPU": "partially_reproduced"})
    agent = ReproAgent(backend)
    report = _report(
        paper_claims=["2x speedup over NumPy on CPU and GPU"],
        claim_verdicts=[ClaimVerdict(claim="2x speedup over NumPy on GPU", status="reproduced")],
    )
    agent._verify_claims(MagicMock(), report, [])
    statuses = {v.claim: v.status for v in report.claim_verdicts}
    # Both are adjudicated: the GPU result does not stand in for the CPU+GPU claim.
    assert statuses == {"2x speedup over NumPy on CPU and GPU": "partially_reproduced",
                        "2x speedup over NumPy on GPU": "reproduced"}


def test_report_written_alongside_vm_disconnect_is_kept():
    # The wrap-up prompt asks the model to disconnect and report; doing both in
    # one turn, then saying "Done.", used to discard the report.
    closing = LLMResponse(text=VALID_TEXT,
                          tool_calls=[ToolCall(id="d1", name="vm_disconnect", arguments={})],
                          stop_reason="tool_calls")
    backend = Scripted([_tool("c1"), closing, _text("Done.")])
    report, _ = _run(backend)
    assert report.overall_verdict == "reproducible"
    assert len(backend.requests) == 3  # no nudges, no finalization round-trips


def test_report_before_more_experiments_is_superseded():
    early = LLMResponse(text=VALID_TEXT,
                        tool_calls=[ToolCall(id="r1", name="vm_run_command",
                                             arguments={"command": "python more.py"})],
                        stop_reason="tool_calls")
    final = {**VALID, "overall_verdict": "partially_reproducible", "summary": "Second run differed."}
    backend = Scripted([early, _text("Thinking."),
                        _text(f"<repro_report>{json.dumps(final)}</repro_report>")])
    report, _ = _run(backend)
    assert report.overall_verdict == "partially_reproducible"
