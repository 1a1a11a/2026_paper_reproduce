"""Tests for the Markdown/JSON report formatters."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from paper_agent.report import format_json, format_markdown
from paper_agent.schema import (
    ClaimVerdict,
    CommandLogEntry,
    EnvironmentPlan,
    IntegrityConcern,
    PaperInfo,
    PaperSummary,
    PlanStep,
    RepoInfo,
    ReproReport,
)


def _report(**overrides) -> ReproReport:
    base = dict(
        mode="reproduce",
        paper=PaperInfo(title="FastMatMul", authors=["Jane"], source="paper.pdf"),
        repository=RepoInfo(
            url="https://github.com/example/fastmatmul",
            found_via="stated in paper",
            cloned=True,
            commit="abc123",
            license_spdx="MIT",
        ),
        overall_verdict="partially_reproducible",
        confidence="medium",
        summary="We reproduced one of two claims.",
        paper_claims=["2.5x speedup", "linear scaling to 64 cores"],
        evaluation_plan=[
            PlanStep(step="clone and build", status="completed", detail="ok"),
            PlanStep(step="scaling experiment", status="failed", detail="needs 64-core machine"),
        ],
        claim_verdicts=[
            ClaimVerdict(claim="2.5x speedup", status="reproduced", confidence="high",
                         evidence=["2.4x measured"], notes="within tolerance"),
            ClaimVerdict(claim="linear scaling", status="not_attempted", confidence="low",
                         evidence=[], notes="no 64-core machine"),
        ],
        reproduction_steps=["git clone ...", "python run_benchmark.py"],
        environment={"os": "Linux", "python": "3.11"},
        blockers=["No 64-core machine available."],
        recommendations=["Provide a smaller scaling config."],
        execution_log=[
            CommandLogEntry(command="python run_benchmark.py", stdout="2.4x", stderr="",
                            exit_code=0, duration_seconds=2.0,
                            timestamp=datetime.now(tz=timezone.utc), success=True, step_number=1),
            CommandLogEntry(command="python scale.py", stdout="", stderr="OOM: needs 64 cores",
                            exit_code=1, duration_seconds=0.5,
                            timestamp=datetime.now(tz=timezone.utc), success=False, step_number=2),
        ],
        timestamp=datetime.now(tz=timezone.utc),
        agent_model="fake-model",
    )
    base.update(overrides)
    return ReproReport(**base)


def test_markdown_contains_key_sections():
    md = format_markdown(_report())
    assert "# Reproducibility Report" in md
    assert "FastMatMul" in md
    assert "Partially Reproducible" in md
    assert "## Repository" in md
    assert "## Paper Claims" in md
    assert "## Evaluation Plan & Execution" in md
    assert "## Claim-by-Claim Verdicts" in md
    assert "## Reproduction Steps Followed" in md
    assert "## Blockers" in md
    assert "## Recommendations" in md
    assert "## Execution Log" in md
    # Failed command detail is surfaced.
    assert "needs 64 cores" in md


def test_markdown_handles_empty_optional_sections():
    minimal = _report(
        paper_claims=[], evaluation_plan=[], claim_verdicts=[], reproduction_steps=[],
        environment={}, blockers=[], recommendations=[], execution_log=[],
    )
    md = format_markdown(minimal)
    assert "# Reproducibility Report" in md
    assert "## Paper Claims" not in md  # omitted when empty
    assert md.endswith("\n")


def test_markdown_escapes_pipes_and_backticks_in_cells():
    report = _report(
        evaluation_plan=[PlanStep(step="run a|b pipeline", status="completed", detail="ok")],
        claim_verdicts=[
            ClaimVerdict(claim="throughput a|b", status="reproduced", confidence="high",
                         evidence=[], notes="")
        ],
        execution_log=[
            CommandLogEntry(command="cat x | grep `foo`", stdout="", stderr="",
                            exit_code=0, duration_seconds=1.0,
                            timestamp=datetime.now(tz=timezone.utc), success=True, step_number=1),
        ],
    )
    md = format_markdown(report)
    # Pipes in table cells are escaped so the table isn't broken.
    assert "\\|" in md
    assert "run a|b pipeline" not in md  # the raw unescaped form must not appear
    # A command containing a backtick is fenced with double backticks.
    assert "``" in md


def test_markdown_renders_paper_summary():
    report = _report(paper_summary=PaperSummary(
        problem="the core problem", approach="the proposed approach",
        key_results=["2.5x faster than X"], artifact_scope="covers the kernel only",
    ))
    md = format_markdown(report)
    assert "## Paper Summary" in md
    assert "the core problem" in md
    assert "2.5x faster than X" in md
    assert "covers the kernel only" in md


def test_markdown_omits_paper_summary_when_absent():
    assert "## Paper Summary" not in format_markdown(_report())


def test_markdown_renders_environment_plan_and_self_critique():
    report = _report(
        environment_plan=EnvironmentPlan(
            install_steps=["pip install -r requirements.txt"], run_command="python run.py",
            quick_test="pytest -q", key_scripts=["bench.py"], hardware="1 GPU", notes="needs data",
        ),
        self_critique=["The license was never actually checked."],
    )
    md = format_markdown(report)
    assert "## Environment Plan (from repo inspection)" in md
    assert "pip install -r requirements.txt" in md
    assert "python run.py" in md
    assert "## Self-Critique" in md
    assert "license was never actually checked" in md


def test_markdown_omits_new_sections_when_absent():
    md = format_markdown(_report(environment_plan=None, self_critique=[]))
    assert "## Environment Plan" not in md
    assert "## Self-Critique" not in md


def test_markdown_mode_labels():
    assert "Reproduce-Deep" in format_markdown(_report(mode="reproduce_deep"))
    assert "follow repo instructions" in format_markdown(_report(mode="reproduce"))


def test_json_roundtrips():
    payload = json.loads(format_json(_report()))
    assert payload["overall_verdict"] == "partially_reproducible"
    assert payload["repository"]["url"] == "https://github.com/example/fastmatmul"
    assert len(payload["claim_verdicts"]) == 2
    assert len(payload["execution_log"]) == 2


def test_markdown_renders_integrity_audit():
    report = _report(
        integrity_assessment="Headline speedup is re-plotted from committed data. (Scope: static-only)",
        integrity_concerns=[
            IntegrityConcern(
                category="hardcoded_or_cached_results", severity="high", confidence="high",
                description="plot.py re-plots a committed results.csv instead of recomputing",
                evidence=["scripts/plot.py:12"], affected_claims=["2.5x speedup"],
            ),
        ],
    )
    md = format_markdown(report)
    assert "## Evaluation Integrity Audit" in md
    assert "hardcoded_or_cached_results" in md
    assert "re-plots a committed results.csv" in md
    assert "scripts/plot.py:12" in md


def test_markdown_omits_integrity_section_when_clean():
    md = format_markdown(_report())
    assert "Evaluation Integrity Audit" not in md


def _failed(**kw) -> CommandLogEntry:
    base = dict(command="python train.py", stdout="", stderr="", exit_code=1,
                duration_seconds=1.0, timestamp=datetime.now(tz=timezone.utc),
                success=False, step_number=3)
    base.update(kw)
    return CommandLogEntry(**base)


def test_failed_command_shows_the_end_of_a_long_traceback():
    traceback = "Traceback (most recent call last):\n" + "  frame\n" * 400
    traceback += "ModuleNotFoundError: No module named 'torch'"
    md = format_markdown(_report(execution_log=[_failed(stderr=traceback)]))
    # The exception line is at the end; a head-only preview would cut it off.
    assert "No module named 'torch'" in md
    assert "earlier output truncated" in md


def test_failed_command_without_stderr_shows_stdout():
    md = format_markdown(_report(execution_log=[_failed(stdout="make: *** [all] Error 2")]))
    assert "make: *** [all] Error 2" in md
    assert "no stderr" in md


def test_failure_output_with_backticks_cannot_break_the_code_fence():
    md = format_markdown(_report(execution_log=[_failed(stderr="bad ``` fence\nmore")]))
    body = md.split("### Failed Command Details", 1)[1]
    assert "````\nbad ``` fence\nmore\n````" in body


def test_execution_log_names_the_sub_agent_that_ran_a_command():
    entry = _failed(command="grep -rn seed .", source="audit_integrity", success=True, exit_code=0)
    md = format_markdown(_report(execution_log=[entry]))
    assert "integrity auditor" in md
