"""Render a ReproReport as Markdown or JSON."""

from __future__ import annotations

import re

from paper_agent.schema import ClaimVerdict, PlanStep, ReproReport

_CHECK = "✓"
_CROSS = "✗"

_MODE_LABELS = {
    "reproduce": "Reproduce (follow repo instructions)",
    "reproduce_deep": "Reproduce-Deep (verify paper claims)",
}
_VERDICT_LABELS = {
    "reproducible": "Reproducible",
    "partially_reproducible": "Partially Reproducible",
    "not_reproducible": "Not Reproducible",
    "inconclusive": "Inconclusive",
}
_VERDICT_ICON = {
    "reproducible": "✅",
    "partially_reproducible": "🟡",
    "not_reproducible": "❌",
    "inconclusive": "⚪",
}
_CLAIM_STATUS_LABELS = {
    "reproduced": "Reproduced",
    "partially_reproduced": "Partially",
    "not_reproduced": "Not Reproduced",
    "not_attempted": "Not Attempted",
}
_STEP_STATUS_ICON = {
    "completed": _CHECK,
    "failed": _CROSS,
    "partial": "◐",
    "skipped": "–",
}


def _cell(text: object, limit: int = 0) -> str:
    """Escape free text for a Markdown table cell (pipes + newlines break tables)."""
    out = str(text).replace("\n", " ").strip()
    if limit and len(out) > limit:
        out = out[: limit - 3].rstrip() + "..."
    return out.replace("\\", "\\\\").replace("|", "\\|")


def _code(text: object, limit: int = 0) -> str:
    """Render text as inline code, safe inside a table cell.

    Backticks would break the code span and pipes would break the table, so
    fence with double backticks when a backtick is present and escape pipes.
    """
    out = str(text).replace("\n", " ").strip()
    if limit and len(out) > limit:
        out = out[: limit - 3].rstrip() + "..."
    out = out.replace("|", "\\|")
    if "`" in out:
        return f"`` {out} ``"
    return f"`{out}`"


def _repo_section(report: ReproReport) -> str:
    repo = report.repository
    lines = ["## Repository", ""]
    if repo.url:
        lines.append(f"- **URL:** {repo.url}")
    else:
        lines.append("- **URL:** (none found)")
    if repo.found_via:
        lines.append(f"- **Found via:** {repo.found_via}")
    lines.append(f"- **Cloned & inspected:** {'yes' if repo.cloned else 'no'}")
    if repo.commit:
        lines.append(f"- **Commit evaluated:** `{repo.commit}`")
    if repo.license_spdx:
        lines.append(f"- **License:** {repo.license_spdx}")
    lines.append("")
    return "\n".join(lines)


def _paper_summary_section(report: ReproReport) -> str:
    ps = report.paper_summary
    if ps is None:
        return ""
    lines = ["## Paper Summary", ""]
    if ps.problem:
        lines += [f"**Problem:** {ps.problem}", ""]
    if ps.approach:
        lines += [f"**Approach:** {ps.approach}", ""]
    if ps.key_results:
        lines.append("**Key results claimed:**")
        lines += [f"- {r}" for r in ps.key_results]
        lines.append("")
    if ps.artifact_scope:
        lines += [f"**Artifact scope:** {ps.artifact_scope}", ""]
    return "\n".join(lines)


def _environment_plan_section(report: ReproReport) -> str:
    ep = report.environment_plan
    if ep is None:
        return ""
    lines = ["## Environment Plan (from repo inspection)", ""]
    if ep.install_steps:
        lines.append("**Install:**")
        lines += ["```bash", *ep.install_steps, "```"]
    if ep.run_command:
        lines += [f"**Run:** `{ep.run_command}`", ""]
    if ep.quick_test:
        lines += [f"**Quick test:** `{ep.quick_test}`", ""]
    if ep.key_scripts:
        lines.append("**Key result scripts:**")
        lines += [f"- {s}" for s in ep.key_scripts]
        lines.append("")
    if ep.dependencies:
        lines += [f"**Dependencies:** {', '.join(ep.dependencies)}", ""]
    if ep.hardware:
        lines += [f"**Hardware:** {ep.hardware}", ""]
    if ep.notes:
        lines += [f"**Notes:** {ep.notes}", ""]
    return "\n".join(lines)


def _integrity_section(report: ReproReport) -> str:
    concerns = report.integrity_concerns
    if not concerns and not report.integrity_assessment:
        return ""
    lines = [
        "## Evaluation Integrity Audit",
        "",
        "_Adversarial pass hunting for unspoken evaluation shortcuts:_",
        "",
    ]
    if report.integrity_assessment:
        lines += [f"**Assessment:** {report.integrity_assessment}", ""]
    if not concerns:
        lines += ["No evaluation-integrity concerns were identified.", ""]
        return "\n".join(lines)

    lines += [
        f"**Concerns flagged:** {len(concerns)}",
        "",
        "| Category | Severity | Confidence | Concern |",
        "|----------|----------|------------|---------|",
    ]
    for c in concerns:
        lines.append(
            f"| {_cell(c.category)} | {c.severity.capitalize()} | "
            f"{c.confidence.capitalize()} | {_cell(c.description, 80)} |"
        )
    lines.append("")
    for i, c in enumerate(concerns, start=1):
        lines += [
            f"### {i}. {c.category} — {c.severity.capitalize()} severity, "
            f"{c.confidence.capitalize()} confidence",
            "",
            c.description,
            "",
        ]
        if c.evidence:
            lines.append("**Evidence:**")
            lines += [f"- {item}" for item in c.evidence]
            lines.append("")
        if c.affected_claims:
            lines.append("**Affected claims:**")
            lines += [f"- {item}" for item in c.affected_claims]
            lines.append("")
    return "\n".join(lines)


def _self_critique_section(report: ReproReport) -> str:
    if not report.self_critique:
        return ""
    lines = [
        "## Self-Critique",
        "",
        "_Independent honesty/completeness review of this report:_",
        "",
    ]
    lines += [f"- {c}" for c in report.self_critique]
    lines.append("")
    return "\n".join(lines)


def _claims_section(report: ReproReport) -> str:
    if not report.paper_claims:
        return ""
    lines = ["## Paper Claims", ""]
    for claim in report.paper_claims:
        lines.append(f"- {claim}")
    lines.append("")
    return "\n".join(lines)


def _plan_row(step: PlanStep) -> str:
    icon = _STEP_STATUS_ICON.get(step.status, "–")
    return f"| {icon} | {_cell(step.step, 70)} | {_cell(step.detail, 90)} |"


def _plan_section(report: ReproReport) -> str:
    if not report.evaluation_plan:
        return ""
    lines = [
        "## Evaluation Plan & Execution",
        "",
        "| | Step | Outcome |",
        "|---|------|---------|",
    ]
    lines += [_plan_row(step) for step in report.evaluation_plan]
    lines.append("")
    return "\n".join(lines)


def _claim_verdict_section(verdict: ClaimVerdict) -> str:
    label = _CLAIM_STATUS_LABELS.get(verdict.status, verdict.status)
    lines = [
        f"### {label} — {verdict.confidence.capitalize()} confidence",
        "",
        f"> {verdict.claim}",
        "",
    ]
    if verdict.evidence:
        lines.append("**Evidence:**")
        lines += [f"- {item}" for item in verdict.evidence]
        lines.append("")
    if verdict.notes:
        lines.append(f"**Notes:** {verdict.notes}")
        lines.append("")
    return "\n".join(lines)


def _claim_verdicts_section(report: ReproReport) -> str:
    if not report.claim_verdicts:
        return ""
    lines = ["## Claim-by-Claim Verdicts", ""]
    # Summary table first.
    lines += ["| Claim | Status | Confidence |", "|-------|--------|------------|"]
    for verdict in report.claim_verdicts:
        status = _CLAIM_STATUS_LABELS.get(verdict.status, verdict.status)
        lines.append(
            f"| {_cell(verdict.claim, 70)} | {status} | {verdict.confidence.capitalize()} |"
        )
    lines.append("")
    for verdict in report.claim_verdicts:
        lines.append(_claim_verdict_section(verdict))
    return "\n".join(lines)


def _reproduction_steps_section(report: ReproReport) -> str:
    if not report.reproduction_steps:
        return ""
    lines = ["## Reproduction Steps Followed", "", "```bash"]
    lines += [str(step) for step in report.reproduction_steps]
    lines += ["```", ""]
    return "\n".join(lines)


def _environment_section(report: ReproReport) -> str:
    if not report.environment:
        return ""
    lines = ["## Environment", ""]
    for key, value in report.environment.items():
        if value:
            lines.append(f"- **{key}:** {value}")
    lines.append("")
    return "\n".join(lines)


# Who ran a command, when it was not the main reproduction loop.
_SOURCE_LABELS = {
    "inspect_environment": "environment check",
    "find_repository": "repository search",
    "verify_claim": "claim adjudicator",
    "audit_integrity": "integrity auditor",
}
# Failures are explained at the end of the output (tracebacks, compiler errors).
_ERROR_TAIL_CHARS = 800


def _source_label(source: str) -> str:
    return _SOURCE_LABELS.get(source, source.replace("_", " "))


def _fenced(text: str) -> str:
    """A fenced code block that backticks inside ``text`` cannot close early."""
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}\n{text}\n{fence}"


def _failure_output(entry) -> tuple[str, str]:
    """(stream, text): the tail of stderr, or of stdout when stderr is empty."""
    for stream, text in (("stderr", entry.stderr), ("stdout", entry.stdout)):
        text = (text or "").strip()
        if not text:
            continue
        if len(text) > _ERROR_TAIL_CHARS:
            text = "... (earlier output truncated)\n" + text[-_ERROR_TAIL_CHARS:]
        return stream, text
    return "", ""


def _execution_log_section(report: ReproReport) -> str:
    log = report.execution_log
    if not log:
        return ""
    total = len(log)
    passed = sum(1 for entry in log if entry.success)
    failed = total - passed
    lines = [
        "## Execution Log",
        "",
        f"**Total commands:** {total} | **Passed:** {passed} | **Failed:** {failed}",
        "",
        "| Step | Status | Duration | Command |",
        "|------|--------|----------|---------|",
    ]
    for entry in log:
        status = _CHECK if entry.success else _CROSS
        by = f" *({_cell(_source_label(entry.source))})*" if entry.source else ""
        lines.append(
            f"| {entry.step_number} | {status} | {entry.duration_seconds:.1f}s "
            f"| {_code(entry.command, 60)}{by} |"
        )

    failed_entries = [entry for entry in log if not entry.success]
    if failed_entries:
        lines += ["", "### Failed Command Details", ""]
        for entry in failed_entries:
            by = f" ({_source_label(entry.source)})" if entry.source else ""
            lines.append(f"**Step {entry.step_number}{by}:** {_code(entry.command)}")
            if entry.cwd:
                lines.append(f"*Working directory: {_code(entry.cwd)}*")
            lines.append(f"*Exit code: {entry.exit_code} | Duration: {entry.duration_seconds:.1f}s*")
            stream, text = _failure_output(entry)
            if text:
                if stream == "stdout":
                    lines.append("*(no stderr; end of stdout)*")
                lines.append(_fenced(text))
            lines.append("")
    lines.append("")
    return "\n".join(lines)


def _list_section(title: str, items: list[str]) -> str:
    if not items:
        return ""
    lines = [f"## {title}", ""]
    lines += [f"- {item}" for item in items]
    lines.append("")
    return "\n".join(lines)


def format_markdown(report: ReproReport) -> str:
    """Render a ReproReport as a human-readable Markdown report."""
    ts = report.timestamp.strftime("%Y-%m-%d %H:%M UTC")
    verdict_icon = _VERDICT_ICON.get(report.overall_verdict, "")
    verdict_label = _VERDICT_LABELS.get(report.overall_verdict, report.overall_verdict)
    mode_label = _MODE_LABELS.get(report.mode, report.mode)

    lines = [
        "# Reproducibility Report",
        "",
        f"**Paper:** {report.paper.title}",
    ]
    if report.paper.authors:
        lines.append(f"**Authors:** {', '.join(report.paper.authors)}")
    lines += [
        f"**Source:** {report.paper.source}",
        f"**Mode:** {mode_label}",
        f"**Evaluated:** {ts}",
        f"**Model:** {report.agent_model}",
        "",
        f"## Verdict: {verdict_icon} {verdict_label} ({report.confidence.capitalize()} confidence)",
        "",
        report.summary or "(no summary provided)",
        "",
        "---",
        "",
    ]

    for section in (
        _repo_section(report),
        _paper_summary_section(report),
        _environment_plan_section(report),
        _claims_section(report),
        _plan_section(report),
        _claim_verdicts_section(report),
        _reproduction_steps_section(report),
        _environment_section(report),
        _list_section("Blockers", report.blockers),
        _list_section("Recommendations", report.recommendations),
        _integrity_section(report),
        _self_critique_section(report),
        _execution_log_section(report),
    ):
        if section.strip():
            lines.append(section)
            lines += ["---", ""]

    # Drop the trailing separator.
    while lines and lines[-1] in ("", "---"):
        lines.pop()
    return "\n".join(lines) + "\n"


def format_json(report: ReproReport) -> str:
    """Render a ReproReport as pretty-printed JSON."""
    return report.model_dump_json(indent=2)
