"""Render a ReproReport as a PDF, built directly from the structured report.

Uses reportlab (pure-Python, no native dependencies) rather than converting the
Markdown, so the layout — tables, colored verdict, wrapped command cells — is
controlled directly from the report model. ``reportlab`` is an optional import:
:func:`render_pdf` raises ImportError if it is missing, and the CLI degrades to
Markdown + JSON with a clear message rather than failing the whole run.
"""

from __future__ import annotations

from paper_agent.schema import ReproReport

_VERDICT_LABELS = {
    "reproducible": "Reproducible",
    "partially_reproducible": "Partially Reproducible",
    "not_reproducible": "Not Reproducible",
    "inconclusive": "Inconclusive",
}
_VERDICT_HEX = {
    "reproducible": "#1a7f37",
    "partially_reproducible": "#9a6700",
    "not_reproducible": "#cf222e",
    "inconclusive": "#57606a",
}
_MODE_LABELS = {
    "reproduce": "Reproduce (follow repo instructions)",
    "reproduce_deep": "Reproduce-Deep (verify paper claims)",
}
_CLAIM_STATUS_LABELS = {
    "reproduced": "Reproduced",
    "partially_reproduced": "Partially",
    "not_reproduced": "Not Reproduced",
    "not_attempted": "Not Attempted",
}
_STEP_STATUS_LABELS = {
    "completed": "done",
    "failed": "FAIL",
    "partial": "partial",
    "skipped": "skipped",
}


def _esc(text: object) -> str:
    """Escape text for reportlab's mini-markup Paragraphs."""
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


# A table cell whose wrapped text is taller than one page makes reportlab raise
# LayoutError (a single row cannot be split across pages), which would drop the
# whole PDF. Clip very long cell text so no single row can exceed a page; the
# untruncated text always remains in the .md / .json siblings.
_CELL_CHAR_LIMIT = 2000


def _clip(text: object, limit: int = _CELL_CHAR_LIMIT) -> str:
    s = str(text)
    if len(s) <= limit:
        return s
    return s[:limit] + " …[truncated — see .md/.json]"


def render_pdf(report: ReproReport, out_path: str) -> str:
    """Write ``report`` as a PDF to ``out_path`` and return the path.

    Raises ImportError if reportlab is not installed.
    """
    from reportlab.lib import colors  # noqa: PLC0415
    from reportlab.lib.enums import TA_LEFT  # noqa: PLC0415
    from reportlab.lib.pagesizes import LETTER  # noqa: PLC0415
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: PLC0415
    from reportlab.lib.units import inch  # noqa: PLC0415
    from reportlab.platypus import (  # noqa: PLC0415
        HRFlowable,
        ListFlowable,
        ListItem,
        Paragraph,
        Preformatted,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    styles = getSampleStyleSheet()
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=9.5, leading=13)
    small = ParagraphStyle("Small", parent=body, fontSize=8.5, leading=11)
    mono = ParagraphStyle(
        "Mono", parent=body, fontName="Courier", fontSize=8, leading=10, wordWrap="CJK"
    )
    h1 = ParagraphStyle("H1", parent=styles["Title"], fontSize=20, spaceAfter=6, alignment=TA_LEFT)
    h2 = ParagraphStyle(
        "H2", parent=styles["Heading2"], fontSize=13, spaceBefore=12, spaceAfter=4,
        textColor=colors.HexColor("#24292f"),
    )

    def para(text: object, style: ParagraphStyle = body) -> Paragraph:
        return Paragraph(_esc(text), style)

    def bullets(items: list[str], style: ParagraphStyle = body) -> ListFlowable:
        return ListFlowable(
            [ListItem(para(i, style), leftIndent=12) for i in items],
            bulletType="bullet", start="•", leftIndent=10,
        )

    def section(title: str) -> list:
        return [Paragraph(_esc(title), h2), HRFlowable(width="100%", thickness=0.5,
                color=colors.HexColor("#d0d7de"), spaceAfter=4)]

    def wrap_table(data: list[list], col_widths: list[float]) -> Table:
        tbl = Table(data, colWidths=col_widths, repeatRows=1)
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f6f8fa")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#24292f")),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d0d7de")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        return tbl

    story: list = []
    story.append(para("Reproducibility Report", h1))

    # Metadata
    meta = [f"<b>Paper:</b> {_esc(report.paper.title)}"]
    if report.paper.authors:
        meta.append(f"<b>Authors:</b> {_esc(', '.join(report.paper.authors))}")
    meta.append(f"<b>Source:</b> {_esc(report.paper.source)}")
    meta.append(f"<b>Mode:</b> {_esc(_MODE_LABELS.get(report.mode, report.mode))}")
    meta.append(f"<b>Evaluated:</b> {report.timestamp.strftime('%Y-%m-%d %H:%M UTC')}")
    meta.append(f"<b>Model:</b> {_esc(report.agent_model)}")
    for line in meta:
        story.append(Paragraph(line, small))

    # Verdict
    verdict_label = _VERDICT_LABELS.get(report.overall_verdict, report.overall_verdict)
    verdict_hex = _VERDICT_HEX.get(report.overall_verdict, "#57606a")
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        f'<font color="{verdict_hex}"><b>Verdict: {_esc(verdict_label)} '
        f'({report.confidence.capitalize()} confidence)</b></font>',
        ParagraphStyle("V", parent=body, fontSize=13, leading=16),
    ))
    if report.summary:
        story.append(Spacer(1, 4))
        story.append(para(report.summary))

    # Repository
    story += section("Repository")
    repo = report.repository
    repo_lines = [f"<b>URL:</b> {_esc(repo.url) if repo.url else '(none found)'}"]
    if repo.found_via:
        repo_lines.append(f"<b>Found via:</b> {_esc(repo.found_via)}")
    repo_lines.append(f"<b>Cloned &amp; inspected:</b> {'yes' if repo.cloned else 'no'}")
    if repo.commit:
        repo_lines.append(f"<b>Commit:</b> {_esc(repo.commit)}")
    if repo.license_spdx:
        repo_lines.append(f"<b>License:</b> {_esc(repo.license_spdx)}")
    for line in repo_lines:
        story.append(Paragraph(line, body))

    # Paper summary
    ps = report.paper_summary
    if ps is not None and (ps.problem or ps.approach or ps.key_results or ps.artifact_scope):
        story += section("Paper Summary")
        if ps.problem:
            story.append(Paragraph(f"<b>Problem:</b> {_esc(ps.problem)}", body))
        if ps.approach:
            story.append(Paragraph(f"<b>Approach:</b> {_esc(ps.approach)}", body))
        if ps.key_results:
            story.append(Paragraph("<b>Key results claimed:</b>", body))
            story.append(bullets(ps.key_results))
        if ps.artifact_scope:
            story.append(Paragraph(f"<b>Artifact scope:</b> {_esc(ps.artifact_scope)}", body))

    # Environment plan (from repo inspection)
    ep = report.environment_plan
    if ep is not None and (ep.install_steps or ep.run_command or ep.quick_test):
        story += section("Environment Plan (from repo inspection)")
        if ep.install_steps:
            story.append(Paragraph("<b>Install:</b>", body))
            story.append(Preformatted("\n".join(ep.install_steps), mono))
        if ep.run_command:
            story.append(Paragraph(f"<b>Run:</b> {_esc(ep.run_command)}", body))
        if ep.quick_test:
            story.append(Paragraph(f"<b>Quick test:</b> {_esc(ep.quick_test)}", body))
        if ep.key_scripts:
            story.append(Paragraph("<b>Key result scripts:</b>", body))
            story.append(bullets(ep.key_scripts))
        if ep.hardware:
            story.append(Paragraph(f"<b>Hardware:</b> {_esc(ep.hardware)}", body))
        if ep.notes:
            story.append(Paragraph(f"<b>Notes:</b> {_esc(ep.notes)}", body))

    # Paper claims
    if report.paper_claims:
        story += section("Paper Claims")
        story.append(bullets(report.paper_claims))

    # Evaluation plan
    if report.evaluation_plan:
        story += section("Evaluation Plan & Execution")
        data = [["Status", "Step", "Outcome"]]
        for step in report.evaluation_plan:
            data.append([
                para(_STEP_STATUS_LABELS.get(step.status, step.status), small),
                para(_clip(step.step), small),
                para(_clip(step.detail or ""), small),
            ])
        story.append(wrap_table(data, [0.9 * inch, 2.5 * inch, 3.1 * inch]))

    # Claim verdicts
    if report.claim_verdicts:
        story += section("Claim-by-Claim Verdicts")
        data = [["Claim", "Status", "Confidence"]]
        for v in report.claim_verdicts:
            data.append([
                para(_clip(v.claim), small),
                para(_CLAIM_STATUS_LABELS.get(v.status, v.status), small),
                para(v.confidence.capitalize(), small),
            ])
        story.append(wrap_table(data, [3.9 * inch, 1.5 * inch, 1.1 * inch]))
        for v in report.claim_verdicts:
            story.append(Spacer(1, 6))
            story.append(Paragraph(
                f"<b>{_esc(_CLAIM_STATUS_LABELS.get(v.status, v.status))}</b> "
                f"({_esc(v.confidence)}): {_esc(v.claim)}", small))
            if v.evidence:
                story.append(bullets(v.evidence, small))
            if v.notes:
                story.append(Paragraph(f"<i>Notes: {_esc(v.notes)}</i>", small))

    # Reproduction steps
    if report.reproduction_steps:
        story += section("Reproduction Steps Followed")
        story.append(Preformatted("\n".join(str(s) for s in report.reproduction_steps), mono))

    # Environment
    if report.environment:
        story += section("Environment")
        for key, value in report.environment.items():
            if value:
                story.append(Paragraph(f"<b>{_esc(key)}:</b> {_esc(value)}", body))

    # Blockers / recommendations
    if report.blockers:
        story += section("Blockers")
        story.append(bullets(report.blockers))
    if report.recommendations:
        story += section("Recommendations")
        story.append(bullets(report.recommendations))

    # Evaluation integrity audit (adversarial "unspoken tricks" pass)
    if report.integrity_concerns or report.integrity_assessment:
        story += section("Evaluation Integrity Audit")
        if report.integrity_assessment:
            story.append(Paragraph(f"<b>Assessment:</b> {_esc(report.integrity_assessment)}", body))
        if not report.integrity_concerns:
            story.append(para("No evaluation-integrity concerns were identified.", small))
        else:
            data = [["Category", "Severity", "Confidence", "Concern"]]
            for c in report.integrity_concerns:
                data.append([
                    para(_clip(c.category), small),
                    para(c.severity.capitalize(), small),
                    para(c.confidence.capitalize(), small),
                    para(_clip(c.description), small),
                ])
            story.append(wrap_table(data, [1.5 * inch, 0.8 * inch, 0.9 * inch, 3.3 * inch]))
            for c in report.integrity_concerns:
                if c.evidence:
                    story.append(Spacer(1, 4))
                    story.append(Paragraph(f"<b>{_esc(c.category)}</b> — evidence:", small))
                    story.append(bullets(c.evidence, small))

    # Self-critique
    if report.self_critique:
        story += section("Self-Critique")
        story.append(para("Independent honesty/completeness review of this report:", small))
        story.append(bullets(report.self_critique))

    # Execution log
    if report.execution_log:
        total = len(report.execution_log)
        passed = sum(1 for e in report.execution_log if e.success)
        story += section("Execution Log")
        story.append(para(f"Total commands: {total} | Passed: {passed} | Failed: {total - passed}", small))
        data = [["#", "Status", "Duration", "Command"]]
        for e in report.execution_log:
            data.append([
                para(e.step_number, small),
                para("ok" if e.success else "FAIL", small),
                para(f"{e.duration_seconds:.1f}s", small),
                para(_clip(e.command), mono),
            ])
        story.append(wrap_table(data, [0.4 * inch, 0.7 * inch, 0.8 * inch, 4.6 * inch]))

    from reportlab.platypus.doctemplate import LayoutError  # noqa: PLC0415

    def _make_doc() -> SimpleDocTemplate:
        return SimpleDocTemplate(
            out_path, pagesize=LETTER,
            leftMargin=0.9 * inch, rightMargin=0.9 * inch,
            topMargin=0.8 * inch, bottomMargin=0.8 * inch,
            title=f"Reproducibility Report — {report.paper.title}",
        )

    try:
        _make_doc().build(story)
    except LayoutError:
        # A flowable still didn't fit one page (e.g. an unusually large table).
        # Never lose the PDF: emit a summary-only document and point at the full
        # Markdown/JSON siblings, which always carry the complete report.
        fallback: list = [
            para("Reproducibility Report", h1),
            Paragraph(f"<b>Paper:</b> {_esc(report.paper.title)}", small),
            Paragraph(
                f'<font color="{verdict_hex}"><b>Verdict: {_esc(verdict_label)} '
                f'({report.confidence.capitalize()} confidence)</b></font>',
                ParagraphStyle("Vf", parent=body, fontSize=13, leading=16),
            ),
            Spacer(1, 6),
            para(
                "A section of this report was too large to lay out on a page, so "
                "this PDF shows the summary only — the full report (tables, "
                "execution log, per-claim detail) is in the accompanying .md and "
                ".json files.", small,
            ),
        ]
        if report.summary:
            fallback += [Spacer(1, 4), para(report.summary)]
        if report.blockers:
            fallback += section("Blockers")
            fallback.append(bullets([_clip(b, 400) for b in report.blockers]))
        _make_doc().build(fallback)
    return out_path
