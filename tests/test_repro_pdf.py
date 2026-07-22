"""Tests for the PDF report renderer."""

from __future__ import annotations

from paper_agent.pdf_report import render_pdf
from paper_agent.schema import PaperSummary

# Reuse the rich sample report from the Markdown formatter tests.
from tests.test_repro_report import _report


def _pdf_bytes(path) -> bytes:
    with open(path, "rb") as handle:
        return handle.read()


def test_render_pdf_produces_valid_pdf(tmp_path):
    out = render_pdf(_report(), str(tmp_path / "report.pdf"))
    data = _pdf_bytes(out)
    assert data[:5] == b"%PDF-"
    assert data.rstrip().endswith(b"%%EOF")
    assert len(data) > 3000  # a real multi-section report, not an empty page


def test_render_pdf_with_paper_summary(tmp_path):
    report = _report(paper_summary=PaperSummary(
        problem="the problem", approach="the approach",
        key_results=["2.5x faster"], artifact_scope="kernel only",
    ))
    out = render_pdf(report, str(tmp_path / "report2.pdf"))
    assert _pdf_bytes(out)[:5] == b"%PDF-"


def test_render_pdf_with_environment_plan_and_self_critique(tmp_path):
    from paper_agent.schema import EnvironmentPlan

    report = _report(
        environment_plan=EnvironmentPlan(
            install_steps=["pip install -r requirements.txt"], run_command="python run.py",
            quick_test="pytest -q", key_scripts=["bench.py"], hardware="1 GPU",
        ),
        self_critique=["The license was never checked."],
    )
    out = render_pdf(report, str(tmp_path / "report3.pdf"))
    assert _pdf_bytes(out)[:5] == b"%PDF-"


def test_render_pdf_handles_empty_optional_sections(tmp_path):
    minimal = _report(
        paper_summary=None, paper_claims=[], evaluation_plan=[], claim_verdicts=[],
        reproduction_steps=[], environment={}, blockers=[], recommendations=[], execution_log=[],
    )
    out = render_pdf(minimal, str(tmp_path / "minimal.pdf"))
    assert _pdf_bytes(out)[:5] == b"%PDF-"


def test_render_pdf_survives_oversized_table_cell(tmp_path):
    # A table cell whose wrapped text is taller than a page makes reportlab raise
    # LayoutError (an unsplittable row), which previously dropped the whole PDF.
    # The renderer must clip the cell / fall back so a valid PDF is still written.
    from datetime import datetime, timezone

    from paper_agent.schema import CommandLogEntry

    huge = "python -c '" + ("x = 1; " * 4000) + "'"  # ~28k chars, taller than a page
    report = _report(execution_log=[CommandLogEntry(
        command=huge, cwd="/tmp", stdout="", stderr="", exit_code=0,
        duration_seconds=1.0, timestamp=datetime.now(tz=timezone.utc),
        success=True, step_number=1,
    )])
    out = render_pdf(report, str(tmp_path / "huge.pdf"))
    data = _pdf_bytes(out)
    assert data[:5] == b"%PDF-"
    assert data.rstrip().endswith(b"%%EOF")


def test_render_pdf_escapes_markup_characters(tmp_path):
    # Commands/claims with < > & must not break reportlab's mini-markup.
    from paper_agent.schema import ClaimVerdict

    report = _report(claim_verdicts=[
        ClaimVerdict(claim="throughput a<b & c>d", status="reproduced", confidence="high",
                     evidence=["cmd: cat x | grep <y>"], notes="a & b"),
    ])
    out = render_pdf(report, str(tmp_path / "escaped.pdf"))
    assert _pdf_bytes(out)[:5] == b"%PDF-"
