"""Tests for the reproducibility tools: local PDF, search, and the tool session."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

from tests.pdf_fixture import write_sample_paper

from paper_agent.tools import search
from paper_agent.tools.local_pdf import (
    guess_title,
    read_local_pdf,
    read_local_pdf_text,
    scan_paper_for_links,
)
from paper_agent.tools.session import ReproToolSession


# -- local_pdf --------------------------------------------------------------

def test_read_local_pdf_missing_file():
    out = read_local_pdf_text("/no/such/file.pdf")
    assert out.startswith("[PDF not found")


def test_read_and_extract_sections(tmp_path):
    path = write_sample_paper(str(tmp_path / "paper.pdf"))
    text = read_local_pdf_text(path)
    assert "FastMatMul" in text
    assert "2.5x speedup" in text

    abstract = read_local_pdf(path, section_hint="abstract")
    assert "We present FastMatMul" in abstract


def test_read_local_pdf_truncates(tmp_path):
    path = write_sample_paper(str(tmp_path / "paper.pdf"))
    out = read_local_pdf(path, section_hint="full", max_chars=50)
    # Truncated results advertise the next offset to page forward.
    assert "offset=50" in out
    assert "of " in out


def test_read_local_pdf_offset_pages_forward(tmp_path):
    path = write_sample_paper(str(tmp_path / "paper.pdf"))
    full = read_local_pdf(path, section_hint="full", max_chars=10_000_000)  # whole section
    page1 = read_local_pdf(path, section_hint="full", max_chars=40, offset=0)
    page2 = read_local_pdf(path, section_hint="full", max_chars=40, offset=40)
    # Each page is the corresponding slice of the section (before the note).
    assert page1.split("\n... (")[0] == full[:40]
    assert page2.split("\n... (")[0] == full[40:80]
    assert page1 != page2


def test_read_local_pdf_offset_past_end(tmp_path):
    path = write_sample_paper(str(tmp_path / "paper.pdf"))
    out = read_local_pdf(path, section_hint="abstract", offset=10_000_000)
    assert out.startswith("[offset ") and "past the end" in out


def test_read_local_pdf_text_is_cached(tmp_path, monkeypatch):
    path = write_sample_paper(str(tmp_path / "paper.pdf"))
    first = read_local_pdf_text(path)
    assert "FastMatMul" in first
    # A broken parser would corrupt a re-parse; the cached text must be served
    # instead, proving the PDF is not re-parsed on every call.
    import PyPDF2

    def _boom(*_a, **_k):
        raise RuntimeError("should not re-parse")

    monkeypatch.setattr(PyPDF2, "PdfReader", _boom)
    assert read_local_pdf_text(path) == first


def test_scan_links():
    text = (
        "See https://github.com/example/fastmatmul. Archived at "
        "https://zenodo.org/record/1234567 and arxiv.org/abs/2401.01234."
    )
    links = scan_paper_for_links(text)
    assert links["github"] == ["https://github.com/example/fastmatmul"]
    assert links["zenodo"] == ["https://zenodo.org/record/1234567"]
    assert links["arxiv"] == ["https://arxiv.org/abs/2401.01234"]


def test_scan_links_strips_trailing_punctuation():
    links = scan_paper_for_links("code: https://github.com/foo/bar).")
    assert links["github"] == ["https://github.com/foo/bar"]


def test_scan_links_repairs_line_wrapped_url():
    # PDF extraction routinely wraps a long URL across lines (real FAST'26 case:
    # "https://github.com/\nskysync-project/skysync"). The scanner must stitch it.
    text = "We have open-sourced SkySync at https://github.com/\nskysync-project/skysync ."
    assert scan_paper_for_links(text)["github"] == [
        "https://github.com/skysync-project/skysync"
    ]


def test_scan_links_repairs_space_after_scheme():
    text = "Our code is at https:// github.com/owner/repo for reference."
    assert scan_paper_for_links(text)["github"] == ["https://github.com/owner/repo"]


def test_guess_title_skips_noise():
    text = "arXiv:2401.01234\n\nA Real Paper Title Here\nauthors\n"
    assert guess_title(text) == "A Real Paper Title Here"


def test_guess_title_fallback_on_empty():
    assert guess_title("") == "(unknown title)"


def test_guess_title_skips_venue_banner():
    text = "Under submission to MLSys 2026\nFastMatMul: A Faster Kernel\nJane, John"
    assert guess_title(text) == "FastMatMul: A Faster Kernel"


# -- web_search / github search (mock httpx) --------------------------------

_DDG_HTML = """
<div>
  <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fgithub.com%2Fexample%2Ffastmatmul">
    FastMatMul on GitHub
  </a>
  <a class="result__snippet">A faster matmul kernel.</a>
</div>
"""


def test_web_search_parses_and_unwraps():
    fake = MagicMock()
    fake.text = _DDG_HTML
    fake.raise_for_status = MagicMock()
    with patch.object(search.httpx, "post", return_value=fake):
        out = json.loads(search.web_search("fastmatmul github"))
    assert out["results"][0]["url"] == "https://github.com/example/fastmatmul"
    assert out["results"][0]["title"] == "FastMatMul on GitHub"


def test_web_search_empty_query():
    assert "error" in json.loads(search.web_search("  "))


def test_web_search_network_error_is_soft():
    with patch.object(search.time, "sleep", lambda *_: None), patch.object(
        search.httpx, "post", side_effect=search.httpx.ConnectError("boom")
    ):
        out = json.loads(search.web_search("x"))
    # Degrades to an empty result set with a note — never raises.
    assert out["results"] == []
    assert "note" in out


def test_web_search_parses_lite_markup():
    lite_html = (
        '<a rel="nofollow" href="https://github.com/example/proj" class="result-link">'
        "Example Project</a>"
    )
    fake = MagicMock()
    fake.text = lite_html
    fake.raise_for_status = MagicMock()
    with patch.object(search.httpx, "post", return_value=fake):
        out = json.loads(search.web_search("example project"))
    assert out["results"][0]["url"] == "https://github.com/example/proj"
    assert out["results"][0]["title"] == "Example Project"


def test_github_search_parses():
    fake = MagicMock()
    fake.status_code = 200
    fake.headers = {}
    fake.raise_for_status = MagicMock()
    fake.json.return_value = {
        "total_count": 1,
        "items": [
            {
                "full_name": "example/fastmatmul",
                "html_url": "https://github.com/example/fastmatmul",
                "description": "fast matmul",
                "stargazers_count": 42,
                "language": "C++",
                "pushed_at": "2024-01-01T00:00:00Z",
                "license": {"spdx_id": "MIT"},
            }
        ],
    }
    with patch.object(search.httpx, "get", return_value=fake):
        out = json.loads(search.search_github_repositories("fastmatmul"))
    assert out["results"][0]["full_name"] == "example/fastmatmul"
    assert out["results"][0]["stars"] == 42


def test_github_search_non_json_is_soft():
    fake = MagicMock()
    fake.status_code = 200
    fake.headers = {}
    fake.raise_for_status = MagicMock()
    fake.json.side_effect = json.JSONDecodeError("bad", "doc", 0)
    with patch.object(search.httpx, "get", return_value=fake):
        out = json.loads(search.search_github_repositories("q"))
    assert "non-JSON" in out["error"]  # degrades, never raises


# -- ReproToolSession -------------------------------------------------------

def test_session_dispatch_unknown_tool():
    session = ReproToolSession(pdf_path="x.pdf")
    out = json.loads(session.dispatch("nope", {}))
    assert "Unknown tool" in out["error"]
    session.close()


def test_session_read_local_pdf_uses_bound_path(tmp_path):
    path = write_sample_paper(str(tmp_path / "paper.pdf"))
    session = ReproToolSession(pdf_path=path)
    # Model supplies only section/length; the path is fixed by the session.
    out = session.dispatch("read_local_pdf", {"section_hint": "abstract"})
    assert "FastMatMul" in out
    session.close()


def test_session_tool_exception_becomes_error():
    session = ReproToolSession(pdf_path="x.pdf")
    # web_search with a bad kwarg surfaces as a JSON error, not a crash.
    out = json.loads(session.dispatch("web_search", {"unexpected_kwarg": 1}))
    assert "error" in out
    session.close()
