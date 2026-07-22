"""Read a local PDF file and pull out sections a paper reviewer cares about.

The AE reviewer's PDF tool (``ae_agent.tools.pdf``) only downloads PDFs by URL.
This reproducibility CLI takes a PDF *path* as its primary input, so we need a
local reader. The section heuristics here are tuned for research papers
(abstract, introduction, methods, results, and — importantly for reproduction —
any artifact/availability/reproducibility appendix, which usually sits near the
end and carries the repo URL and run instructions).
"""

from __future__ import annotations

import os
import re

# A generous per-call cap; the agent can ask for a specific section to stay small.
_DEFAULT_MAX_CHARS = 12000

# Extracting a PDF's text is pure for a given file, but the agent and its
# sub-agents call read_local_pdf many times per run (different sections/offsets).
# Memoize the extracted text per (path, mtime, size) so the file is parsed once,
# not on every call. The mtime+size key invalidates automatically if the file
# changes, so a long-lived process (e.g. the dashboard server) stays correct.
_TEXT_CACHE: dict[tuple, str] = {}

# Case-insensitivity is scoped to the heading names; a global (?i) would let
# the [A-Z] heading terminators match ordinary lowercase body lines, cutting
# sections after the first wrapped line (introduction previously terminated at
# ANY capitalized line because its "2." was optional).
_SECTION_PATTERNS: dict[str, str] = {
    "abstract": r"(?i:\babstract\b)[^\n]*\n(.*?)(?=\n\s*(?i:(?:1\.?\s+)?introduction\b)|\n[A-Z][A-Z ]{4,}\n|\Z)",
    "introduction": r"\n\s*(?i:(?:1\.?\s*)?introduction\b)[^\n]*\n(.*?)(?=\n\s*\d+\.?\s*[A-Z]|\Z)",
    "results": r"\n\s*(?:\d\.?\s*)?(?i:(?:evaluation|results|experiments?)\b)[^\n]*\n(.*?)(?=\n\s*(?:\d\.?\s*)?(?i:(?:conclusion|related work|references)\b)|\Z)",
    # Availability / artifact / reproducibility appendices — where repo URLs and
    # run instructions live. Anchored at line starts so prose mentions of
    # "reproducibility"/"availability" in the abstract don't match.
    "artifact_appendix": r"\n\s*(?:(?i:appendix)\s+[A-Z]?[.:]?\s*)?(?i:artifact\s+appendix|artifact\s+evaluation|reproducibility|availability|code\s+availability|data\s+availability)\b[^\n]*\n(.*?)(?=\Z)",
}


def _extract_section(text: str, hint: str) -> str:
    """Return a named section of ``text`` using heading heuristics.

    Falls back to a sensible slice (front of the paper for abstract/intro, tail
    for the artifact appendix) when the heading can't be located.
    """
    if hint in ("full", ""):
        return text

    pattern = _SECTION_PATTERNS.get(hint)
    if pattern:
        if hint == "artifact_appendix":
            # The keywords legitimately appear early too (a "Data Availability"
            # note after the abstract); appendices live at the tail, so the
            # LAST heading-like match wins — otherwise the max_chars window
            # starts at the front matter and never reaches the appendix.
            matches = list(re.finditer(pattern, text, flags=re.DOTALL))
            if matches:
                return matches[-1].group(0)
        else:
            match = re.search(pattern, text, flags=re.DOTALL)
            if match:
                return match.group(0)

    if hint in ("abstract", "introduction"):
        return text[:4000]
    if hint in ("results", "artifact_appendix"):
        return text[-6000:]
    return text


def read_local_pdf_text(pdf_path: str) -> str:
    """Extract the full text of a local PDF, or a ``[bracketed]`` error string.

    The successfully extracted text is cached per (path, mtime, size); repeated
    reads within a run reuse it instead of re-parsing the PDF. Error markers are
    never cached, so a transient problem can recover on a later call.
    """
    try:
        import PyPDF2  # type: ignore
    except ImportError:  # pragma: no cover - dependency guaranteed by requirements
        return "[PyPDF2 is not installed. Run: pip install pypdf2]"

    try:
        st = os.stat(pdf_path)
    except FileNotFoundError:
        return f"[PDF not found: {pdf_path}]"
    except OSError as exc:  # noqa: BLE001 - surface a readable error to the model
        return f"[Could not access PDF {pdf_path}: {exc}]"

    key = (os.path.abspath(pdf_path), st.st_mtime_ns, st.st_size)
    cached = _TEXT_CACHE.get(key)
    if cached is not None:
        return cached

    try:
        with open(pdf_path, "rb") as handle:
            reader = PyPDF2.PdfReader(handle)
            pages: list[str] = []
            for page in reader.pages:
                try:
                    pages.append(page.extract_text() or "")
                except Exception:
                    pages.append("")
            text = "\n".join(pages)
    except FileNotFoundError:
        return f"[PDF not found: {pdf_path}]"
    except Exception as exc:  # noqa: BLE001 - surface a readable error to the model
        return f"[Could not parse PDF {pdf_path}: {exc}]"

    if not text.strip():
        return f"[PDF at {pdf_path} yielded no extractable text — it may be scanned/image-based]"

    _TEXT_CACHE[key] = text
    return text


def read_local_pdf(
    pdf_path: str,
    section_hint: str = "full",
    max_chars: int = _DEFAULT_MAX_CHARS,
    offset: int = 0,
) -> str:
    """Return a window of one section of the input PDF.

    ``pdf_path`` is bound by the tool session to the run's input file — the model
    only chooses the section, length, and offset, never an arbitrary path.

    The window is ``section[offset : offset + max_chars]``. When more of the
    section remains, the result ends with the exact ``offset`` to pass next, so
    the model can page through a long section/paper in a few reads instead of
    re-reading or over-fetching.
    """
    text = read_local_pdf_text(pdf_path)
    if text.startswith("[") and text.endswith("]"):
        return text  # error marker — pass through unchanged

    try:
        offset = max(0, int(offset))
    except (TypeError, ValueError):
        offset = 0
    try:
        max_chars = int(max_chars)
    except (TypeError, ValueError):
        max_chars = _DEFAULT_MAX_CHARS
    if max_chars < 1:
        max_chars = _DEFAULT_MAX_CHARS

    section = _extract_section(text, section_hint)
    total = len(section)
    if total and offset >= total:
        return (
            f"[offset {offset} is past the end of this section "
            f"({total} chars) — use a smaller offset]"
        )

    window = section[offset : offset + max_chars]
    end = offset + len(window)
    if end < total:
        window += (
            f"\n... (showing chars {offset}-{end} of {total}; call read_local_pdf "
            f"again with offset={end} for the next part)"
        )
    elif offset > 0:
        window += f"\n... (end of section; showed chars {offset}-{end} of {total})"
    return window


# ---------------------------------------------------------------------------
# Link scanning — cheap pre-flight so the agent starts with strong repo hints
# ---------------------------------------------------------------------------

_GITHUB_RE = re.compile(r"https?://(?:www\.)?github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_GITLAB_RE = re.compile(r"https?://(?:www\.)?gitlab\.com/[A-Za-z0-9_./-]+")
_ZENODO_RE = re.compile(r"https?://(?:www\.)?zenodo\.org/[^\s)\]\"'>]+")
_DOI_RE = re.compile(r"https?://doi\.org/[^\s)\]\"'>]+")
_ARXIV_RE = re.compile(r"arxiv\.org/abs/(\d{4}\.\d{4,5})", re.IGNORECASE)
_HF_RE = re.compile(r"https?://huggingface\.co/[^\s)\]\"'>]+")
# Non-GitHub code hosts that show up in papers (esp. anonymous.4open.science for
# anonymized artifact evaluation). Kept as their own kinds so the seed hint is
# explicit about the host, and so a self-hosted GitLab/Gitea is still surfaced.
_BITBUCKET_RE = re.compile(r"https?://(?:www\.)?bitbucket\.org/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_CODEBERG_RE = re.compile(r"https?://codeberg\.org/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_GITEE_RE = re.compile(r"https?://gitee\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_SOURCEHUT_RE = re.compile(r"https?://git\.sr\.ht/~[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_ANON4OPEN_RE = re.compile(r"https?://anonymous\.4open\.science/[^\s)\]\"'>]+")
_OSF_RE = re.compile(r"https?://osf\.io/[A-Za-z0-9]+")
# Self-hosted GitLab/Gitea/cgit (e.g. gitlab.example.edu/group/proj); excludes
# the .com hosts already covered above, and requires an owner/repo-like path.
_SELFHOSTED_GIT_RE = re.compile(
    r"https?://(?:git|gitlab|gitea)\.(?!com/)(?!sr\.ht/)[A-Za-z0-9.-]+\.[A-Za-z]{2,}/[A-Za-z0-9_.~-]+/[A-Za-z0-9_.-]+"
)


def _dewrap_urls(text: str) -> str:
    """Repair URLs that PDF extraction split across lines, for link scanning.

    Long URLs routinely wrap: ``https://github.com/`` on one line and
    ``owner/repo`` on the next, or a space inserted right after the scheme
    (``https:// github.com/...``). Both defeat the contiguous-URL regexes below,
    so the paper's own artifact link is missed while cited-system URLs (which
    happened to fit on one line) are picked up instead. Repair only obvious URL
    continuations — a scheme followed by whitespace, or a fragment line-wrapped
    right after ``/`` or ``-`` — so ordinary prose is left untouched. Used for
    scanning only; the text the model reads is unchanged.
    """
    # Whitespace immediately after the scheme: "https:// github.com" -> "https://github.com"
    text = re.sub(r"(https?://)\s+(?=\S)", r"\1", text)
    # A URL fragment wrapped after '/' or '-' onto the next line. Repeat to
    # stitch URLs split across more than two lines.
    for _ in range(3):
        new = re.sub(r"(https?://\S+[/-])[ \t]*\n[ \t]*(\S)", r"\1\2", text)
        if new == text:
            break
        text = new
    return text


def _clean(url: str) -> str:
    # Strip trailing punctuation that PDF extraction often glues on.
    return url.rstrip(".,);]'\">").rstrip("/")


def _dedupe(urls: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for url in urls:
        cleaned = _clean(url)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


def scan_paper_for_links(text: str) -> dict[str, list[str]]:
    """Find repo/archive/paper links in extracted PDF text.

    Returns a dict of candidate links by kind. Used by the CLI to seed the first
    message so the agent doesn't have to rediscover URLs the paper already prints
    (though PDF extraction can mangle them, hence the cleanup above).
    """
    text = _dewrap_urls(text)
    return {
        "github": _dedupe(_GITHUB_RE.findall(text)),
        "gitlab": _dedupe(_GITLAB_RE.findall(text)),
        "bitbucket": _dedupe(_BITBUCKET_RE.findall(text)),
        "codeberg": _dedupe(_CODEBERG_RE.findall(text)),
        "gitee": _dedupe(_GITEE_RE.findall(text)),
        "sourcehut": _dedupe(_SOURCEHUT_RE.findall(text)),
        "anon_4open": _dedupe(_ANON4OPEN_RE.findall(text)),
        "self_hosted_git": _dedupe(_SELFHOSTED_GIT_RE.findall(text)),
        "zenodo": _dedupe(_ZENODO_RE.findall(text)),
        "osf": _dedupe(_OSF_RE.findall(text)),
        "doi": _dedupe(_DOI_RE.findall(text)),
        "arxiv": _dedupe(
            [f"https://arxiv.org/abs/{m}" for m in _ARXIV_RE.findall(text)]
        ),
        "huggingface": _dedupe(_HF_RE.findall(text)),
    }


def guess_title(text: str) -> str:
    """Best-effort paper title: first substantial line of the first page."""
    for line in text.splitlines():
        stripped = line.strip()
        # Skip page headers, arXiv stamps, and very short/opaque lines.
        if len(stripped) < 12:
            continue
        low = stripped.lower()
        if low.startswith(("arxiv:", "http", "www.", "doi:")):
            continue
        # Skip common preprint/venue banners that sit above the real title.
        if any(
            marker in low
            for marker in (
                "under submission",
                "under review",
                "to appear",
                "preprint",
                "confidential",
                "do not distribute",
                "proceedings of",
                "accepted at",
            )
        ):
            continue
        if len(stripped) > 200:
            stripped = stripped[:200]
        return stripped
    return "(unknown title)"
