"""PDF download and text extraction tool."""

from __future__ import annotations

import io
import re

import httpx


def _extract_section(text: str, hint: str) -> str:
    """Attempt to extract a named section from PDF text using heading heuristics."""
    if hint == "full":
        return text

    # Case-insensitivity is scoped to the heading names only. A global (?i)
    # would make the ALL-CAPS-heading terminator match any lowercase line
    # (and \s in the class already matches \n), cutting sections off after
    # the first punctuation-free wrapped line of body text.
    patterns = {
        "abstract": r"((?i:abstract))[^\n]*\n(.*?)(?=\n[A-Z][A-Z ]{3,}\n|\Z)",
        "introduction": r"((?i:1\.?\s*introduction))[^\n]*\n(.*?)(?=\n[0-9]+\.?\s*[A-Z]|\Z)",
        "artifact_appendix": r"((?i:artifact\s+appendix|artifact\s+evaluation|ae\s+appendix))[^\n]*\n(.*?)(?=\n[A-Z][A-Z ]{3,}\n|\Z)",
    }

    pattern = patterns.get(hint)
    if pattern:
        m = re.search(pattern, text, flags=re.DOTALL)
        if m:
            return m.group(0)[:6000]

    # Fallback: return the beginning of the text (where abstract usually is)
    if hint in ("abstract", "introduction"):
        return text[:3000]
    return text[-4000:]  # artifact appendix tends to be at the end


def extract_pdf_text(
    url: str,
    section_hint: str = "full",
    _retries: int = 2,
    hotcrp_client: object = None,
) -> str:
    """Download a PDF and return its extracted text (or a specific section).

    ``hotcrp_client`` (optional) supplies an authenticated reviewer session so
    access-controlled HotCRP-hosted PDFs can be fetched. It is passed in
    explicitly by the ToolSession rather than read from module globals.
    """
    import time

    headers = {"User-Agent": "MLSys-AE-ReviewBot/1.0"}
    r = None
    last_error = ""
    sess = getattr(hotcrp_client, "session", None) if hotcrp_client is not None else None
    base_url = getattr(hotcrp_client, "base_url", "") if hotcrp_client is not None else ""
    for attempt in range(_retries + 1):
        try:
            # HotCRP-hosted PDFs may require the authenticated reviewer session.
            if sess is not None and base_url and url.startswith(base_url):
                r = sess.get(
                    url,
                    timeout=30,
                    follow_redirects=True,
                    headers=headers,
                )
            else:
                r = httpx.get(
                    url,
                    timeout=30,
                    follow_redirects=True,
                    headers=headers,
                )
            r.raise_for_status()
            break
        except httpx.HTTPStatusError as e:
            return f"[HTTP error {e.response.status_code} fetching PDF from {url}]"
        except httpx.HTTPError as e:
            last_error = str(e)
            if attempt < _retries:
                time.sleep(1 * (attempt + 1))

    if r is None:
        return f"[Network error fetching PDF from {url}: {last_error}]"

    try:
        import PyPDF2  # type: ignore

        reader = PyPDF2.PdfReader(io.BytesIO(r.content))
        pages_text = []
        for page in reader.pages:
            try:
                pages_text.append(page.extract_text() or "")
            except Exception:
                pages_text.append("")
        full_text = "\n".join(pages_text)
    except Exception as e:
        return f"[Could not parse PDF from {url}: {e}]"

    if not full_text.strip():
        return f"[PDF at {url} yielded no extractable text — may be scanned/image-based]"

    section = _extract_section(full_text, section_hint)

    max_chars = 8000
    if len(section) > max_chars:
        section = section[:max_chars] + f"\n... (truncated at {max_chars} chars)"
    return section
