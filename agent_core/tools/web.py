"""Generic HTTP fetch tool."""

from __future__ import annotations

import html
import re

import httpx


def _strip_html(text: str) -> str:
    """Remove HTML tags and decode entities."""
    text = re.sub(r"<script[^>]*>.*?</script>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<style[^>]*>.*?</style>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"\s{3,}", "\n\n", text)
    return text.strip()


def fetch_web_url(url: str, max_chars: int = 4000) -> str:
    """Fetch plain text content from a URL."""
    try:
        r = httpx.get(
            url,
            timeout=15,
            follow_redirects=True,
            headers={"User-Agent": "MLSys-AE-ReviewBot/1.0"},
        )
        r.raise_for_status()
    except httpx.HTTPStatusError as e:
        return f"[HTTP error {e.response.status_code} fetching {url}]"
    except httpx.HTTPError as e:
        return f"[Network error fetching {url}: {e}]"

    content_type = r.headers.get("content-type", "")
    if "html" in content_type:
        text = _strip_html(r.text)
    else:
        text = r.text

    if len(text) > max_chars:
        text = text[:max_chars] + f"\n... (truncated at {max_chars} chars)"
    return text
