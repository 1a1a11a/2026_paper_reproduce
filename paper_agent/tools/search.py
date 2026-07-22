"""Online search tools so the agent can *find* a paper's repository.

The AE reviewer is always handed a repo URL. This CLI often is not — mode 1's
whole first job is to discover the open-source repo from the paper's text and
the open web. Two complementary tools:

* :func:`web_search` — general web search for a query (paper title + "github",
  project pages, etc.). Prefers Google-backed engines (serper.dev or Google CSE)
  when their API keys are set, and falls back to a keyless DuckDuckGo scrape.
* :func:`search_github_repositories` — the GitHub repository-search API, which is
  often the best way to match a repo by paper title/keywords when it exists.

Both return JSON strings and degrade to a ``{"error": ...}`` / ``{"note": ...}``
result rather than raising, so a blocked or rate-limited network never crashes
the agent loop. Neither is required for the common case where the paper prints
its repository URL — the CLI pre-scans the PDF for that and the agent can read it
straight from the artifact appendix.
"""

from __future__ import annotations

import html
import json
import os
import re
import time
from urllib.parse import parse_qs, unquote, urlparse

import httpx

# A realistic browser UA — DuckDuckGo serves an empty anti-bot challenge to
# obvious bot user-agents. The "lite" endpoint is far more scrape-friendly than
# the "html" one, which frequently 202s with a challenge page.
_UA = "Mozilla/5.0 (X11; Linux x86_64; rv:120.0) Gecko/20100101 Firefox/120.0"
_DDG_ENDPOINTS = (
    "https://lite.duckduckgo.com/lite/",
    "https://html.duckduckgo.com/html/",
)
_GITHUB_SEARCH = "https://api.github.com/search/repositories"

# Result title anchors differ by endpoint: "result-link" (lite) vs "result__a"
# (html). Match the class and the href independently within one <a> tag so
# attribute order doesn't matter.
_ANCHOR_RE = re.compile(
    r'<a\b([^>]*\bclass="[^"]*(?:result-link|result__a)[^"]*"[^>]*)>(.*?)</a>',
    re.DOTALL | re.IGNORECASE,
)
_HREF_RE = re.compile(r'href="([^"]+)"', re.IGNORECASE)
# Snippets: <a class="result__snippet"> (html) / <td class="result-snippet"> (lite).
_SNIPPET_RE = re.compile(
    r'class="[^"]*(?:result__snippet|result-snippet)[^"]*"[^>]*>(.*?)</',
    re.DOTALL | re.IGNORECASE,
)
_TAG_RE = re.compile(r"<[^>]+>")


def _strip_tags(fragment: str) -> str:
    return html.unescape(_TAG_RE.sub("", fragment)).strip()


def _unwrap_ddg_url(href: str) -> str:
    """DuckDuckGo sometimes wraps links as //duckduckgo.com/l/?uddg=<encoded>."""
    if "uddg=" in href:
        query = urlparse(href if href.startswith("http") else "https:" + href).query
        target = parse_qs(query).get("uddg")
        if target:
            return unquote(target[0])
    if href.startswith("//"):
        return "https:" + href
    return href


def _parse_ddg_results(body: str, max_results: int) -> list[dict]:
    results: list[dict] = []
    seen: set[str] = set()
    anchors = list(_ANCHOR_RE.finditer(body))
    for index, match in enumerate(anchors):
        attrs, title_html = match.group(1), match.group(2)
        href_match = _HREF_RE.search(attrs)
        if not href_match:
            continue
        url = _unwrap_ddg_url(href_match.group(1))
        title = _strip_tags(title_html)
        # Skip DuckDuckGo's own ad/nav anchors and dupes.
        if not url.startswith("http") or "duckduckgo.com" in url or url in seen:
            continue
        seen.add(url)
        # The snippet element sits between this result's anchor and the next.
        segment_end = anchors[index + 1].start() if index + 1 < len(anchors) else len(body)
        snippet_match = _SNIPPET_RE.search(body, match.end(), segment_end)
        snippet = _strip_tags(snippet_match.group(1)) if snippet_match else ""
        results.append({"title": title, "url": url, "snippet": snippet})
        if len(results) >= max(1, max_results):
            break
    return results


_SERPER_ENDPOINT = "https://google.serper.dev/search"
_GOOGLE_CSE_ENDPOINT = "https://www.googleapis.com/customsearch/v1"


def _engine_order() -> list[str]:
    """Engines to try, best first.

    Google-backed engines are preferred when their keys are set (DuckDuckGo
    scraping is thin and flaky); DuckDuckGo is always the keyless fallback.
    ``WEB_SEARCH_ENGINE`` (serper | google | duckduckgo) forces one to the front
    when it is actually available.
    """
    candidates: list[str] = []
    if os.environ.get("SERPER_API_KEY"):
        candidates.append("serper")
    if os.environ.get("GOOGLE_API_KEY") and os.environ.get("GOOGLE_CSE_ID"):
        candidates.append("google_cse")
    candidates.append("duckduckgo")

    forced = os.environ.get("WEB_SEARCH_ENGINE", "").strip().lower()
    forced = {"google": "google_cse", "cse": "google_cse", "ddg": "duckduckgo"}.get(forced, forced)
    if forced in candidates:
        candidates.remove(forced)
        candidates.insert(0, forced)
    return candidates


def _serper_search(query: str, max_results: int) -> list[dict]:
    """Google results via serper.dev (one API key, generous free tier)."""
    key = os.environ.get("SERPER_API_KEY")
    if not key:
        raise RuntimeError("SERPER_API_KEY not set")
    response = httpx.post(
        _SERPER_ENDPOINT,
        headers={"X-API-KEY": key, "Content-Type": "application/json"},
        json={"q": query, "num": max(1, min(max_results, 10))},
        timeout=20,
        follow_redirects=True,
    )
    response.raise_for_status()
    data = response.json()
    return [
        {"title": it.get("title", ""), "url": it.get("link", ""), "snippet": it.get("snippet", "")}
        for it in (data.get("organic") or [])[: max(1, max_results)]
        if it.get("link")
    ]


def _google_cse_search(query: str, max_results: int) -> list[dict]:
    """Google Programmable Search (Custom Search JSON API)."""
    key = os.environ.get("GOOGLE_API_KEY")
    cx = os.environ.get("GOOGLE_CSE_ID")
    if not (key and cx):
        raise RuntimeError("GOOGLE_API_KEY / GOOGLE_CSE_ID not set")
    response = httpx.get(
        _GOOGLE_CSE_ENDPOINT,
        params={"key": key, "cx": cx, "q": query, "num": max(1, min(max_results, 10))},
        timeout=20,
        follow_redirects=True,
    )
    response.raise_for_status()
    data = response.json()
    return [
        {"title": it.get("title", ""), "url": it.get("link", ""), "snippet": it.get("snippet", "")}
        for it in (data.get("items") or [])[: max(1, max_results)]
        if it.get("link")
    ]


def _ddg_search(query: str, max_results: int) -> list[dict]:
    """Keyless DuckDuckGo scrape: "lite" endpoint first, then "html", one retry each."""
    last_error = ""
    first = True
    for endpoint in _DDG_ENDPOINTS:
        for _attempt in range(2):
            # DuckDuckGo rate-limits rapid scrapes with an empty challenge page;
            # a short backoff between attempts markedly improves the hit rate.
            if not first:
                time.sleep(0.8)
            first = False
            try:
                response = httpx.post(
                    endpoint,
                    data={"q": query, "kl": "us-en"},
                    headers={"User-Agent": _UA, "Accept": "text/html"},
                    timeout=20,
                    follow_redirects=True,
                )
                response.raise_for_status()
            except httpx.HTTPError as exc:
                last_error = str(exc)
                continue
            results = _parse_ddg_results(response.text, max_results)
            if results:
                return results
    if last_error:
        raise RuntimeError(last_error)
    return []


def web_search(query: str, max_results: int = 8) -> str:
    """Search the web and return ranked ``{title, url, snippet}`` results as JSON.

    Uses the best available engine — serper.dev or Google CSE when their API keys
    are set, otherwise a keyless DuckDuckGo scrape — falling through to the next on
    error/empty. Degrades to a ``note`` (never an exception) so the loop can fall
    back to paper-printed URLs. The chosen engine is reported in ``engine``.
    """
    if not query or not query.strip():
        return json.dumps({"error": "Empty search query."})

    engines = {
        "serper": _serper_search,
        "google_cse": _google_cse_search,
        "duckduckgo": _ddg_search,
    }
    errors: list[str] = []
    for name in _engine_order():
        try:
            results = engines[name](query, max_results)
        except Exception as exc:  # noqa: BLE001 - try the next engine, never crash
            errors.append(f"{name}: {exc}")
            continue
        if results:
            return json.dumps({"query": query, "engine": name, "results": results}, indent=2)

    note = "No results parsed (search returned nothing"
    if errors:
        note += "; " + "; ".join(errors[:3])
    note += "). Prefer URLs printed in the paper, or search_github_repositories."
    return json.dumps({"query": query, "results": [], "note": note})


def _github_headers() -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": _UA,
    }
    token = os.environ.get("GITHUB_TOKEN", "")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def search_github_repositories(query: str, max_results: int = 8) -> str:
    """Search GitHub repositories by keyword; return the top matches as JSON.

    Best used with the paper title and a couple of distinctive system/method
    names. Sorted by GitHub's relevance ranking.
    """
    if not query or not query.strip():
        return json.dumps({"error": "Empty search query."})

    try:
        response = httpx.get(
            _GITHUB_SEARCH,
            params={"q": query, "per_page": max(1, min(max_results, 20))},
            headers=_github_headers(),
            timeout=20,
            follow_redirects=True,
        )
        if response.status_code == 403:
            if response.headers.get("x-ratelimit-remaining") == "0":
                return json.dumps(
                    {
                        "error": "GitHub search rate limit exceeded. Set GITHUB_TOKEN to raise the quota.",
                        "query": query,
                    }
                )
            # A sandboxed/proxy GITHUB_TOKEN may be scoped to specific repos and
            # forbid the search API — tell the agent to fall back to paper URLs.
            detail = ""
            try:
                detail = str(response.json().get("message", ""))[:160]
            except Exception:
                detail = response.text[:160]
            return json.dumps(
                {
                    "error": "GitHub search is not available in this environment"
                    + (f": {detail}" if detail else "")
                    + ". Fall back to URLs printed in the paper or web_search.",
                    "query": query,
                }
            )
        response.raise_for_status()
        payload = response.json()
    except httpx.HTTPStatusError as exc:
        return json.dumps(
            {"error": f"github search HTTP {exc.response.status_code}", "query": query}
        )
    except httpx.HTTPError as exc:
        return json.dumps({"error": f"github search failed: {exc}", "query": query})
    except json.JSONDecodeError:
        # A 200 with a non-JSON body (proxy/Cloudflare interstitial) would
        # otherwise escape the httpx handlers above and bubble up.
        return json.dumps(
            {"error": "github search returned a non-JSON response", "query": query}
        )

    items = payload.get("items", []) if isinstance(payload, dict) else []
    results = []
    for item in items[: max(1, max_results)]:
        results.append(
            {
                "full_name": item.get("full_name"),
                "url": item.get("html_url"),
                "description": item.get("description"),
                "stars": item.get("stargazers_count"),
                "language": item.get("language"),
                "last_push": item.get("pushed_at"),
                "license": (item.get("license") or {}).get("spdx_id"),
            }
        )
    return json.dumps(
        {"query": query, "total_count": payload.get("total_count"), "results": results},
        indent=2,
    )
