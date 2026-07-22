"""GitHub REST API tool implementations."""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from typing import Optional
from urllib.parse import quote, urlparse

import httpx

_BASE = "https://api.github.com"
_CACHE_TTL_SECONDS = 600
_CACHE: dict[tuple[str, tuple[tuple[str, str], ...]], tuple[float, dict | list | None]] = {}

# OSI-approved SPDX identifiers (common subset).
# Note: CC0-1.0 and WTFPL are deliberately absent — they are permissive but
# NOT OSI-approved, and this flag feeds the Artifacts Available criterion.
_OSI_APPROVED = {
    "MIT", "Apache-2.0", "GPL-2.0", "GPL-2.0-only", "GPL-2.0-or-later",
    "GPL-3.0", "GPL-3.0-only", "GPL-3.0-or-later", "LGPL-2.0", "LGPL-2.1",
    "LGPL-3.0", "BSD-2-Clause", "BSD-3-Clause", "0BSD", "ISC", "MPL-2.0",
    "CDDL-1.0", "EPL-1.0", "EPL-2.0", "AGPL-3.0", "AGPL-3.0-only",
    "AGPL-3.0-or-later", "Unlicense", "Artistic-2.0", "PSF-2.0",
    "Python-2.0", "ZPL-2.0", "ZPL-2.1", "Zlib", "BSL-1.0", "EUPL-1.2",
    "NCSA",
}


def _headers() -> dict:
    token = os.environ.get("GITHUB_TOKEN", "")
    h = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def _cache_key(path: str, params: dict | None = None) -> tuple[str, tuple[tuple[str, str], ...]]:
    normalized = tuple(sorted((str(k), str(v)) for k, v in (params or {}).items()))
    return path, normalized


def _format_rate_limit_reset(reset_value: str) -> str:
    try:
        reset_ts = int(reset_value)
        reset_time = datetime.fromtimestamp(reset_ts, tz=timezone.utc)
        return reset_time.strftime("%Y-%m-%d %H:%M UTC")
    except Exception:
        return "unknown time"


def _parse_owner_repo(repo_url: str) -> tuple[str, str]:
    """Extract owner and repo name from a GitHub URL.

    The host must be exactly github.com (www. allowed): a bare substring match
    would accept gists, subdomains, and lookalike hosts (gist.github.com,
    not-github.com) and then query api.github.com for an unrelated repo.
    """
    m = re.search(
        r"(?:^|//|@)(?:www\.)?github\.com[/:]([^/]+)/([^/?\s#]+)", repo_url
    )
    if not m:
        raise ValueError(f"Cannot parse GitHub owner/repo from URL: {repo_url}")
    repo = m.group(2).rstrip("/")
    # Clone-style URLs (https://github.com/owner/repo.git) are common in papers.
    if repo.endswith(".git"):
        repo = repo[:-4]
    return m.group(1), repo


# ---------------------------------------------------------------------------
# Host routing: GitHub has a rich API; GitLab (incl. self-hosted) has one too;
# every other host (Bitbucket, Codeberg, Gitee, anonymous.4open.science, cgit,
# …) has no API wired in — but the repo is still real and cloneable, so we tell
# the agent to clone it rather than misreport it as "not found".
# ---------------------------------------------------------------------------

def _host_and_path(repo_url: str) -> tuple[str, str, str]:
    p = urlparse(repo_url if "//" in repo_url else "https://" + repo_url)
    return (p.scheme or "https"), p.netloc.lower(), p.path


def _is_github_host(host: str) -> bool:
    return host in ("github.com", "www.github.com")


def _is_gitlab_host(host: str) -> bool:
    # gitlab.com or a self-hosted GitLab (gitlab.example.edu, …).
    return host in ("gitlab.com", "www.gitlab.com") or host.startswith("gitlab.")


def _nonstd_host_note(repo_url: str, host: str) -> dict:
    return {
        "host": host,
        "url": repo_url,
        "cloneable": True,
        "note": (
            f"No metadata API is wired in for '{host}', but this is a real "
            "repository/artifact URL. Clone it with `git clone <url>` (or download "
            "the archive with curl/wget for a Zenodo/OSF/Drive link) via "
            "vm_run_command, then inspect files with vm_read_file / vm_run_command."
        ),
    }


def _gitlab_get(base: str, path: str, params: dict | None = None, _retries: int = 2):
    headers = {"Accept": "application/json"}
    token = os.environ.get("GITLAB_TOKEN", "")
    if token:
        headers["PRIVATE-TOKEN"] = token
    last_error = ""
    for attempt in range(_retries + 1):
        try:
            r = httpx.get(f"{base}{path}", headers=headers, params=params, timeout=15,
                          follow_redirects=True)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()
        except httpx.HTTPError as e:  # noqa: PERF203
            last_error = str(e)
            if attempt < _retries:
                time.sleep(1 * (attempt + 1))
    return {"error": last_error}


def _gitlab_project_path(url_path: str) -> str:
    # Strip GitLab UI suffixes (/-/tree/…), leading/trailing slashes, and .git.
    path = url_path.split("/-/", 1)[0].strip("/")
    if path.endswith(".git"):
        path = path[:-4]
    return path


def _fetch_gitlab_repo(scheme: str, host: str, url_path: str,
                       fetch_readme: bool, max_depth: int) -> dict:
    base = f"{scheme}://{host}/api/v4"
    project = _gitlab_project_path(url_path)
    if not project or "/" not in project:
        return {"error": f"Cannot parse GitLab project path from URL: {host}{url_path}"}
    meta = _gitlab_get(base, f"/projects/{quote(project, safe='')}", params={"license": "true"})
    if meta is None:
        return {"error": f"Repository not found or inaccessible: {host}/{project}"}
    if isinstance(meta, dict) and "error" in meta:
        return meta

    pid = meta.get("id")
    branch = meta.get("default_branch") or "main"
    file_tree: list[str] = []
    tree_error = None
    tree = _gitlab_get(base, f"/projects/{pid}/repository/tree",
                       params={"recursive": "true", "per_page": "100", "ref": branch})
    if isinstance(tree, list):
        file_tree = sorted(
            it.get("path", "") for it in tree if it.get("path", "").count("/") < max_depth
        )
    elif isinstance(tree, dict) and "error" in tree:
        tree_error = tree["error"]

    lic = meta.get("license") or {}
    result: dict = {
        "full_name": meta.get("path_with_namespace"),
        "description": meta.get("description"),
        "private": meta.get("visibility") != "public",
        "stars": meta.get("star_count"),
        "forks": meta.get("forks_count"),
        "default_branch": branch,
        "last_push": meta.get("last_activity_at"),
        "license_spdx": lic.get("nickname") or lic.get("key"),
        "topics": meta.get("topics", []),
        "homepage": meta.get("web_url"),
        "open_issues": meta.get("open_issues_count"),
        "file_tree": file_tree,
        "host": "gitlab",
    }
    if tree_error:
        result["file_tree_error"] = tree_error
    if fetch_readme:
        result["readme"] = "(no README found)"
        for name in ("README.md", "README.rst", "README", "readme.md", "README.txt"):
            raw = _gitlab_raw_file(base, pid, name, branch)
            if raw is not None:
                result["readme"] = raw[:5000]
                break
    return result


def _gitlab_raw_file(base: str, pid, file_path: str, branch: str) -> Optional[str]:
    headers = {}
    token = os.environ.get("GITLAB_TOKEN", "")
    if token:
        headers["PRIVATE-TOKEN"] = token
    try:
        r = httpx.get(
            f"{base}/projects/{pid}/repository/files/{quote(file_path, safe='')}/raw",
            headers=headers, params={"ref": branch}, timeout=15, follow_redirects=True,
        )
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.text
    except httpx.HTTPError:
        return None


def _get(path: str, params: dict | None = None, _retries: int = 2) -> dict | list | None:
    cache_key = _cache_key(path, params)
    cached = _CACHE.get(cache_key)
    now = time.time()
    if cached and cached[0] > now:
        return cached[1]

    url = f"{_BASE}{path}"
    last_error: str = ""
    for attempt in range(_retries + 1):
        try:
            r = httpx.get(url, headers=_headers(), params=params, timeout=15, follow_redirects=True)
            if r.status_code == 404:
                _CACHE[cache_key] = (now + _CACHE_TTL_SECONDS, None)
                return None
            if r.status_code == 403 and r.headers.get("x-ratelimit-remaining") == "0":
                reset_at = _format_rate_limit_reset(r.headers.get("x-ratelimit-reset", ""))
                return {
                    "error": (
                        "GitHub API rate limit exceeded. "
                        "Set GITHUB_TOKEN to raise the limit to the authenticated quota. "
                        f"Rate limit resets at {reset_at}."
                    )
                }
            r.raise_for_status()
            payload = r.json()
            _CACHE[cache_key] = (now + _CACHE_TTL_SECONDS, payload)
            return payload
        except httpx.HTTPError as e:
            last_error = str(e)
            if attempt < _retries:
                time.sleep(1 * (attempt + 1))
    return {"error": last_error}


def _build_tree(owner: str, repo: str, max_depth: int) -> tuple[list[str], Optional[str]]:
    """Return (file paths up to max_depth levels, error message or None).

    Surfacing the error matters: an empty tree caused by a rate limit must not
    be indistinguishable from a genuinely empty repository.
    """
    data = _get(f"/repos/{owner}/{repo}/git/trees/HEAD", params={"recursive": "1"})
    if isinstance(data, dict) and "error" in data:
        return [], str(data["error"])
    if not data or "tree" not in data:
        return [], None
    paths = []
    for item in data["tree"]:
        path: str = item.get("path", "")
        depth = path.count("/")
        if depth < max_depth:
            paths.append(path)
    return sorted(paths), None


def fetch_github_repo(
    repo_url: str,
    fetch_readme: bool = True,
    max_depth: int = 2,
) -> str:
    """Return repo metadata, file tree, and README as a JSON string.

    Routes by host: GitHub and GitLab (incl. self-hosted) use their APIs; any
    other host returns a note telling the agent to clone the repo instead.
    """
    scheme, host, url_path = _host_and_path(repo_url)
    if _is_gitlab_host(host):
        return json.dumps(
            _fetch_gitlab_repo(scheme, host, url_path, fetch_readme, max_depth), indent=2
        )
    if not _is_github_host(host):
        return json.dumps(_nonstd_host_note(repo_url, host), indent=2)
    try:
        owner, repo = _parse_owner_repo(repo_url)
    except ValueError as e:
        return json.dumps({"error": str(e)})

    meta = _get(f"/repos/{owner}/{repo}")
    # Propagate real errors (rate limit, network) instead of misreporting a
    # public repository as missing.
    if isinstance(meta, dict) and "error" in meta:
        return json.dumps(meta)
    if not meta:
        return json.dumps({"error": f"Repository not found or inaccessible: {repo_url}"})

    file_tree, tree_error = _build_tree(owner, repo, max_depth)
    result: dict = {
        "full_name": meta.get("full_name"),
        "description": meta.get("description"),
        "private": meta.get("private"),
        "stars": meta.get("stargazers_count"),
        "forks": meta.get("forks_count"),
        "default_branch": meta.get("default_branch"),
        "last_push": meta.get("pushed_at"),
        "license_spdx": (meta.get("license") or {}).get("spdx_id"),
        "topics": meta.get("topics", []),
        "homepage": meta.get("homepage"),
        "open_issues": meta.get("open_issues_count"),
        "file_tree": file_tree,
    }
    if tree_error:
        result["file_tree_error"] = tree_error

    if fetch_readme:
        readme_data = _get(f"/repos/{owner}/{repo}/readme")
        if isinstance(readme_data, dict) and "content" in readme_data:
            import base64
            try:
                content = base64.b64decode(readme_data["content"]).decode("utf-8", errors="replace")
                result["readme"] = content[:5000]
            except Exception:
                result["readme"] = "(could not decode README)"
        elif isinstance(readme_data, dict) and "error" in readme_data:
            result["readme"] = f"(could not fetch README: {readme_data['error']})"
        else:
            result["readme"] = "(no README found)"

    return json.dumps(result, indent=2)


def fetch_file_content(repo_url: str, file_path: str, max_chars: int = 4000) -> str:
    """Return the raw text of a specific file in a GitHub or GitLab repository."""
    scheme, host, url_path = _host_and_path(repo_url)
    if _is_gitlab_host(host):
        base = f"{scheme}://{host}/api/v4"
        project = _gitlab_project_path(url_path)
        meta = _gitlab_get(base, f"/projects/{quote(project, safe='')}")
        if meta is None:
            return json.dumps({"error": f"Repository not found: {repo_url}"})
        if isinstance(meta, dict) and "error" in meta:
            return json.dumps(meta)
        branch = meta.get("default_branch") or "main"
        raw = _gitlab_raw_file(base, meta.get("id"), file_path, branch)
        if raw is None:
            return json.dumps({"error": f"File not found: {file_path}"})
        return raw[:max_chars] + (f"\n... (truncated at {max_chars} chars)" if len(raw) > max_chars else "")
    if not _is_github_host(host):
        return json.dumps(_nonstd_host_note(repo_url, host))
    try:
        owner, repo = _parse_owner_repo(repo_url)
    except ValueError as e:
        return json.dumps({"error": str(e)})

    data = _get(f"/repos/{owner}/{repo}/contents/{file_path}")
    if not data:
        return json.dumps({"error": f"File not found: {file_path}"})
    if isinstance(data, dict) and "error" in data:
        return json.dumps(data)
    if isinstance(data, list):
        # It's a directory listing
        names = [item.get("name") for item in data]
        return json.dumps({"directory_listing": names})

    if data.get("encoding") == "base64":
        import base64
        try:
            content = base64.b64decode(data["content"]).decode("utf-8", errors="replace")
        except Exception as e:
            return json.dumps({"error": f"Could not decode file: {e}"})
    elif data.get("encoding") == "none":
        # Files >1 MB come back with encoding "none" and empty content —
        # fetch the raw file instead of silently returning "".
        download_url = data.get("download_url")
        if not download_url:
            return json.dumps({
                "error": f"File too large to fetch via the contents API: {file_path} "
                         f"({data.get('size', '?')} bytes)"
            })
        try:
            raw = httpx.get(download_url, headers=_headers(), timeout=30, follow_redirects=True)
            raw.raise_for_status()
            content = raw.text
        except httpx.HTTPError as e:
            return json.dumps({"error": f"Could not download large file {file_path}: {e}"})
    else:
        content = data.get("content", "")

    if len(content) > max_chars:
        content = content[:max_chars] + f"\n... (truncated at {max_chars} chars)"
    return content


def check_license(repo_url: str) -> str:
    """Check whether the repo has an OSI-approved license (GitHub or GitLab)."""
    scheme, host, url_path = _host_and_path(repo_url)
    if _is_gitlab_host(host):
        base = f"{scheme}://{host}/api/v4"
        project = _gitlab_project_path(url_path)
        meta = _gitlab_get(base, f"/projects/{quote(project, safe='')}", params={"license": "true"})
        if meta is None:
            return json.dumps({"has_license": False, "spdx_id": None, "osi_approved": False,
                               "note": f"Project not found: {repo_url}"})
        if isinstance(meta, dict) and "error" in meta:
            return json.dumps(meta)
        lic = meta.get("license") or {}
        spdx = lic.get("nickname") or lic.get("key")
        if not spdx:
            return json.dumps({"has_license": False, "spdx_id": None, "osi_approved": False,
                               "note": "No license reported by the GitLab API."})
        return json.dumps({
            "has_license": True, "license_name": lic.get("name"), "spdx_id": spdx,
            "osi_approved": spdx in _OSI_APPROVED, "license_url": meta.get("web_url"),
        })
    if not _is_github_host(host):
        note = _nonstd_host_note(repo_url, host)
        note.update({"has_license": None, "osi_approved": None,
                     "note": "License unknown for this host — " + note["note"]})
        return json.dumps(note)
    try:
        owner, repo = _parse_owner_repo(repo_url)
    except ValueError as e:
        return json.dumps({"error": str(e)})

    data = _get(f"/repos/{owner}/{repo}/license")
    if not data:
        return json.dumps({
            "has_license": False,
            "spdx_id": None,
            "osi_approved": False,
            "note": "No license file detected via GitHub API.",
        })
    if "error" in data:
        return json.dumps(data)

    spdx = (data.get("license") or {}).get("spdx_id", "NOASSERTION")
    osi = spdx in _OSI_APPROVED
    return json.dumps({
        "has_license": True,
        "license_name": (data.get("license") or {}).get("name"),
        "spdx_id": spdx,
        "osi_approved": osi,
        "license_url": data.get("html_url"),
    })


def check_doi_or_archive(repo_url: str, doi_url: Optional[str] = None) -> str:
    """Check for persistent identifiers (releases, DOI badges, Zenodo links)."""
    try:
        owner, repo = _parse_owner_repo(repo_url)
    except ValueError as e:
        return json.dumps({"error": str(e)})

    result: dict = {
        "github_releases": [],
        "doi_in_readme": False,
        "doi_urls_found": [],
        "zenodo_found": False,
        "figshare_found": False,
        "software_heritage_found": False,
        "doi_url_provided": doi_url,
    }

    # Check releases. A rate-limit/network error must stay distinguishable
    # from "no releases" — the model would otherwise deny the Artifacts
    # Available badge based on a failed request.
    releases = _get(f"/repos/{owner}/{repo}/releases")
    if isinstance(releases, dict) and "error" in releases:
        result["releases_error"] = releases["error"]
    elif releases and isinstance(releases, list):
        result["github_releases"] = [
            {"tag": r.get("tag_name"), "published": r.get("published_at")}
            for r in releases[:5]
        ]

    # Scan README for DOI/archive badges
    readme_data = _get(f"/repos/{owner}/{repo}/readme")
    if isinstance(readme_data, dict) and "error" in readme_data:
        result["readme_error"] = readme_data["error"]
    elif readme_data and "content" in readme_data:
        import base64
        try:
            readme_text = base64.b64decode(readme_data["content"]).decode("utf-8", errors="replace")
        except Exception:
            readme_text = ""

        doi_matches = re.findall(r"https?://doi\.org/[^\s\)\]\"']+", readme_text)
        zenodo_matches = re.findall(r"https?://zenodo\.org/[^\s\)\]\"']+", readme_text)
        figshare_matches = re.findall(r"https?://figshare\.com/[^\s\)\]\"']+", readme_text)
        swh_matches = re.findall(r"https?://archive\.softwareheritage\.org/[^\s\)\]\"']+", readme_text)

        result["doi_in_readme"] = bool(doi_matches or zenodo_matches)
        result["doi_urls_found"] = (doi_matches + zenodo_matches)[:5]
        result["zenodo_found"] = bool(zenodo_matches)
        result["figshare_found"] = bool(figshare_matches)
        result["software_heritage_found"] = bool(swh_matches)

    # Verify explicit DOI URL if provided
    if doi_url:
        try:
            r = httpx.head(doi_url, timeout=10, follow_redirects=True)
            if r.status_code >= 400:
                # Many publisher landing pages reject HEAD (403/405) for
                # perfectly valid DOIs — retry with GET before concluding.
                r = httpx.get(doi_url, timeout=10, follow_redirects=True)
            result["doi_url_resolves"] = r.status_code < 400
        except Exception:
            result["doi_url_resolves"] = False

    return json.dumps(result, indent=2)
