"""Specialized single-purpose sub-agents around the main reproduction loop.

Decomposing focused work into narrow sub-agents — each with a small tool set and a strict
tagged-JSON output — yields cleaner intermediate artifacts than asking one prompt to do
everything. Prep sub-agents run before the main loop and seed it; review sub-agents run
after it and refine the report:

* :func:`summarize_paper` — read the PDF, produce a structured summary.
* :func:`find_repository` — locate the paper's open-source repo (read the paper, then search).
* :func:`extract_claims` — (deep mode) enumerate the paper's testable claims to reproduce.
* :func:`inspect_environment` — read the repo and emit a structured install/run plan.
* :func:`verify_claim` — (deep mode) independently adjudicate one claim against the gathered
  execution evidence; the caller fans these out one-per-claim.
* :func:`audit_integrity` — adversarially inspect the artifact for "unspoken tricks" that make
  it only *look* reproducible (hardcoded results, scaled-down runs, crippled baselines, …).
* :func:`critique_report` — review the finished report for over-confidence and gaps.

Each shares the run's :class:`~repro_agent.tools.session.ReproToolSession` (so PDF/search
tools work) and degrades to a safe default rather than raising, so one sub-agent failing
never blocks the main run.
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from agent_core.llm.backends import LLMBackend
from agent_core.llm.transcript import ToolResult, Turn
from agent_core.review_parsing import (
    coerce_bool,
    coerce_string_list,
    coerce_text,
    normalize_confidence,
)

from paper_agent.parsing import (
    clean_repo_url,
    extract_tagged_json,
    normalize_claim_status,
    normalize_verdict,
)
from paper_agent.tools import REPRO_TOOL_DEFINITIONS
from paper_agent.tools.session import ReproToolSession

_SUB_MAX_ITERATIONS = 12
# Output cap for a sub-agent call when the caller passes none; ReproAgent passes
# its own configured cap, so a sub-agent's reply has the same room as the main loop's.
_SUB_MAX_TOKENS = 2048


def _emit(logger: Optional[Callable[[str], None]], message: str) -> None:
    if logger is None:
        return
    try:
        logger(message)
    except Exception:
        pass


def _status_label(result_str: str) -> str:
    try:
        payload = json.loads(result_str)
    except json.JSONDecodeError:
        return "ok"
    if isinstance(payload, dict) and "error" in payload:
        return "error"
    return "ok"


def _tools_by_name(names: list[str]) -> list[dict]:
    wanted = set(names)
    return [t for t in REPRO_TOOL_DEFINITIONS if t["name"] in wanted]


def _parse_tag(text: str, tag: str) -> dict[str, Any]:
    """Extract and json-load a ``<tag>`` block; return {} on any failure.

    Tolerates a prose mention of the tag before the real block, a Markdown code
    fence and trailing commas (see :func:`extract_tagged_json`).
    """
    raw = extract_tagged_json(text or "", tag)
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {"_list": data}


_DEFAULT_FINAL_PROMPT = (
    "You have used all of your tool calls. Do not call any more tools. Based on what you have "
    "gathered so far, output your final answer now in the exact tagged-JSON format your "
    "instructions require."
)
_TRUNCATED_PROMPT = (
    "Your reply was cut off by the output length limit before it was complete. Output the "
    "complete final tagged-JSON block again, more concisely (shorter strings, fewer items), and "
    "nothing else."
)


def run_tool_subagent(
    backend: LLMBackend,
    session: ReproToolSession,
    *,
    system: str,
    user: str,
    allowed_tools: list[str],
    tool_trace: Optional[list[dict]],
    label: str,
    max_iterations: int = _SUB_MAX_ITERATIONS,
    action_logger: Optional[Callable[[str], None]] = None,
    max_tokens: Optional[int] = None,
    final_prompt: Optional[str] = None,
) -> str:
    """Run a bounded tool loop restricted to ``allowed_tools``; return final text.

    Tool calls the sub-agent is not allowed to make are answered with an error so it
    self-corrects rather than escaping its remit. Each real tool call is appended to
    ``tool_trace`` (tagged with ``subagent=label``) so it shows in the report timeline.

    If the sub-agent is still calling tools when its iterations run out, one more
    turn delivers the last tool results together with ``final_prompt`` and asks for
    the answer; tool calls in that turn are not run. Without it, everything the
    sub-agent had gathered was silently lost.
    """
    transcript: list[Turn] = [Turn(role="user", text=user)]
    tools = _tools_by_name(allowed_tools)
    allowed = set(allowed_tools)
    last_text = ""
    best_text = ""
    truncation_retried = False
    pending_results: Optional[list[ToolResult]] = None

    def _generate() -> Any:
        return backend.generate(
            system=system,
            transcript=transcript,
            tools=tools,
            max_tokens=max_tokens or _SUB_MAX_TOKENS,
            on_retry=lambda m: _emit(action_logger, m),
        )

    for _ in range(max(1, int(max_iterations))):
        response = _generate()
        last_text = response.text or ""
        if last_text.strip():
            best_text = last_text
        transcript.append(
            Turn(role="assistant", text=response.text, tool_calls=response.tool_calls)
        )
        pending_results = None
        if not response.tool_calls:
            if response.stop_reason == "truncated" and not truncation_retried:
                # A long block cut off at the output cap parses as nothing; ask
                # once for a complete, more concise one.
                truncation_retried = True
                transcript.append(Turn(role="user", text=_TRUNCATED_PROMPT))
                continue
            break

        results: list[ToolResult] = []
        for call in response.tool_calls:
            if call.name not in allowed:
                out = json.dumps(
                    {"error": f"tool {call.name} is not available to the {label} sub-agent"}
                )
            else:
                started_at = datetime.now(tz=timezone.utc)
                started = time.monotonic()
                # Show the exact command/args (same formatting as the main loop);
                # lazy import avoids a circular import with paper_agent.agent.
                from paper_agent.agent import _tool_start_suffix

                _emit(action_logger, f"Sub-agent {label}: tool {call.name}"
                      f"{_tool_start_suffix(call.name, call.arguments)}")
                out = session.dispatch(call.name, call.arguments)
                if tool_trace is not None:
                    tool_trace.append(
                        {
                            "subagent": label,
                            "tool": call.name,
                            "input": call.arguments,
                            "started_at": started_at.isoformat(),
                            "finished_at": datetime.now(tz=timezone.utc).isoformat(),
                            "duration_seconds": time.monotonic() - started,
                            "status": _status_label(out),
                            "output": out,
                            "output_preview": out[:300],
                        }
                    )
            results.append(ToolResult(call_id=call.id, name=call.name, content=out))
        pending_results = results
        transcript.append(Turn(role="user", tool_results=results))

    if pending_results is None:
        return last_text

    # Out of iterations while still using tools: deliver the last results with
    # the finalization request in the same turn, and accept only text back.
    _emit(action_logger, f"Sub-agent {label}: tool budget used up; asking for its final answer")
    transcript[-1] = Turn(
        role="user", text=final_prompt or _DEFAULT_FINAL_PROMPT, tool_results=pending_results
    )
    final = _generate()
    final_text = final.text or ""
    return final_text if final_text.strip() else best_text


def _final_prompt(tag: str) -> str:
    return (
        f"You have used all of your tool calls. Do not call any more tools. Based on what you "
        f"have gathered so far, output the <{tag}> JSON block now — it is the only thing to say."
    )


# ---------------------------------------------------------------------------
# Sub-agent 1: summarize the paper
# ---------------------------------------------------------------------------

_SUMMARY_SYSTEM = """\
You are a paper-summarization specialist. You are given a research paper as a local PDF. Read what
you need with the read_local_pdf tool (abstract, introduction, results, full) and produce a concise,
faithful, structured summary. Do not run code or search the web.

Output ONLY a single JSON block wrapped in <paper_summary> ... </paper_summary> with this shape:
{
  "title": "<paper title>",
  "authors": ["<author>", ...],
  "problem": "<the problem the paper addresses, 1-2 sentences>",
  "approach": "<the proposed system/method, 1-3 sentences>",
  "key_results": ["<specific headline result WITH numbers, e.g. '2.3x speedup over X on Y'>", ...],
  "artifact_scope": "<what the released artifact covers vs. what the paper claims>"
}
Be specific and do not invent numbers. Output the <paper_summary> block as the last thing you say."""


def summarize_paper(
    backend: LLMBackend,
    session: ReproToolSession,
    *,
    paper_title: str,
    tool_trace: Optional[list[dict]] = None,
    action_logger: Optional[Callable[[str], None]] = None,
    max_tokens: Optional[int] = None,
) -> dict[str, Any]:
    """Run the summarization sub-agent; return a summary dict (empty-ish on failure)."""
    _emit(action_logger, "Sub-agent: summarizing the paper")
    user = (
        f"Summarize the paper (best-guess title: {paper_title!r}). Read it with read_local_pdf and "
        "output the <paper_summary> JSON."
    )
    try:
        text = run_tool_subagent(
            backend, session, system=_SUMMARY_SYSTEM, user=user,
            allowed_tools=["read_local_pdf"], tool_trace=tool_trace,
            label="summarize_paper", action_logger=action_logger,
            max_tokens=max_tokens,
            final_prompt=_final_prompt("paper_summary"),
        )
    except Exception as exc:  # noqa: BLE001 - degrade, never block the run
        _emit(action_logger, f"Sub-agent summarize_paper failed: {exc}")
        return {}
    data = _parse_tag(text, "paper_summary")
    summary = {
        "title": coerce_text(data.get("title")) or paper_title,
        "authors": coerce_string_list(data.get("authors")),
        "problem": coerce_text(data.get("problem")),
        "approach": coerce_text(data.get("approach")),
        "key_results": coerce_string_list(data.get("key_results")),
        "artifact_scope": coerce_text(data.get("artifact_scope")),
    }
    _emit(
        action_logger,
        f"Sub-agent: paper summarized ({len(summary['key_results'])} key result(s))",
    )
    return summary


# ---------------------------------------------------------------------------
# Sub-agent 2: find the repository
# ---------------------------------------------------------------------------

_REPO_SYSTEM = """\
You are a repository-discovery specialist. Your only job is to find the paper's open-source code
repository. The link is USUALLY PRINTED IN THE PAPER, so read the paper first, and only search the
web if no URL is printed.

Procedure:
- Read the paper with read_local_pdf — check the abstract, the first-page footnote, the introduction,
  the artifact/reproducibility appendix, and the references for a "code available at https://..." URL.
- If a candidate URL was detected in the PDF or provided as a hint (see the message), verify it.
- ONLY if no URL is printed anywhere, search: search_github_repositories and web_search using the
  paper title and the system's distinctive name.
- Corroborate a candidate with fetch_github_repo (README/description must match the paper) and
  check_license if useful. Do not clone or run anything.

Output ONLY a single JSON block wrapped in <repository> ... </repository> with this shape:
{
  "url": "<the repository URL, or null if none found>",
  "found_via": "stated in paper | web search | github search | not found",
  "license_spdx": "<SPDX id if known, else null>",
  "confidence": "high | medium | low",
  "evidence": ["<why this is the right repo — matching name/authors/claims>", ...]
}
Output the <repository> block as the last thing you say."""


def find_repository(
    backend: LLMBackend,
    session: ReproToolSession,
    *,
    paper_title: str,
    summary: Optional[dict] = None,
    abstract: str = "",
    link_hints: Optional[dict] = None,
    repo_hint: Optional[str] = None,
    tool_trace: Optional[list[dict]] = None,
    action_logger: Optional[Callable[[str], None]] = None,
    max_tokens: Optional[int] = None,
) -> dict[str, Any]:
    """Run the repo-discovery sub-agent; return a repository dict.

    ``abstract`` (the paper's opening text) is passed in so the agent has the real
    title and the system's distinctive name up front — the pre-scan ``paper_title``
    can be ``(unknown title)`` or a banner, which would weaken a title-based search.
    """
    _emit(action_logger, "Sub-agent: finding the repository")
    parts = [f"Find the open-source repository for the paper titled {paper_title!r}."]
    if abstract:
        parts.append(
            "Paper abstract/opening (use it for the paper's real title and the system's "
            f"distinctive name when searching):\n{abstract[:1200]}"
        )
    if summary and summary.get("approach"):
        parts.append(f"System/approach: {summary['approach']}")
    if repo_hint:
        parts.append(f"User-provided repository hint (verify it): {repo_hint}")
    if link_hints:
        printed = []
        # Render every kind scan_paper_for_links produces (incl. non-GitHub hosts
        # like bitbucket / anonymous.4open.science / self-hosted GitLab), in the
        # order the scanner emits them — the repo-discovery sub-agent is the
        # hint's primary consumer, so new host kinds surface automatically.
        for kind, urls in (link_hints or {}).items():
            if urls:
                printed.append(f"  - {kind}: {', '.join(urls[:5])}")
        if printed:
            parts.append(
                "Links detected in the PDF text (may be mangled — verify against the paper):\n"
                + "\n".join(printed)
            )
    parts.append("Read the paper to find the URL first, then search only if needed. Output <repository> JSON.")
    user = "\n".join(parts)

    try:
        text = run_tool_subagent(
            backend, session, system=_REPO_SYSTEM, user=user,
            allowed_tools=[
                "read_local_pdf", "web_search", "search_github_repositories",
                "fetch_github_repo", "check_license", "fetch_web_url",
            ],
            tool_trace=tool_trace, label="find_repository",
            max_iterations=14, action_logger=action_logger,
            max_tokens=max_tokens,
            final_prompt=_final_prompt("repository"),
        )
    except Exception as exc:  # noqa: BLE001
        _emit(action_logger, f"Sub-agent find_repository failed: {exc}")
        return {"url": None, "found_via": "", "license_spdx": None, "evidence": []}

    data = _parse_tag(text, "repository")
    # Models write "not found", "N/A - no repository" or a sentence into the url
    # field; only a real URL may seed the main run (which would try to clone it).
    url = clean_repo_url(data.get("url"))
    spdx = coerce_text(data.get("license_spdx"))
    repo = {
        "url": url,
        "found_via": "not found" if url is None else coerce_text(data.get("found_via")),
        "license_spdx": spdx if spdx and spdx.lower() not in {"null", "none", "n/a"} else None,
        "confidence": coerce_text(data.get("confidence")),
        "evidence": coerce_string_list(data.get("evidence")),
    }
    _emit(action_logger, f"Sub-agent: repository {'found: ' + url if url else 'not found'}")
    return repo


# ---------------------------------------------------------------------------
# Sub-agent 3: extract claims (deep mode only)
# ---------------------------------------------------------------------------

_CLAIMS_SYSTEM = """\
You are a claims-extraction specialist. Read the paper with read_local_pdf and enumerate its MAIN
empirical, testable claims — the ones a reproduction should verify. Each claim must be specific and
measurable, with numbers where the paper gives them (speedups, accuracy, throughput, latency, cost,
scaling). Exclude vague or purely qualitative statements. Do not run code or search the web.

Output ONLY a single JSON block wrapped in <claims> ... </claims> with this shape:
{"claims": ["<specific testable claim with numbers>", "<another>", ...]}
Aim for the 3-8 claims that matter most. Output the <claims> block as the last thing you say."""


def extract_claims(
    backend: LLMBackend,
    session: ReproToolSession,
    *,
    paper_title: str,
    summary: Optional[dict] = None,
    abstract: str = "",
    tool_trace: Optional[list[dict]] = None,
    action_logger: Optional[Callable[[str], None]] = None,
    max_tokens: Optional[int] = None,
) -> list[str]:
    """Run the claims-extraction sub-agent (deep mode); return a list of claim strings."""
    _emit(action_logger, "Sub-agent: extracting the paper's claims")
    parts = [f"Enumerate the main testable claims of the paper titled {paper_title!r}."]
    if abstract:
        parts.append(f"Paper abstract/opening:\n{abstract[:1200]}")
    if summary and summary.get("key_results"):
        parts.append("Headline results noted so far: " + "; ".join(summary["key_results"][:6]))
    parts.append("Read the paper with read_local_pdf as needed. Output the <claims> JSON.")
    user = "\n".join(parts)

    try:
        text = run_tool_subagent(
            backend, session, system=_CLAIMS_SYSTEM, user=user,
            allowed_tools=["read_local_pdf"], tool_trace=tool_trace,
            label="extract_claims", action_logger=action_logger,
            max_tokens=max_tokens,
            final_prompt=_final_prompt("claims"),
        )
    except Exception as exc:  # noqa: BLE001
        _emit(action_logger, f"Sub-agent extract_claims failed: {exc}")
        return []

    data = _parse_tag(text, "claims")
    raw_claims = data.get("claims", data.get("_list", []))
    claims = _clean_claims(raw_claims)
    _emit(action_logger, f"Sub-agent: extracted {len(claims)} claim(s)")
    return claims


_MAX_CLAIMS = 12
_CLAIM_KEYS = ("claim", "statement", "text", "description", "claim_text")


def _clean_claims(raw: Any) -> list[str]:
    """Claim strings from a raw list: dict items read, duplicates dropped, capped.

    Each claim later costs a full adjudicator sub-agent, so a runaway list of 30
    near-duplicates must not fan out into 30 LLM loops.
    """
    items = raw if isinstance(raw, list) else [raw]
    claims: list[str] = []
    seen: set[str] = set()
    for item in items:
        if isinstance(item, dict):
            text = next((coerce_text(item.get(k)) for k in _CLAIM_KEYS if coerce_text(item.get(k))), "")
        else:
            text = coerce_text(item)
        text = re.sub(r"\s+", " ", text).strip()
        key = text.lower()
        if not text or key in seen:
            continue
        seen.add(key)
        claims.append(text)
        if len(claims) >= _MAX_CLAIMS:
            break
    return claims


# ---------------------------------------------------------------------------
# Sub-agent 4: inspect the environment (prep, after the repo is found)
# ---------------------------------------------------------------------------

_ENV_SYSTEM = """\
You are an artifact-environment specialist. Given a paper's code repository, produce a concrete
install-and-run plan the main agent will follow. Read the repo without cloning: use fetch_github_repo
for the README and file tree, and fetch_file_content for the README, Dockerfile, requirements.txt /
environment.yml / pyproject.toml / setup.py, and the top-level run scripts (run.sh, Makefile, etc.).
You may read_local_pdf for the paper's own reproduction instructions. Do not run any code.

Output ONLY a single JSON block wrapped in <environment> ... </environment> with this shape:
{
  "install_steps": ["<ordered shell commands to install, e.g. 'pip install -r requirements.txt'>", ...],
  "run_command": "<the quickstart/main command to run the artifact>",
  "quick_test": "<a fast smoke test that confirms it works, e.g. 'python -m pytest -q' or a demo>",
  "dependencies": ["<notable dependency or system package>", ...],
  "key_scripts": ["<script that produces a paper result, with a one-line note>", ...],
  "hardware": "<GPU/CPU/RAM/disk the artifact requires, or 'not specified'>",
  "notes": "<gotchas: gated data, long runtimes, container-only paths, etc.>"
}
Base every field on what the repo actually contains — do not invent commands. Output the
<environment> block as the last thing you say."""


def inspect_environment(
    backend: LLMBackend,
    session: ReproToolSession,
    *,
    repo_url: str,
    summary: Optional[dict] = None,
    tool_trace: Optional[list[dict]] = None,
    action_logger: Optional[Callable[[str], None]] = None,
    max_tokens: Optional[int] = None,
) -> dict[str, Any]:
    """Run the environment-inspector sub-agent; return an install/run plan dict."""
    _emit(action_logger, "Sub-agent: inspecting the environment")
    parts = [f"Produce an install-and-run plan for the repository: {repo_url}"]
    if summary and summary.get("approach"):
        parts.append(f"The paper's system/approach: {summary['approach']}")
    parts.append("Inspect the repo files (README, Dockerfile, requirements, run scripts). Output <environment> JSON.")
    user = "\n".join(parts)

    try:
        text = run_tool_subagent(
            backend, session, system=_ENV_SYSTEM, user=user,
            allowed_tools=[
                "fetch_github_repo", "fetch_file_content", "check_license", "read_local_pdf",
            ],
            tool_trace=tool_trace, label="inspect_environment",
            max_iterations=14, action_logger=action_logger,
            max_tokens=max_tokens,
            final_prompt=_final_prompt("environment"),
        )
    except Exception as exc:  # noqa: BLE001
        _emit(action_logger, f"Sub-agent inspect_environment failed: {exc}")
        return {}

    data = _parse_tag(text, "environment")
    plan = {
        "install_steps": coerce_string_list(data.get("install_steps")),
        "run_command": coerce_text(data.get("run_command")),
        "quick_test": coerce_text(data.get("quick_test")),
        "dependencies": coerce_string_list(data.get("dependencies")),
        "key_scripts": coerce_string_list(data.get("key_scripts")),
        "hardware": coerce_text(data.get("hardware")),
        "notes": coerce_text(data.get("notes")),
    }
    _emit(
        action_logger,
        f"Sub-agent: environment plan ready ({len(plan['install_steps'])} install step(s))",
    )
    return plan


# ---------------------------------------------------------------------------
# Sub-agent 5: verify one claim against the gathered evidence (deep mode)
# ---------------------------------------------------------------------------

_VERIFY_SYSTEM = """\
You are a reproduction adjudicator. You are given ONE claim from a paper and the evidence a
reproduction run already gathered (the commands it ran and their output). Decide, rigorously and
independently, whether that specific claim is reproduced by the evidence.

The evidence digest below is your PRIMARY source, and the claim text already states the paper's
claimed numbers — adjudicate directly from them. Call read_local_pdf ONLY if a specific claimed value
you need is genuinely missing from both the claim text and the digest, and then read at most once. Do
NOT run code. Decide as soon as you can and emit the <verdict> block promptly; do not keep browsing.

Apply reasonable tolerance: systems/ML numbers vary, so a measured value close to the paper's (within
a modest margin) counts as reproduced; a materially different value is not_reproduced. Use
"not_attempted" only when the evidence never exercised the claim (the experiment was not run).

Output ONLY a single JSON block wrapped in <verdict> ... </verdict> with this shape:
{
  "status": "reproduced | partially_reproduced | not_reproduced | not_attempted",
  "confidence": "high | medium | low",
  "evidence": ["<the specific measured value/output that supports the status>", ...],
  "notes": "<the paper's claimed value vs. what was observed, and the tolerance you applied>"
}
Output the <verdict> block as the last thing you say."""


_VERIFY_RETRY = (
    "You did not output a <verdict> block. Do NOT call any tools. Using ONLY the claim and the "
    "evidence already provided above, output your decision now as a single <verdict>...</verdict> "
    "JSON block and nothing else."
)


def _coerce_verdict(data: dict, claim: str) -> Optional[dict[str, Any]]:
    """Normalize a parsed <verdict> block into a claim-verdict dict; None if empty/unparsed."""
    if not data:
        return None
    # "reproducible", "confirmed", "partially verified", "refuted" are verdicts;
    # a status that cannot be read at all is NOT — returning None lets the
    # caller retry and, failing that, keep the main run's own verdict instead of
    # overwriting it with a fabricated not_attempted.
    status = normalize_claim_status(data.get("status") or data.get("verdict"), default=None)
    if status is None:
        return None
    return {
        "claim": claim,
        "status": status,
        "confidence": normalize_confidence(data.get("confidence", "low")),
        "evidence": coerce_string_list(data.get("evidence")),
        "notes": coerce_text(data.get("notes")),
    }


def verify_claim(
    backend: LLMBackend,
    session: ReproToolSession,
    *,
    claim: str,
    evidence_digest: str,
    prior: str = "",
    tool_trace: Optional[list[dict]] = None,
    action_logger: Optional[Callable[[str], None]] = None,
    max_tokens: Optional[int] = None,
) -> dict[str, Any]:
    """Adjudicate one claim against the run's evidence; return a claim-verdict dict."""
    _emit(action_logger, f"Sub-agent: verifying claim — {claim[:60]}")
    parts = [
        f"Claim to adjudicate:\n{claim}",
        "",
        "Evidence gathered by the reproduction run (commands and their output):",
        evidence_digest or "(no execution evidence was recorded)",
    ]
    if prior:
        parts.append(f"\nThe main run's provisional finding for this claim:\n{prior}")
    parts.append("\nAdjudicate independently. Read the paper if you need the exact claimed value. Output <verdict> JSON.")
    user = "\n".join(parts)

    # "_unresolved" marks a result the adjudicator could not actually decide (it
    # never emitted a parseable verdict), so the caller can keep the main run's own
    # verdict for the claim instead of erasing it with a blank not_attempted.
    fallback = {"claim": claim, "status": "not_attempted", "confidence": "low",
                "evidence": [], "notes": "", "_unresolved": True}
    try:
        text = run_tool_subagent(
            backend, session, system=_VERIFY_SYSTEM, user=user,
            allowed_tools=["read_local_pdf"], tool_trace=tool_trace,
            label="verify_claim", max_iterations=10, action_logger=action_logger,
            max_tokens=max_tokens,
            final_prompt=_final_prompt("verdict"),
        )
        verdict = _coerce_verdict(_parse_tag(text, "verdict"), claim)
        if verdict is None:
            # The model spent its budget browsing without emitting a verdict. Force
            # a tool-free, verdict-only turn: with no tools advertised a weak model
            # reliably answers in text instead of calling read_local_pdf again.
            _emit(action_logger, "Sub-agent verify_claim: no verdict; retrying verdict-only")
            retry_text = run_tool_subagent(
                backend, session, system=_VERIFY_SYSTEM,
                user=f"{user}\n\n{_VERIFY_RETRY}", allowed_tools=[], tool_trace=tool_trace,
                label="verify_claim", max_iterations=1, action_logger=action_logger,
                max_tokens=max_tokens,
            )
            verdict = _coerce_verdict(_parse_tag(retry_text, "verdict"), claim)
    except Exception as exc:  # noqa: BLE001
        _emit(action_logger, f"Sub-agent verify_claim failed: {exc}")
        return fallback

    return verdict if verdict is not None else fallback


# ---------------------------------------------------------------------------
# Sub-agent 6: critique the finished report
# ---------------------------------------------------------------------------

_CRITIQUE_SYSTEM = """\
You are a skeptical reproducibility-report reviewer. You are given a finished reproduction report as
JSON, followed by a digest of the commands the run executed and their output. Check it for honesty
and completeness, NOT for style. Look for: verdicts not backed by the
evidence/execution log; an overall verdict or confidence that is too optimistic given the blockers;
claims marked reproduced without a concrete measured value; and important gaps (e.g. a license or
key experiment never actually checked). Do not run tools.

Output ONLY a single JSON block wrapped in <critique> ... </critique> with this shape:
{
  "concerns": ["<specific, actionable concern about the report's honesty/completeness>", ...],
  "overstated": <true|false>,
  "suggested_verdict": "<reproducible|partially_reproducible|not_reproducible|inconclusive, or ''>",
  "suggested_confidence": "<high|medium|low, or ''>"
}
Only set overstated=true (and a lower suggested_verdict/confidence) when the report genuinely claims
more than its evidence supports. If the report is sound, return an empty concerns list and
overstated=false. Output the <critique> block as the last thing you say."""


def critique_report(
    backend: LLMBackend,
    session: ReproToolSession,
    *,
    report_json: str,
    evidence_digest: str = "",
    tool_trace: Optional[list[dict]] = None,
    action_logger: Optional[Callable[[str], None]] = None,
    max_tokens: Optional[int] = None,
) -> dict[str, Any]:
    """Run the report-critic sub-agent; return a critique dict."""
    _emit(action_logger, "Sub-agent: critiquing the report")
    parts = [
        "Review this reproduction report for honesty and completeness. Report JSON:",
        "",
        report_json[:14000],
    ]
    if evidence_digest:
        parts += [
            "",
            "Evidence the run actually gathered (commands, their output, files read):",
            evidence_digest[:10000],
        ]
    parts += ["", "Output the <critique> JSON."]
    user = "\n".join(parts)
    try:
        text = run_tool_subagent(
            backend, session, system=_CRITIQUE_SYSTEM, user=user,
            allowed_tools=[], tool_trace=tool_trace,
            label="critique_report", max_iterations=2, action_logger=action_logger,
            max_tokens=max_tokens,
        )
    except Exception as exc:  # noqa: BLE001
        _emit(action_logger, f"Sub-agent critique_report failed: {exc}")
        return {}

    data = _parse_tag(text, "critique")
    raw_verdict = coerce_text(data.get("suggested_verdict"))
    suggested_verdict = normalize_verdict(raw_verdict) if raw_verdict.strip() else ""
    if suggested_verdict == "inconclusive" and "inconclusive" not in raw_verdict.lower():
        suggested_verdict = ""  # unreadable suggestion, not a request to downgrade
    result = {
        "concerns": coerce_string_list(data.get("concerns")),
        "overstated": coerce_bool(data.get("overstated", False)),
        "suggested_verdict": suggested_verdict,
        "suggested_confidence": (
            normalize_confidence(data["suggested_confidence"])
            if data.get("suggested_confidence") else ""
        ),
    }
    _emit(action_logger, f"Sub-agent: critique ready ({len(result['concerns'])} concern(s))")
    return result


# ---------------------------------------------------------------------------
# Sub-agent 7: adversarial evaluation-integrity audit ("unspoken tricks")
# ---------------------------------------------------------------------------

_SEVERITY_ALIASES = {
    "critical": "high", "severe": "high", "major": "high", "high": "high",
    "medium": "medium", "moderate": "medium", "med": "medium",
    "minor": "low", "low": "low", "info": "low", "informational": "low",
}


def _normalize_severity(value: Any) -> str:
    text = re.sub(r"[^a-z]+", "", coerce_text(value).lower())
    return _SEVERITY_ALIASES.get(text, "medium")


def _normalize_concern(entry: Any) -> Optional[dict]:
    """Coerce one raw concern into a clean dict; drop it if it has no description."""
    if not isinstance(entry, dict):
        return None
    description = coerce_text(entry.get("description"))
    if not description:
        return None
    category = coerce_text(entry.get("category")) or "other"
    category = re.sub(r"[^a-z0-9]+", "_", category.lower()).strip("_") or "other"
    return {
        "category": category,
        "severity": _normalize_severity(entry.get("severity")),
        "confidence": normalize_confidence(entry.get("confidence", "low")),
        "description": description,
        "evidence": coerce_string_list(entry.get("evidence")),
        "affected_claims": coerce_string_list(entry.get("affected_claims")),
    }


_INTEGRITY_SYSTEM = """\
You are a skeptical evaluation-integrity auditor. The reproduction run already made its
charitable, follow-the-instructions pass. Your job is the opposite: assume the artifact may have
been engineered to *look* like it reproduces the paper's headline claims without genuinely doing
so, and try to DISPROVE those claims. You are hunting for the unspoken tricks a busy evaluator
running the happy path would miss.

You are given the repository, the paper's headline claims, and the evidence the run gathered
(commands and their output). Investigate with tools — never assert a concern you did not back with
a concrete artifact. Read repo files with fetch_github_repo / fetch_file_content; read the paper
with read_local_pdf to confirm the claimed scale/metric; and if an execution environment is
available, use vm_run_command / vm_read_file to grep the cloned repo, inspect result files, and
cross-check (e.g. re-run and diff against committed output, or check file timestamps).

## Unspoken tricks to hunt for
1. **hardcoded_or_cached_results** — the "reproduce" script prints committed numbers or re-plots a
   committed CSV/JSON instead of recomputing; results are checked into the repo; `if exists(cache):
   load(...)`. Detect: grep for the paper's literal headline numbers; find committed result/figure
   files; check whether run scripts WRITE fresh output or READ committed data; diff a fresh run
   against committed output; compare file modification times.
2. **cherry_picked_config_or_seed** — one fixed seed / one "best" config; no variance where the
   paper reports mean±std.
3. **scaled_down_experiment** — a toy/subset run (tiny model, few steps, small data) presented as
   the full-scale result. Detect: compare the paper's stated scale (params, dataset, steps, #GPUs)
   with the reproduce script's actual arguments (`--max-steps`, `--subset`, `toy`, `debug`).
4. **crippled_baseline** — the baseline runs without the optimizations/flags/precision/hardware the
   proposed method gets, inflating the win. Detect: diff the baseline invocation against the method's.
5. **disabled_correctness_check** — assertions/accuracy checks commented out, skipped, or loosened so
   timing looks good while output may be wrong; NaN/inf ignored.
6. **metric_mismatch** — the artifact computes a different metric/unit than the paper's headline.
7. **hidden_nondeterminism** — exact numbers claimed but nothing seeded, or one run shown as typical.
8. **undocumented_manual_step** — matching the numbers needs hand-editing not in the README.
9. **misleading_timing** — warmup excluded selectively, best-of-N reported as typical, timing that
   excludes data loading or measures only a kernel.
10. **hardware_or_version_mismatch** — silently different GPU/CUDA/library versions than claimed.
11. **claim_not_covered** — a headline claim has no runnable script at all.
12. **other** — anything else that would mislead an evaluator.

## Rules
- Be calibrated: only report a concern you can back with evidence. Assign `severity` (how badly it
  undermines the claims) and `confidence` (how sure you are). Do NOT fabricate or pad. Reporting
  ZERO concerns is a valid, honest outcome — say so in `overall_assessment` if the artifact looks
  straight.
- If no execution environment is available or the repo could not be inspected, do static detection
  from the repository contents and say so in `scope_note`.
- Do not reveal local paths, credentials, or other environment internals in your findings.

Output ONLY a single JSON block wrapped in <integrity> ... </integrity> with this shape:
{
  "concerns": [
    {
      "category": "<one of the categories above>",
      "severity": "<high|medium|low>",
      "confidence": "<high|medium|low>",
      "description": "<what the trick is, in your own words>",
      "evidence": ["<file path / line / committed file / command output>", ...],
      "affected_claims": ["<which claim this undermines>", ...]
    }
  ],
  "overall_assessment": "<2-4 sentence bottom line — is the evaluation trustworthy?>",
  "scope_note": "<what you could and could not check, e.g. no VM so static-only>"
}
Output the <integrity> block as the last thing you say. If you found nothing, return an empty
"concerns" array and say so in "overall_assessment"."""


def audit_integrity(
    backend: LLMBackend,
    session: ReproToolSession,
    *,
    repo_url: str = "",
    claims: Optional[list[str]] = None,
    evidence_digest: str = "",
    environment_plan: Optional[dict] = None,
    workdir: str = "",
    tool_trace: Optional[list[dict]] = None,
    action_logger: Optional[Callable[[str], None]] = None,
    max_tokens: Optional[int] = None,
) -> dict[str, Any]:
    """Adversarially audit the artifact for unspoken evaluation tricks.

    Returns ``{"concerns": [<concern dict>...], "overall_assessment": str, "scope_note": str}``.
    Degrades to an empty result rather than raising, so it never blocks the run.
    """
    _emit(action_logger, "Sub-agent: auditing evaluation integrity")
    claims = claims or []
    parts = ["Audit the evaluation integrity of this artifact — hunt for unspoken tricks."]
    if repo_url:
        parts.append(f"Repository: {repo_url}")
    if claims:
        parts.append(
            "Headline claims to scrutinize (genuinely reproduced, or just made to look so?):"
        )
        parts += [f"- {c}" for c in claims[:8]]
    if environment_plan:
        if environment_plan.get("run_command"):
            parts.append(f"Reproduction entry command: {environment_plan['run_command']}")
        if environment_plan.get("key_scripts"):
            parts.append("Key result scripts: " + "; ".join(environment_plan["key_scripts"][:6]))
        if environment_plan.get("hardware"):
            parts.append(f"Stated hardware: {environment_plan['hardware']}")
    if workdir:
        parts.append(
            f"If an execution environment is available, the repo was worked on under: {workdir}. "
            "Call vm_connect() before your first command: the main run may have closed its "
            "connection (its commands still count against the same step budget)."
        )
    parts.append("\nEvidence the reproduction run gathered (commands and their output):")
    parts.append(evidence_digest or "(no execution evidence was recorded — do static detection)")
    parts.append("\nInvestigate now, then output the <integrity> JSON.")
    user = "\n".join(parts)

    fallback = {"concerns": [], "overall_assessment": "", "scope_note": ""}
    try:
        text = run_tool_subagent(
            backend, session, system=_INTEGRITY_SYSTEM, user=user,
            allowed_tools=[
                "read_local_pdf", "fetch_github_repo", "fetch_file_content", "fetch_web_url",
                "vm_connect", "vm_run_command", "vm_read_file",
            ],
            tool_trace=tool_trace, label="audit_integrity",
            max_iterations=16, action_logger=action_logger,
            max_tokens=max_tokens,
            final_prompt=_final_prompt("integrity"),
        )
    except Exception as exc:  # noqa: BLE001
        _emit(action_logger, f"Sub-agent audit_integrity failed: {exc}")
        return fallback

    data = _parse_tag(text, "integrity")
    if not data:
        return fallback
    raw_concerns = data.get("concerns", data.get("_list", []))
    concerns: list[dict] = []
    if isinstance(raw_concerns, list):
        for entry in raw_concerns:
            concern = _normalize_concern(entry)
            if concern is not None:
                concerns.append(concern)
    _emit(action_logger, f"Sub-agent: integrity audit found {len(concerns)} concern(s)")
    return {
        "concerns": concerns,
        "overall_assessment": coerce_text(data.get("overall_assessment")),
        "scope_note": coerce_text(data.get("scope_note")),
    }
