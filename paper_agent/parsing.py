"""Parse, normalize, and validate the model's ``<repro_report>`` JSON.

Provider-agnostic: it operates on the assistant's final text. Reuses the AE
reviewer's battle-tested coercion helpers (``coerce_*``, ``humanize_free_text``,
``extract_execution_log``) so free-text cleanup and the VM execution record
behave identically across both tools.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from agent_core.review_parsing import (
    coerce_bool,
    coerce_string_list,
    coerce_text,
    extract_execution_log,
    humanize_free_text,
    normalize_confidence,
)

from paper_agent.schema import (
    ClaimVerdict,
    PaperInfo,
    PlanStep,
    ReproReport,
    RepoInfo,
)

MAX_REPAIR_ATTEMPTS = 3

_VERDICTS = {"reproducible", "partially_reproducible", "not_reproducible", "inconclusive"}
_CLAIM_STATUSES = {"reproduced", "partially_reproduced", "not_reproduced", "not_attempted"}
_STEP_STATUSES = {"completed", "failed", "skipped", "partial"}

_VERDICT_ALIASES = {
    "reproduced": "reproducible",
    "fully_reproducible": "reproducible",
    "partial": "partially_reproducible",
    "partially": "partially_reproducible",
    "partial_reproducible": "partially_reproducible",
    "not_reproduced": "not_reproducible",
    "irreproducible": "not_reproducible",
    "failed": "not_reproducible",
    "unknown": "inconclusive",
    "inconclusive": "inconclusive",
}
_CLAIM_STATUS_ALIASES = {
    "reproducible": "reproduced",
    "pass": "reproduced",
    "partial": "partially_reproduced",
    "partially_reproducible": "partially_reproduced",
    "not_reproducible": "not_reproduced",
    "failed": "not_reproduced",
    "fail": "not_reproduced",
    "skipped": "not_attempted",
    "not_run": "not_attempted",
    "untested": "not_attempted",
}


# ---------------------------------------------------------------------------
# JSON extraction
# ---------------------------------------------------------------------------
#
# Real model output is messier than "<tag>{json}</tag>": the tag is mentioned in
# prose before the real block, the JSON sits in a Markdown fence, a trailing
# comma slips in, or a corrected block follows an earlier draft. Candidates are
# therefore tried in priority order (the last tagged block first) and parsed
# leniently; the raw text of an unparseable block is still returned so the
# repair prompt can show the model what to fix.

_FENCE_RE = re.compile(r"^```[A-Za-z0-9_+-]*[ \t]*\n?(.*?)\n?[ \t]*```$", re.DOTALL)
_REPORT_KEYS = ("overall_verdict",)


def _strip_fence(text: str) -> str:
    """Remove a Markdown code fence wrapped around the whole text (closed or not)."""
    stripped = (text or "").strip()
    match = _FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    if stripped.startswith("```"):  # opening fence of truncated output
        newline = stripped.find("\n")
        return stripped[newline + 1:].strip() if newline != -1 else ""
    return stripped


def _remove_trailing_commas(text: str) -> str:
    """Drop commas that directly precede ``]`` or ``}`` outside JSON strings."""
    out: list[str] = []
    in_string = escape = False
    length = len(text)
    for index, char in enumerate(text):
        if in_string:
            out.append(char)
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == ",":
            ahead = index + 1
            while ahead < length and text[ahead] in " \t\r\n":
                ahead += 1
            if ahead < length and text[ahead] in "]}":
                continue
        out.append(char)
    return "".join(out)


def _loads_lenient(text: str) -> Optional[tuple[str, Any]]:
    """Parse ``text`` as JSON, tolerating a code fence and trailing commas.

    Returns ``(clean_json_string, value)`` or None.
    """
    body = _strip_fence(text)
    if not body:
        return None
    for attempt in (body, _remove_trailing_commas(body)):
        try:
            return attempt, json.loads(attempt)
        except (ValueError, RecursionError):
            continue
    return None


def _balanced_end(text: str, start: int) -> Optional[int]:
    """Index of the ``}`` closing the object that opens at ``start`` (string-aware)."""
    depth = 0
    in_string = escape = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index
    return None


def _balanced_objects(text: str) -> list[str]:
    """Top-level balanced ``{...}`` spans of ``text``, in order."""
    spans: list[str] = []
    start = text.find("{")
    while start != -1:
        end = _balanced_end(text, start)
        if end is None:
            start = text.find("{", start + 1)
            continue
        spans.append(text[start:end + 1].strip())
        start = text.find("{", end + 1)
    return spans


def _tag_blocks(text: str, tag: str) -> list[str]:
    """Contents of ``<tag>...</tag>`` blocks; else the text after the last open tag."""
    open_tag, close_tag = f"<{tag}>", f"</{tag}>"
    # A block's content may not contain another opening tag, so a prose mention
    # ("I'll now write the <tag> block") never swallows the real block.
    pattern = rf"{re.escape(open_tag)}((?:(?!{re.escape(open_tag)}).)*?){re.escape(close_tag)}"
    blocks = [b.strip() for b in re.findall(pattern, text, flags=re.DOTALL)]
    blocks = [b for b in blocks if b]
    if blocks:
        return blocks
    index = text.rfind(open_tag)
    if index != -1:
        rest = text[index + len(open_tag):].strip()
        if rest:
            return [rest]
    return []


def _parsed_in(text: str, prefer_keys: tuple[str, ...]) -> list[tuple[str, Any]]:
    """Parseable JSON in ``text``: the whole text, else its balanced objects.

    Objects carrying one of ``prefer_keys`` come first (the last one first, as a
    final answer follows drafts); the others keep their order.
    """
    whole = _loads_lenient(text)
    if whole is not None:
        return [whole]
    parsed = [p for p in (_loads_lenient(span) for span in _balanced_objects(text)) if p]
    if not prefer_keys:
        return parsed
    preferred = [p for p in parsed if isinstance(p[1], dict) and any(k in p[1] for k in prefer_keys)]
    others = [p for p in parsed if not (isinstance(p[1], dict) and any(k in p[1] for k in prefer_keys))]
    return list(reversed(preferred)) + others


def _json_candidates(
    text: str, tag: str, prefer_keys: tuple[str, ...] = ()
) -> tuple[list[tuple[str, Any]], Optional[str]]:
    """All parseable candidates in priority order, plus the raw text to repair."""
    text = text or ""
    blocks = _tag_blocks(text, tag)
    if blocks:
        candidates: list[tuple[str, Any]] = []
        for block in reversed(blocks):
            candidates.extend(_parsed_in(block, prefer_keys))
        return candidates, _strip_fence(blocks[-1]) or None
    spans = _balanced_objects(text)
    return _parsed_in(text, prefer_keys), (spans[0] if spans else None)


def extract_tagged_json(
    text: str, tag: str, *, prefer_keys: tuple[str, ...] = ()
) -> Optional[str]:
    """Pull the JSON string inside ``<tag>...</tag>`` (or a trailing/loose object).

    Returns parseable JSON when any candidate parses (cleaned of fences and
    trailing commas), else the raw text of the most likely block for repair.
    """
    candidates, raw = _json_candidates(text, tag, prefer_keys)
    if candidates:
        return candidates[0][0]
    return raw


def extract_report_json(text: str) -> Optional[str]:
    """Pull the ``<repro_report>`` JSON string out of the model's text."""
    return extract_tagged_json(text, "repro_report", prefer_keys=_REPORT_KEYS)


_REPORT_OPEN_RE = re.compile(r"<repro_report>\s*(?:```[A-Za-z]*\s*)?\{")


def looks_like_report(text: Optional[str]) -> bool:
    """Whether a text-only reply is (an attempt at) the final report.

    A prose mention of the tag or an incidental ``{...}`` in planning text is
    not; a tagged object — even malformed or cut off — or a JSON body carrying
    ``overall_verdict`` is, and goes to the parse/repair path.
    """
    if not text:
        return False
    if _REPORT_OPEN_RE.search(text):
        return True
    return '"overall_verdict"' in text


def repair_prompt(parse_error: Optional[str]) -> str:
    if parse_error:
        return (
            "Your previous response included a <repro_report> block, but it could not be accepted.\n"
            f"Problem: {parse_error}\n"
            "Repair or complete the JSON so it is syntactically valid and matches the required "
            "schema (it must include overall_verdict and summary). Preserve the original content.\n"
            "Output ONLY the corrected <repro_report>...</repro_report> block, with no extra text."
        )
    return (
        "Your previous response did not contain a valid <repro_report> block. Output ONLY the "
        "<repro_report>...</repro_report> JSON now, with no other text."
    )


# ---------------------------------------------------------------------------
# Load + repair loop
# ---------------------------------------------------------------------------

def load_report_payload(
    *,
    full_text: str,
    retry_json: Callable[[str, Optional[str], int], Optional[str]],
) -> dict[str, Any]:
    """Parse the report payload, asking the model to repair invalid JSON."""
    candidate_text = full_text
    last_issue: Optional[str] = None

    for attempt in range(MAX_REPAIR_ATTEMPTS + 1):
        raw, issue = _parse_candidate_payload(candidate_text)
        if raw is not None:
            return raw
        last_issue = issue
        if attempt >= MAX_REPAIR_ATTEMPTS:
            break
        repaired = retry_json(candidate_text, issue, attempt + 1)
        if not repaired:
            break
        candidate_text = repaired

    raise ValueError(
        "Agent did not produce an acceptable <repro_report> block after repair attempts.\n"
        f"Last issue: {last_issue or 'unknown'}\n"
        f"Last response text:\n{full_text[:2000]}"
    )


def _parse_candidate_payload(text: str) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    candidates, raw_text = _json_candidates(text, "repro_report", _REPORT_KEYS)
    first_issue: Optional[str] = None
    for _json_str, raw in candidates:
        if not isinstance(raw, dict):
            first_issue = first_issue or (
                f"<repro_report> JSON must be an object, got {type(raw).__name__}."
            )
            continue
        normalized = _normalize_payload(raw)
        issues = _validate_payload(normalized)
        if not issues:
            return normalized, None
        first_issue = first_issue or "; ".join(issues)
    if first_issue:
        return None, first_issue
    if raw_text is None:
        return None, "Missing <repro_report> JSON block."
    try:
        json.loads(_strip_fence(raw_text))
    except ValueError as exc:
        return None, f"JSON parse error: {exc}"
    return None, "Missing <repro_report> JSON block."


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def _slug(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", coerce_text(value).lower()).strip("_")


# Free-text verdicts/statuses ("partially reproduced", "confirmed", "does not
# hold", "timed out") are mapped by keyword after the exact/alias lookups, so a
# synonym never silently becomes the fallback value.
_PARTIAL_WORDS = {"partial", "partially", "partly", "mostly", "largely", "somewhat", "some"}
_NEGATIVE_WORDS = {
    "not", "no", "non", "never", "cannot", "cant", "doesn", "didn", "isn", "fails", "failed",
    "fail", "refuted", "contradicted", "disproved", "disproven", "false", "incorrect", "wrong",
    "mismatch", "mismatched", "unreproducible", "irreproducible", "unsupported", "rejected",
}
_POSITIVE_WORDS = {
    "reproduced", "reproducible", "reproduces", "verified", "confirmed", "holds", "hold",
    "supported", "matched", "matches", "match", "replicated", "replicable", "consistent", "true",
    "correct", "pass", "passed", "passes", "yes", "validated", "succeeded", "successful",
}
_UNTESTED_WORDS = {
    "blocked", "skipped", "untested", "unverified", "unconfirmed", "unverifiable", "pending",
    "inconclusive", "unknown", "unclear", "undetermined", "na", "deferred", "todo",
    "incomplete", "ongoing", "progress", "tbd", "undecided", "uncertain", "unresolved",
    "indeterminate",
}
_UNTESTED_RE = re.compile(
    r"not_(?:tested|run|attempted|evaluated|checked|executed|assessed|examined|applicable"
    r"|verified|confirmed|validated)"
    r"|(?:could|can)_?not_(?:be_)?(?:verif(?:y|ied)|test(?:ed)?|run|check(?:ed)?|evaluated?"
    r"|reproduce)(?=_|$)|unable|n_a$"
)
# "No significant difference" / "with no major deviations" agree with the paper:
# the "no" in them is not a negative outcome.
_BENIGN_NEGATION_RE = re.compile(
    r"(?:^|_)(?:with_)?(?:no|not|without)_(?:any_)?"
    r"(?:(?:statistically_)?significant(?:ly)?_|major_|notable_|meaningful_|material_"
    r"|substantial_|large_|obvious_)?"
    r"(?:difference|different|deviation|discrepanc(?:y|ie)|issue|error|problem|regression"
    r"|degradation)s?(?=_|$)"
)


def _outcome_slug(value: Any) -> str:
    """Slug of a free-text outcome with agreeing negations removed."""
    return re.sub(r"_+", "_", _BENIGN_NEGATION_RE.sub("_", _slug(value))).strip("_")
# Open outcomes for an overall verdict ("reproduction not attempted", "not yet
# known"). Unlike for a claim, "could not reproduce" is a negative outcome here,
# not an open one, so it is not listed.
_UNRESOLVED_VERDICT_RE = re.compile(
    r"(?:^|_)not_(?:yet|tested|run|attempted|evaluated|checked|executed|assessed|examined"
    r"|applicable|determined|known|clear|completed|finished|verified|confirmed|validated)(?=_|$)"
    r"|(?:^|_)(?:could|can)_?not_(?:verify|test|run|check|evaluate|determine|assess)(?=_|$)"
    r"|^n_a$"
)
_HEDGE_RE = re.compile(r"not_(?:fully|entirely|completely|all|quite)")
_QUALIFIER_WORDS = {"with", "except", "but", "caveat", "caveats", "deviations", "differences", "minor"}


def normalize_verdict(value: Any) -> str:
    """Map a free-text overall verdict onto the four report verdicts."""
    slug = _outcome_slug(value)
    if slug in _VERDICTS:
        return slug
    if slug in _VERDICT_ALIASES:
        return _VERDICT_ALIASES[slug]
    tokens = set(slug.split("_"))
    if "reproduc" not in slug and "replic" not in slug:
        if tokens & {"partial", "partially", "partly"}:  # "partial success"
            return "partially_reproducible"
        if tokens & {"failed", "fail", "failure"}:
            return "not_reproducible"
        return "inconclusive"
    if _HEDGE_RE.search(slug) or tokens & _PARTIAL_WORDS:  # "not fully", "mostly"
        return "partially_reproducible"
    # An open outcome is never upgraded: "reproduction pending", "reproducibility
    # unknown" and "inconclusive - reproduction blocked" mention reproduction
    # without claiming it.
    if _UNRESOLVED_VERDICT_RE.search(slug) or tokens & _UNTESTED_WORDS:
        return "inconclusive"
    if tokens & _NEGATIVE_WORDS or slug.startswith(("un", "ir", "non")):
        return "not_reproducible"
    if tokens & _QUALIFIER_WORDS:  # "reproducible with caveats"
        return "partially_reproducible"
    if tokens & _POSITIVE_WORDS:  # an affirmative statement, not just the word stem
        return "reproducible"
    return "inconclusive"


def normalize_claim_status(value: Any, default: Optional[str] = "not_attempted") -> Optional[str]:
    """Map a free-text claim status onto the four claim statuses.

    ``default`` is returned for empty or unrecognizable text; pass ``None`` to
    tell "unreadable" apart from a real verdict.
    """
    slug = _outcome_slug(value)
    if not slug:
        return default
    if slug in _CLAIM_STATUSES:
        return slug
    if slug in _CLAIM_STATUS_ALIASES:
        return _CLAIM_STATUS_ALIASES[slug]
    tokens = set(slug.split("_"))
    if _UNTESTED_RE.search(slug) or tokens & _UNTESTED_WORDS:
        return "not_attempted"
    if _HEDGE_RE.search(slug) or tokens & _PARTIAL_WORDS:  # "not fully reproduced"
        return "partially_reproduced"
    if tokens & _NEGATIVE_WORDS or slug.startswith(("unreproduc", "irreproduc", "non_reproduc")):
        return "not_reproduced"
    if tokens & _POSITIVE_WORDS:
        return "reproduced"
    return default


def normalize_step_status(value: Any) -> str:
    """Map a free-text plan-step status onto completed/failed/partial/skipped."""
    slug = _slug(value)
    if slug in _STEP_STATUSES:
        return slug
    tokens = set(slug.split("_"))
    if re.search(r"not_(?:run|started|completed|attempted|executed|done|performed)", slug):
        return "skipped"
    if tokens & {"skipped", "skip", "pending", "todo", "planned", "blocked", "deferred", "queued"}:
        return "skipped"
    if tokens & {"partial", "partially", "partly", "incomplete"}:
        return "partial"
    if tokens & {"fail", "failed", "failure", "fails", "error", "errored", "errors", "crashed",
                 "crash", "timeout", "timed", "aborted", "killed"}:
        return "failed"
    if tokens & {"completed", "complete", "done", "success", "successful", "succeeded", "ok",
                 "pass", "passed", "finished", "ran"}:
        return "completed"
    return "skipped"


# Backward-compatible private names.
_normalize_verdict = normalize_verdict
_normalize_claim_status = normalize_claim_status
_normalize_step_status = normalize_step_status

_URL_RE = re.compile(
    r"(?:https?://|git@)[^\s<>\"'`]+"
    r"|(?:www\.)?[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}/[^\s<>\"'`]+"
)


# Text before a URL that says the URL is not the answer ("Not found; the only
# candidate (https://...) does not match", "none (searched github.com/search?...)").
_NO_REPO_RE = re.compile(
    r"\b(?:not\s+found|none|n/a|unknown|unavailable|missing"
    r"|no\s+(?:public\s+|official\s+|open[- ]source\s+)?(?:repo|repository|code|link|url|artifact)"
    r"|not\s+(?:available|released|public|provided|located)"
    r"|(?:could\s*not|couldn'?t|unable\s+to)\s+(?:find|locate|identify))\b",
    re.IGNORECASE,
)
# github.com/<first segment>/... pages that are not repositories.
_GITHUB_NON_REPO = {
    "search", "topics", "explore", "marketplace", "features", "settings", "login", "about",
    "pricing", "collections", "trending", "sponsors", "orgs", "apps", "notifications", "issues",
    "pulls", "new", "organizations", "codespaces", "security", "enterprise", "join",
}


def clean_repo_url(value: Any) -> Optional[str]:
    """Return the repository URL in ``value``, or None for "not found"-style text.

    Accepts bare ``github.com/o/r`` (adds https://) and strips wrapping
    brackets/quotes and trailing punctuation. A URL that the text before it
    rejects ("not found; the only candidate ...") or a GitHub page that is not a
    repository (a search, a topic) is not a repository URL.
    """
    text = coerce_text(value).strip().strip("<>()[]{}\"'` ")
    if not text:
        return None
    match = _URL_RE.search(text)
    if not match or _NO_REPO_RE.search(text[: match.start()]):
        return None
    url = match.group(0).rstrip(".,;:!?)]}>\"'`")
    if not url.lower().startswith(("http://", "https://", "git@")):
        url = "https://" + url
    github = re.match(r"https?://(?:www\.)?github\.com/([^/?#]*)", url, re.IGNORECASE)
    if github and (not github.group(1) or github.group(1).lower() in _GITHUB_NON_REPO):
        return None
    return url


def _normalize_repository(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    commit = coerce_text(value.get("commit")) or None
    spdx = coerce_text(value.get("license_spdx")) or None
    return {
        "url": clean_repo_url(value.get("url")),
        "found_via": coerce_text(value.get("found_via")),
        "cloned": coerce_bool(value.get("cloned", False)),
        "commit": commit if commit and commit.lower() not in {"null", "none", "n/a"} else None,
        "license_spdx": spdx if spdx and spdx.lower() not in {"null", "none", "n/a"} else None,
    }


def _normalize_paper(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {"title": "(unknown title)", "authors": []}
    return {
        "title": coerce_text(value.get("title")) or "(unknown title)",
        "authors": coerce_string_list(value.get("authors")),
    }


def _normalize_plan(value: Any) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    if not isinstance(value, list):
        return steps
    for item in value:
        if isinstance(item, dict):
            step_text = coerce_text(item.get("step") or item.get("description"))
            if not step_text:
                continue
            steps.append(
                {
                    "step": step_text,
                    "status": normalize_step_status(item.get("status", "skipped")),
                    "detail": coerce_text(item.get("detail")),
                }
            )
        else:
            step_text = coerce_text(item)
            if step_text:
                steps.append({"step": step_text, "status": "skipped", "detail": ""})
    return steps


_CLAIM_TEXT_KEYS = ("claim", "statement", "claim_text", "text", "description", "name", "title")


def _normalize_claims(value: Any) -> list[dict[str, Any]]:
    claims: list[dict[str, Any]] = []
    if not isinstance(value, list):
        return claims
    for item in value:
        if not isinstance(item, dict):
            text = coerce_text(item)
            if text:
                claims.append(
                    {"claim": text, "status": "not_attempted", "confidence": "low",
                     "evidence": [], "notes": ""}
                )
            continue
        claim_text = next(
            (coerce_text(item.get(key)) for key in _CLAIM_TEXT_KEYS if coerce_text(item.get(key))),
            "",
        )
        if not claim_text:
            continue
        status = next(
            (item.get(key) for key in ("status", "verdict", "result") if item.get(key)),
            "not_attempted",
        )
        claims.append(
            {
                "claim": claim_text,
                "status": normalize_claim_status(status),
                "confidence": normalize_confidence(item.get("confidence", "low")),
                "evidence": coerce_string_list(item.get("evidence")),
                "notes": coerce_text(item.get("notes")),
            }
        )
    return claims


def _normalize_environment(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return {str(k): coerce_text(v) for k, v in value.items()}
    text = coerce_text(value)
    return {"notes": text} if text else {}


def _normalize_payload(raw: dict[str, Any]) -> dict[str, Any]:
    return {
        "paper": _normalize_paper(raw.get("paper")),
        "repository": _normalize_repository(raw.get("repository")),
        "overall_verdict": normalize_verdict(raw.get("overall_verdict")),
        "confidence": normalize_confidence(raw.get("confidence", "low")),
        "summary": humanize_free_text(raw.get("summary")),
        "paper_claims": coerce_string_list(raw.get("paper_claims")),
        "evaluation_plan": _normalize_plan(raw.get("evaluation_plan")),
        "claim_verdicts": _normalize_claims(raw.get("claim_verdicts")),
        "reproduction_steps": coerce_string_list(raw.get("reproduction_steps")),
        "environment": _normalize_environment(raw.get("environment")),
        "blockers": coerce_string_list(raw.get("blockers")),
        "recommendations": coerce_string_list(raw.get("recommendations")),
    }


def _validate_payload(raw: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    if not raw.get("summary"):
        issues.append("Report JSON is missing a summary.")
    if raw.get("overall_verdict") not in _VERDICTS:
        issues.append("Report JSON is missing a valid overall_verdict.")
    return issues


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

def build_report(
    *,
    raw: dict[str, Any],
    mode: str,
    pdf_source: str,
    tool_trace: list[dict],
    model: str,
) -> ReproReport:
    """Assemble a validated payload plus run provenance into a ``ReproReport``."""
    paper = PaperInfo(
        title=raw["paper"]["title"],
        authors=raw["paper"]["authors"],
        source=pdf_source,
    )
    repository = RepoInfo(**raw["repository"]) if raw.get("repository") else RepoInfo()
    plan = [PlanStep(**s) for s in raw.get("evaluation_plan", [])]
    claims = [ClaimVerdict(**c) for c in raw.get("claim_verdicts", [])]
    execution_log = extract_execution_log(tool_trace)

    return ReproReport(
        mode="reproduce_deep" if mode == "reproduce_deep" else "reproduce",
        paper=paper,
        repository=repository,
        overall_verdict=raw["overall_verdict"],
        confidence=raw["confidence"],
        summary=raw["summary"],
        paper_claims=raw.get("paper_claims", []),
        evaluation_plan=plan,
        claim_verdicts=claims,
        reproduction_steps=raw.get("reproduction_steps", []),
        environment=raw.get("environment", {}),
        blockers=raw.get("blockers", []),
        recommendations=raw.get("recommendations", []),
        tool_trace=[{k: v for k, v in entry.items() if k != "output"} for entry in tool_trace],
        execution_log=execution_log,
        timestamp=datetime.now(tz=timezone.utc),
        agent_model=model,
    )
