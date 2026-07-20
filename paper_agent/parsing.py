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

def extract_tagged_json(text: str, tag: str) -> Optional[str]:
    """Pull the JSON string inside ``<tag>...</tag>`` (or a trailing/loose object)."""
    m = re.search(rf"<{tag}>(.*?)</{tag}>", text, flags=re.DOTALL)
    if m:
        return m.group(1).strip()
    m = re.search(rf"<{tag}>(.*)", text, flags=re.DOTALL)
    if m and m.group(1).strip():
        return m.group(1).strip()
    return _extract_balanced_json_object(text)


def extract_report_json(text: str) -> Optional[str]:
    """Pull the ``<repro_report>`` JSON string out of the model's text."""
    return extract_tagged_json(text, "repro_report")


def _extract_balanced_json_object(text: str) -> Optional[str]:
    """Return the first balanced ``{...}`` object in ``text`` (string-aware)."""
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escape = False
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
                    return text[start : index + 1].strip()
        start = text.find("{", start + 1)
    return None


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
    json_str = extract_report_json(text)
    if json_str is None:
        return None, "Missing <repro_report> JSON block."
    try:
        raw = json.loads(json_str)
    except json.JSONDecodeError as exc:
        return None, f"JSON parse error: {exc}"
    if not isinstance(raw, dict):
        return None, f"<repro_report> JSON must be an object, got {type(raw).__name__}."

    normalized = _normalize_payload(raw)
    issues = _validate_payload(normalized)
    if issues:
        return None, "; ".join(issues)
    return normalized, None


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def _slug(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", coerce_text(value).lower()).strip("_")


def _normalize_verdict(value: Any) -> str:
    slug = _slug(value)
    if slug in _VERDICTS:
        return slug
    return _VERDICT_ALIASES.get(slug, "inconclusive")


def _normalize_claim_status(value: Any) -> str:
    slug = _slug(value)
    if slug in _CLAIM_STATUSES:
        return slug
    return _CLAIM_STATUS_ALIASES.get(slug, "not_attempted")


def _normalize_step_status(value: Any) -> str:
    slug = _slug(value)
    if slug in _STEP_STATUSES:
        return slug
    if slug in {"done", "success", "ok", "pass"}:
        return "completed"
    if slug in {"fail", "error"}:
        return "failed"
    if slug == "incomplete":  # "partial" itself is already in _STEP_STATUSES
        return "partial"
    return "skipped"


def _normalize_repository(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    url = coerce_text(value.get("url")) or None
    commit = coerce_text(value.get("commit")) or None
    spdx = coerce_text(value.get("license_spdx")) or None
    return {
        "url": url if url and url.lower() not in {"null", "none", "n/a"} else None,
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
                    "status": _normalize_step_status(item.get("status", "skipped")),
                    "detail": coerce_text(item.get("detail")),
                }
            )
        else:
            step_text = coerce_text(item)
            if step_text:
                steps.append({"step": step_text, "status": "skipped", "detail": ""})
    return steps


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
        claim_text = coerce_text(item.get("claim"))
        if not claim_text:
            continue
        claims.append(
            {
                "claim": claim_text,
                "status": _normalize_claim_status(item.get("status", "not_attempted")),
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
        "overall_verdict": _normalize_verdict(raw.get("overall_verdict")),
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
