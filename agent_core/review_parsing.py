"""Parse, normalize, and validate the model's ``<review_result>`` JSON.

This logic is entirely provider-agnostic — it operates on the assistant's final
text — so it lives here rather than in any single backend or the loop.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from agent_core.schema import (
    ArtifactSubmission,
    BadgeVerdict,
    CommandLogEntry,
    PaperSummary,
    ReviewResult,
)

MAX_REPAIR_ATTEMPTS = 3

EXPECTED_BADGES = (
    "artifacts_available",
    "artifacts_functional",
    "results_reproduced",
)

_BADGE_ALIASES = {
    "artifacts_available": "artifacts_available",
    "artifact_available": "artifacts_available",
    "badge_available": "artifacts_available",
    "artifacts_functional": "artifacts_functional",
    "artifact_functional": "artifacts_functional",
    "badge_functional": "artifacts_functional",
    "results_reproduced": "results_reproduced",
    "result_reproduced": "results_reproduced",
    "results_reproducible": "results_reproduced",
    "results_reproduced_badge": "results_reproduced",
    "badge_reproduced": "results_reproduced",
}

_LEADING_FIELD_LABEL_RE = re.compile(
    r"(?im)^\s*(?:overall summary|summary|reviewer notes?|notes)\s*:\s*"
)
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_ROBOTIC_OPENING_REPLACEMENTS = (
    (re.compile(r"(?i)^based on the available evidence,\s*"), ""),
    (re.compile(r"(?i)^based on the evidence gathered,\s*"), ""),
    (re.compile(r"(?i)^according to the available information,\s*"), ""),
)
# Only strip workflow labels at the start of a line ("Phase 2: ..."), never
# legitimate prose mentions like "proceeds in phase 2 of the pipeline".
_PHASE_LABEL_RE = re.compile(r"(?im)^\s*phase\s+\d+\s*[:\-]\s*")


# ---------------------------------------------------------------------------
# JSON extraction
# ---------------------------------------------------------------------------

def extract_review_json(text: str) -> Optional[str]:
    m = re.search(r"<review_result>(.*?)</review_result>", text, flags=re.DOTALL)
    # An empty tag pair must fall through to the other strategies — the real
    # JSON may sit right outside it.
    if m and m.group(1).strip():
        return m.group(1).strip()
    m = re.search(r"<review_result>(.*)", text, flags=re.DOTALL)
    if m:
        trailing = m.group(1).strip()
        if trailing:
            return trailing
    return _extract_balanced_json_object(text)


def _extract_balanced_json_object(text: str) -> Optional[str]:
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
                    return text[start:index + 1].strip()

        start = text.find("{", start + 1)
    return None


def repair_prompt(parse_error: Optional[str]) -> str:
    if parse_error:
        return (
            "Your previous response included a <review_result> block, but it could "
            f"not be accepted.\nProblem: {parse_error}\n"
            "Please repair or complete the JSON so it is syntactically valid, "
            "contains all three badge verdicts, and matches the required schema. "
            "Preserve the original review content and keep any reconstructed text concise.\n"
            "Output ONLY the corrected <review_result>...</review_result> block, "
            "with no extra text."
        )
    return (
        "Your previous response did not contain a valid <review_result> block. "
        "Please output ONLY the <review_result>...</review_result> JSON now, "
        "with no other text."
    )


# ---------------------------------------------------------------------------
# Load + repair loop
# ---------------------------------------------------------------------------

def load_review_payload(
    *,
    full_text: str,
    retry_json: Callable[[str, Optional[str], int], Optional[str]],
) -> dict[str, Any]:
    """Parse the review payload, asking the model to repair invalid JSON.

    ``retry_json(candidate_text, parse_error, attempt)`` returns a corrected
    ``<review_result>`` JSON string (or None). The submission context it needs
    is captured in the caller's closure.
    """
    candidate_text = full_text
    last_issue: Optional[str] = None

    for attempt in range(MAX_REPAIR_ATTEMPTS + 1):
        raw, issue = _parse_candidate_review_payload(candidate_text)
        if raw is not None:
            return raw

        last_issue = issue
        if attempt >= MAX_REPAIR_ATTEMPTS:
            break

        repaired_json = retry_json(candidate_text, issue, attempt + 1)
        # A None/empty repair means the model produced nothing new to parse;
        # re-parsing the same text would just fail again, so stop early.
        if not repaired_json:
            break
        candidate_text = repaired_json

    raise ValueError(
        "Agent did not produce an acceptable <review_result> block after repair attempts.\n"
        f"Last issue: {last_issue or 'unknown'}\n"
        f"Last response text:\n{full_text[:2000]}"
    )


def _parse_candidate_review_payload(
    text: str,
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    json_str = extract_review_json(text)
    if json_str is None:
        return None, "Missing <review_result> JSON block."

    try:
        raw = json.loads(json_str)
    except json.JSONDecodeError as exc:
        return None, f"JSON parse error: {exc}"

    if not isinstance(raw, dict):
        return None, f"<review_result> JSON must be an object, got {type(raw).__name__}."

    normalized = _normalize_review_payload(raw)
    issues = _validate_review_payload(normalized)
    if issues:
        return None, "; ".join(issues)
    return normalized, None


# ---------------------------------------------------------------------------
# Coercion / normalization
# ---------------------------------------------------------------------------

def coerce_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts = [coerce_text(item) for item in value]
        parts = [part for part in parts if part]
        return "\n".join(parts)
    if isinstance(value, dict):
        try:
            return json.dumps(value, sort_keys=True)
        except TypeError:
            return str(value)
    return str(value).strip()


def coerce_string_list(value: Any) -> list[str]:
    if value is None:
        return []
    items = value if isinstance(value, list) else [value]
    normalized_items: list[str] = []
    for item in items:
        text = coerce_text(item)
        if text:
            normalized_items.append(text)
    return normalized_items


def coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    text = coerce_text(value).lower()
    if text in {"true", "yes", "y", "recommended", "pass", "awarded"}:
        return True
    if text in {"false", "no", "n", "not recommended", "fail", "withhold"}:
        return False
    # Unknown verdict strings ("partial", "blocked", "pending", ...) must not
    # flip a badge to recommended — fail safe.
    return False


def normalize_confidence(value: Any) -> str:
    text = coerce_text(value).lower()
    if text in {"high", "strong"}:
        return "high"
    if text in {"medium", "med", "moderate"}:
        return "medium"
    return "low"


def normalize_badge_name(value: Any) -> Optional[str]:
    text = coerce_text(value).lower()
    if not text:
        return None
    normalized = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return _BADGE_ALIASES.get(normalized)


def _normalize_badges(value: Any) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    if isinstance(value, dict):
        for badge_name, badge_payload in value.items():
            if isinstance(badge_payload, dict):
                entry = dict(badge_payload)
                entry.setdefault("badge", badge_name)
            else:
                entry = {"badge": badge_name, "recommended": badge_payload}
            entries.append(entry)
    elif isinstance(value, list):
        entries = [entry for entry in value if isinstance(entry, dict)]

    normalized_by_badge: dict[str, dict[str, Any]] = {}
    for entry in entries:
        badge_name = normalize_badge_name(entry.get("badge"))
        if badge_name is None:
            continue
        normalized_by_badge[badge_name] = {
            "badge": badge_name,
            "recommended": coerce_bool(entry.get("recommended", False)),
            "confidence": normalize_confidence(entry.get("confidence", "low")),
            "evidence": coerce_string_list(entry.get("evidence")),
            "gaps": coerce_string_list(entry.get("gaps")),
        }

    return [
        normalized_by_badge[badge_name]
        for badge_name in EXPECTED_BADGES
        if badge_name in normalized_by_badge
    ]


def _normalize_paper_summary(value: Any) -> Optional[dict[str, Any]]:
    if not isinstance(value, dict):
        return None
    requested_badges = []
    for badge in coerce_string_list(value.get("requested_badges")):
        normalized = normalize_badge_name(badge)
        if normalized:
            requested_badges.append(normalized)

    return {
        "main_problem": coerce_text(value.get("main_problem")),
        "proposed_approach": coerce_text(value.get("proposed_approach")),
        "key_results_claimed": coerce_string_list(value.get("key_results_claimed")),
        "artifact_scope": coerce_text(value.get("artifact_scope")),
        "requested_badges": requested_badges,
    }


def _normalize_review_payload(raw: dict[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {
        "badges": _normalize_badges(raw.get("badges")),
        "overall_summary": coerce_text(raw.get("overall_summary")),
        "reviewer_notes": coerce_text(raw.get("reviewer_notes")),
        "author_questions": coerce_string_list(raw.get("author_questions")),
    }

    paper_summary = _normalize_paper_summary(raw.get("paper_summary"))
    if paper_summary is not None:
        normalized["paper_summary"] = paper_summary

    return normalized


def _validate_review_payload(raw: dict[str, Any]) -> list[str]:
    issues: list[str] = []

    badges = raw.get("badges", [])
    badge_names = [badge.get("badge") for badge in badges if isinstance(badge, dict)]
    if not badge_names:
        issues.append("Review JSON is missing valid badge verdicts.")
    else:
        missing = [badge for badge in EXPECTED_BADGES if badge not in badge_names]
        if missing:
            issues.append(
                "Review JSON is missing badge verdicts for: " + ", ".join(missing) + "."
            )

    if not raw.get("overall_summary"):
        issues.append("Review JSON is missing overall_summary.")

    return issues


# ---------------------------------------------------------------------------
# Free-text humanization
# ---------------------------------------------------------------------------

def _ensure_sentence(text: str) -> str:
    text = text.strip()
    if not text:
        return ""
    if text[-1] in ".!?":
        return text
    return f"{text}."


def humanize_free_text(value: Any) -> str:
    text = coerce_text(value)
    if not text:
        return ""

    text = _LEADING_FIELD_LABEL_RE.sub("", text).strip()
    text = _PHASE_LABEL_RE.sub("", text)
    for pattern, replacement in _ROBOTIC_OPENING_REPLACEMENTS:
        text = pattern.sub(replacement, text)

    raw_lines = [line.strip() for line in text.splitlines()]
    nonempty_lines = [line for line in raw_lines if line]

    if len(nonempty_lines) > 1 and all(
        _BULLET_LINE_RE.match(line) or len(line) < 140 for line in nonempty_lines
    ):
        # Bullets become sentences; hard-wrapped prose lines are joined with a
        # plain space so no mid-sentence periods are invented.
        pieces = []
        for line in nonempty_lines:
            stripped = _BULLET_LINE_RE.sub("", line).strip()
            if not stripped:
                continue
            pieces.append(
                _ensure_sentence(stripped) if _BULLET_LINE_RE.match(line) else stripped
            )
        text = " ".join(pieces).strip()
    else:
        cleaned_lines = []
        for line in nonempty_lines:
            cleaned_line = _BULLET_LINE_RE.sub("", line).strip()
            cleaned_lines.append(cleaned_line)
        text = "\n".join(cleaned_lines)

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    if "\n" not in text:
        text = _ensure_sentence(text)
    return text.strip()


# ---------------------------------------------------------------------------
# Execution log + result assembly
# ---------------------------------------------------------------------------

def extract_execution_log(tool_trace: list[dict]) -> list[CommandLogEntry]:
    """Reconstruct CommandLogEntry objects from vm_run_command tool trace entries."""
    entries = []
    for entry in tool_trace:
        if entry.get("tool") != "vm_run_command":
            continue
        try:
            output = json.loads(entry.get("output", "{}"))
        except Exception:
            continue
        # Skip error-only outputs (budget exceeded, not connected, blocked by
        # safety filter): no command ran, so a synthetic "failed step 0" entry
        # would misstate the execution record.
        if "error" in output and "exit_code" not in output:
            continue
        try:
            entries.append(
                CommandLogEntry(
                    command=output.get(
                        "command", entry.get("input", {}).get("command", "")
                    ),
                    cwd=output.get("cwd"),
                    stdout=output.get("stdout", ""),
                    stderr=output.get("stderr", ""),
                    exit_code=output.get("exit_code", -1),
                    duration_seconds=output.get("duration_seconds", 0.0),
                    timestamp=datetime.fromisoformat(
                        output.get("timestamp", datetime.now(tz=timezone.utc).isoformat())
                    ),
                    success=output.get("success", False),
                    step_number=output.get("step_number", 0),
                    source=str(entry.get("subagent") or ""),
                )
            )
        except Exception:
            continue
    return entries


def build_review_result(
    *,
    raw: dict[str, Any],
    submission: ArtifactSubmission,
    tool_trace: list[dict],
    model: str,
) -> ReviewResult:
    badges = [BadgeVerdict(**b) for b in raw.get("badges", [])]

    paper_summary: Optional[PaperSummary] = None
    if raw.get("paper_summary"):
        try:
            paper_summary = PaperSummary(**raw["paper_summary"])
        except Exception:
            pass

    execution_log = extract_execution_log(tool_trace)

    reviewer_notes = humanize_free_text(raw.get("reviewer_notes", ""))
    overall_summary = humanize_free_text(raw.get("overall_summary", ""))
    author_questions = coerce_string_list(raw.get("author_questions"))

    return ReviewResult(
        submission=submission,
        badges=badges,
        overall_summary=overall_summary,
        reviewer_notes=reviewer_notes,
        author_questions=author_questions,
        tool_trace=[
            {k: v for k, v in entry.items() if k != "output"} for entry in tool_trace
        ],
        timestamp=datetime.now(tz=timezone.utc),
        agent_model=model,
        paper_summary=paper_summary,
        execution_log=execution_log,
    )
