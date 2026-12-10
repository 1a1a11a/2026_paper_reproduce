"""The reproducibility agent loop.

A close cousin of :class:`ae_agent.agent.ReviewAgent`, reusing the same
provider-agnostic primitives (LLM backends, normalized transcript, history
eviction, checkpoint/resume) but driving a *reproduction* run: read a paper,
find/clone a repo, run it, and emit a :class:`~repro_agent.schema.ReproReport`.

The loop is provider-agnostic — one backend adapter drives Anthropic, OpenAI, or
Gemini. Tool state lives on an explicit per-run
:class:`~repro_agent.tools.session.ReproToolSession` that is always closed in
``finally``, so a VM/SSH connection never leaks between runs.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from agent_core.checkpoint import Checkpoint, clear_checkpoint, load_checkpoint, save_checkpoint
from agent_core.history import evict_old_tool_results
from agent_core.llm.backends import LLMBackend
from agent_core.llm.transcript import LLMResponse, ToolCall, ToolResult, Turn
from agent_core.review_parsing import extract_execution_log

from paper_agent.parsing import (
    MAX_REPAIR_ATTEMPTS,
    build_report,
    load_report_payload,
    looks_like_report,
    repair_prompt,
)
from paper_agent.prompts import (
    BUDGET_EXHAUSTED_MESSAGE,
    CONTINUE_MESSAGE,
    FINALIZE_MESSAGE,
    INTERRUPTED_MESSAGE,
    TOOLS_DISABLED_RESULT,
    TRUNCATED_MESSAGE,
    WRAP_UP_MESSAGE,
    build_initial_message,
    system_prompt,
)
from paper_agent.schema import (
    ClaimVerdict,
    EnvironmentPlan,
    IntegrityConcern,
    PaperInfo,
    PaperSummary,
    ReproReport,
    VMContext,
)
from paper_agent.subagents import (
    audit_integrity,
    critique_report,
    extract_claims,
    find_repository,
    inspect_environment,
    summarize_paper,
    verify_claim,
)
from paper_agent.tools import REPRO_TOOL_DEFINITIONS
from paper_agent.tools.session import ReproToolSession

_MAX_TOKENS = 8096
_MAX_ITERATIONS = 200  # cloning + building + running needs many turns
_WRAP_UP_MARGIN = 40
# Consecutive unproductive turns (no tool call, no report) to push past before
# giving up on the loop; any tool call resets the count.
_MAX_CONTINUATION_NUDGES = 3
# Requests for the final report after the loop ends without one.
_MAX_FINALIZE_ATTEMPTS = 2
# Commands guaranteed to the integrity auditor even when the main loop spent
# the whole budget, so it can inspect the workspace it is auditing.
_AUDIT_STEP_ALLOWANCE = 8
_LOG_PREVIEW_LIMIT = 220


def _file_digest(path: str) -> str:
    """Short content hash of a file ("" if unreadable)."""
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
    except (OSError, TypeError, ValueError):
        return ""
    return digest.hexdigest()[:16]


def _run_fingerprint(
    mode: str, pdf_source: str, repo_hint: Optional[str], pdf_digest: str = ""
) -> str:
    """Identity of one (paper, mode) run, stored in its checkpoint.

    The default checkpoint path is fixed per mode (repro_report_<mode>.checkpoint.json),
    so without this a crashed run's checkpoint for paper A would be resumed as
    paper B's run. The PDF's content hash is part of it because the same path
    (or the CLI's downloaded ``input_paper.pdf``) can hold a different paper.
    """
    key = "|".join([mode, pdf_source or "", repo_hint or "", pdf_digest or ""])
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]

# A secret value is a single-/double-quoted string (which may contain spaces) or
# an unquoted run up to the next whitespace/shell separator. Matching the quoted
# forms is what stops `API_KEY="secret with spaces"` from leaking its tail.
_SECRET_VALUE = r"\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'|[^\s;&|]+"
_SENSITIVE_ASSIGN_RE = re.compile(
    r"(?i)\b([A-Z0-9_]*(?:TOKEN|PASSWORD|PASSPHRASE|SECRET|API_KEY|PRIVATE_KEY|AUTH)[A-Z0-9_]*)"
    r"=(?:" + _SECRET_VALUE + r")"
)
_SENSITIVE_FLAG_RE = re.compile(
    r"(?i)(--(?:token|password|passphrase|secret|api[-_]?key|private[-_]?key|auth)[=\s]+)"
    r"(?:" + _SECRET_VALUE + r")"
)


def _utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)


def _configured_request_interval(backend: LLMBackend) -> float:
    """Return the backend's configured minimum request spacing (0 if none).

    Reads the shared RateLimitPolicy's ``interval``. When it is > 0 (a strict
    gateway configured via ``*_REQUEST_INTERVAL_SECONDS``), the prep sub-agents
    must run sequentially — firing them at once bypasses the pacing and can
    trigger 429s that the sub-agents then swallow, seeding empty prep.
    """
    policy = getattr(backend, "_policy", None)
    try:
        return max(0.0, float(getattr(policy, "interval", 0.0) or 0.0))
    except (TypeError, ValueError):
        return 0.0


# Ordered least→most positive, so the report critic can only *downgrade*.
_VERDICT_RANK = {
    "not_reproducible": 0, "inconclusive": 1, "partially_reproducible": 2, "reproducible": 3,
}
_CONFIDENCE_RANK = {"low": 0, "medium": 1, "high": 2}


def _json_object(text: object) -> Optional[dict]:
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def _head_tail(text: str, limit: int) -> str:
    """Keep both ends of a long output: results and tracebacks are printed last."""
    if len(text) <= limit:
        return text
    head = limit // 3
    return f"{text[:head]} [...] {text[-(limit - head):]}"


def _streams(stdout: object, stderr: object) -> str:
    """One command's output: stdout, then stderr (many tools print results there)."""
    parts = []
    if str(stdout or "").strip():
        parts.append(str(stdout).strip())
    if str(stderr or "").strip():
        parts.append(f"[stderr] {str(stderr).strip()}")
    return "\n".join(parts)


def _evidence_items(report: ReproReport, tool_trace: Optional[list[dict]]) -> list[tuple[str, str]]:
    """(header, output) per executed command and per file read, oldest first."""
    items: list[tuple[str, str]] = []
    for entry in tool_trace or []:
        tool = entry.get("tool")
        if tool not in ("vm_run_command", "vm_read_file"):
            continue
        payload = _json_object(entry.get("output"))
        if payload is None:
            continue
        inputs = entry.get("input") if isinstance(entry.get("input"), dict) else {}
        if tool == "vm_run_command":
            if "exit_code" not in payload:  # blocked, over budget, not connected: never ran
                continue
            command = payload.get("command") or inputs.get("command") or ""
            header = f"$ {_single_line(command, 180)} (exit {payload.get('exit_code')})"
            items.append((header, _streams(payload.get("stdout"), payload.get("stderr"))))
        elif "content" in payload:
            path = payload.get("remote_path") or inputs.get("remote_path") or ""
            items.append((f"[read file] {_single_line(path, 180)}", str(payload.get("content") or "")))
    if not items:
        for log_entry in report.execution_log:
            header = f"$ {_single_line(log_entry.command, 180)} (exit {log_entry.exit_code})"
            items.append((header, _streams(log_entry.stdout, log_entry.stderr)))
    return items


def _evidence_digest(
    report: ReproReport,
    tool_trace: Optional[list[dict]] = None,
    max_entries: int = 140,
    max_chars: int = 24000,
) -> str:
    """Compact text digest of what the run actually executed, for claim adjudication.

    Benchmarks run *after* environment setup, so their measured values live in the
    later commands. A previous version kept only the first 40 commands (and 220
    chars of each output), which fed the per-claim adjudicators nothing but setup
    noise and collapsed every deep-mode verdict to ``not_attempted`` even when the
    run had built the artifact and measured it. To avoid that, the digest has two
    parts: (1) a one-line trace of every recent command, so an adjudicator can tell
    whether a claim's experiment ran at all (the "attempted vs not_attempted"
    distinction), and (2) fuller output for the commands most likely to carry
    results — newest first — until the char budget is spent.

    With ``tool_trace`` the digest also covers files read with ``vm_read_file``
    (results JSON/CSV) and commands run by review sub-agents. Each output keeps
    stdout *and* stderr, and both its head and its tail.
    """
    items = _evidence_items(report, tool_trace)
    kept = items[-max_entries:]

    # The one-line trace may use at most ~40% of the budget (newest lines win),
    # so a long run still leaves room for the outputs that carry the results.
    shown: list[str] = []
    trace_budget = max_chars * 2 // 5
    for header, _ in reversed(kept):
        if len(header) + 1 > trace_budget:
            break
        shown.append(header)
        trace_budget -= len(header) + 1
    shown.reverse()
    trace: list[str] = []
    if len(items) > len(shown):
        trace.append(
            f"[... {len(items) - len(shown)} earlier step(s) omitted; showing the "
            f"{len(shown)} most recent ...]"
        )
    trace += shown

    head = "Commands executed and files read (oldest first):"
    out_head = "Output of the most recent steps (newest first):"
    text = "\n".join([head, *trace])
    # Newest first: the final benchmark commands hold the measured values the
    # adjudicator needs, so they must survive the char budget ahead of setup.
    outputs: list[str] = []
    budget = max_chars - len(text) - len(out_head) - 3  # "\n\n" + heading + "\n"
    for header, out in reversed(kept):
        if budget <= 0:
            break
        out = out.strip().replace("\n", " ")
        if not out:
            continue
        block = f"{header} -> {_head_tail(out, 1500)}"[:budget]
        outputs.append(block)
        budget -= len(block) + 1

    if outputs:
        text += "\n\n" + out_head + "\n" + "\n".join(outputs)
    return text


def _claim_key(text: str) -> str:
    """Normalized key for matching a main-run verdict's claim to a paper_claims entry."""
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


_CLAIM_STOPWORDS = {
    "a", "an", "the", "on", "of", "over", "in", "for", "to", "and", "or", "with", "by", "at",
    "vs", "versus", "than", "is", "are", "be", "its", "their", "our", "we", "that", "this",
    "from", "as", "it", "achieves", "achieve", "achieving", "compared",
    # Words that restate a claim rather than scope it ("our method delivers ...").
    "shows", "show", "demonstrates", "demonstrate", "yields", "yield", "delivers", "deliver",
    "provides", "provide", "obtains", "obtain", "reaches", "reach", "attains", "attain",
    "method", "approach", "technique", "proposed",
}
_BARE_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


def _claim_token(token: str) -> str:
    token = token.strip(".")
    # "speed-up" is "speedup"; "imagenet-21k" and "top-1" keep their hyphen.
    token = re.sub(r"(?<=[a-z])-(?=[a-z])", "", token)
    # Plural and singular are the same claim ("8 GPUs" / "8 GPU").
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss") and token[-2].isalpha():
        token = token[:-1]
    return token


def _claim_words(text: str) -> list[str]:
    words: list[str] = []
    for raw in re.findall(r"[a-z0-9][a-z0-9.%+-]*", (text or "").lower()):
        raw = raw.strip(".")
        if not raw or raw in _CLAIM_STOPWORDS:  # before the plural rule: "this", "reaches"
            continue
        word = _claim_token(raw)
        if word and word not in _CLAIM_STOPWORDS:
            words.append(word)
    return words


def _claim_tokens(text: str) -> set[str]:
    return set(_claim_words(text))


def _claim_quantities(text: str, context: frozenset[str] = frozenset()) -> set[str]:
    """Numbers with their units ("2 hour", "8 gpu", "2.5x", "70%").

    Binding a number to its unit keeps "2 hours on 8 GPUs" apart from "8 hours
    on 2 GPUs". A bare number right after a title word is part of a name
    ("Llama 2"), not a quantity.
    """
    words = _claim_words(text)
    quantities: set[str] = set()
    for i, word in enumerate(words):
        if not word[0].isdigit():
            continue
        if not _BARE_NUMBER_RE.fullmatch(word):
            quantities.add(word)  # carries its unit: "2.5x", "70%", "1024x1024"
            continue
        if i and words[i - 1] in context:
            continue
        unit = words[i + 1] if i + 1 < len(words) and not words[i + 1][0].isdigit() else ""
        quantities.add(f"{word} {unit}".strip())
    return quantities


def _title_tokens(title: str) -> frozenset[str]:
    """Words of the paper's title, which name its method rather than scope a claim."""
    if not title or title == "(unknown title)":
        return frozenset()
    return frozenset(_claim_tokens(title))


def _claims_match(a: str, b: str, context: frozenset[str] = frozenset()) -> bool:
    """Whether two claim texts state the same claim (paraphrase-tolerant).

    The main agent restates the claims it graded ("FastMatMul achieves a 2.5x
    speedup over NumPy on 1024x1024" vs the extracted "2.5x speedup over NumPy on
    1024x1024 matmul"), so exact text matching lost its verdicts. Deliberately
    conservative, since a wrong match drops a claim or attaches a verdict to the
    wrong one while a missed match only lists a claim twice: the quantities must
    be the same (numbers with their units), and so must the remaining words,
    ignoring stopwords, plurals, restating verbs and ``context`` (the words of
    the paper's title, i.e. its method's name, including parts of it: "matmul"
    in "FastMatMul"). A word only one claim has is extra scope: "2x speedup on
    GPU" is not "2x speedup on CPU and GPU", and GLUE is not SuperGLUE.
    """
    if _claim_key(a) == _claim_key(b):
        return True
    if _claim_quantities(a, context) != _claim_quantities(b, context):
        return False

    def _named(token: str) -> bool:
        return token in context or (
            len(token) >= 4 and any(len(word) > len(token) and token in word for word in context)
        )

    core_a = {t for t in _claim_tokens(a) if not _named(t)}
    core_b = {t for t in _claim_tokens(b) if not _named(t)}
    return bool(core_a) and core_a == core_b


def _cap_verdict_to_claims(report: ReproReport) -> Optional[str]:
    """Lower the overall verdict to what the claim verdicts support; return a note.

    Used after independent per-claim adjudication (deep mode): an overall
    "reproducible" must not stand when the adjudicators found a headline claim
    not reproduced or never exercised. Never raises a verdict.
    """
    statuses = [v.status for v in report.claim_verdicts]
    if not statuses:
        return None
    if all(s == "reproduced" for s in statuses):
        supported = "reproducible"
    elif any(s in ("reproduced", "partially_reproduced") for s in statuses):
        supported = "partially_reproducible"
    elif any(s == "not_reproduced" for s in statuses):
        supported = "not_reproducible"
    else:
        supported = "inconclusive"
    if _VERDICT_RANK[supported] >= _VERDICT_RANK.get(report.overall_verdict, 0):
        return None
    previous = report.overall_verdict
    report.overall_verdict = supported
    counts: dict[str, int] = {}
    for status in statuses:
        counts[status] = counts.get(status, 0) + 1
    detail = ", ".join(f"{n} {s.replace('_', ' ')}" for s, n in counts.items())
    return (
        f"Overall verdict capped from {previous} to {supported}: the independently adjudicated "
        f"claim verdicts ({detail}) do not support a stronger verdict."
    )


def _vm_steps_used(tool_trace: list[dict]) -> int:
    """Commands that consumed a step of the VM budget, from a (restored) trace."""
    used = 0
    for entry in tool_trace:
        if entry.get("tool") != "vm_run_command":
            continue
        payload = _json_object(entry.get("output"))
        if payload is not None and isinstance(payload.get("step_number"), int):
            used += 1
    return used


def _append_user_text(transcript: list[Turn], text: str) -> None:
    """Add ``text`` to the trailing user turn (e.g. tool results), or start one."""
    if transcript and transcript[-1].role == "user":
        existing = transcript[-1].text or ""
        transcript[-1].text = f"{existing}\n\n{text}" if existing.strip() else text
    else:
        transcript.append(Turn(role="user", text=text))


def _budget_exhausted(result: str) -> bool:
    payload = _json_object(result)
    return bool(payload) and payload.get("error") == "step_budget_exceeded"


def _strip_outputs(tool_trace: list[dict]) -> list[dict]:
    return [{k: v for k, v in entry.items() if k != "output"} for entry in tool_trace]


def _has_signal(verdict: ClaimVerdict) -> bool:
    """True when a verdict carries information worth keeping over a blank fallback."""
    return (
        verdict.status != "not_attempted"
        or bool(verdict.evidence)
        or bool((verdict.notes or "").strip())
    )


def _emit(logger: Optional[Callable[[str], None]], message: str) -> None:
    if logger is None:
        return
    try:
        logger(message)
    except Exception:
        pass


def _single_line(text: object, limit: int | None = _LOG_PREVIEW_LIMIT) -> str:
    preview = re.sub(r"\s+", " ", str(text or "")).strip()
    if limit is None or len(preview) <= limit:
        return preview  # limit=None -> collapse whitespace but never truncate
    return preview[: limit - 3].rstrip() + "..."


def _redact(command: object, limit: int | None = _LOG_PREVIEW_LIMIT) -> str:
    redacted = _SENSITIVE_ASSIGN_RE.sub(r"\1=[redacted]", str(command or ""))
    redacted = _SENSITIVE_FLAG_RE.sub(r"\1[redacted]", redacted)
    return _single_line(redacted, limit)


def _status_label(result_str: str) -> str:
    try:
        payload = json.loads(result_str)
    except json.JSONDecodeError:
        return "ok"
    if isinstance(payload, dict) and "error" in payload:
        text = str(payload.get("error") or "error").replace("\n", " ")
        return f"error: {text[:77] + '...' if len(text) > 80 else text}"
    return "ok"


def _tool_start_suffix(tool_name: str, tool_input: dict[str, Any]) -> str:
    if tool_name == "vm_run_command":
        parts = []
        if tool_input.get("cwd"):
            parts.append(f"cwd={_single_line(tool_input['cwd'], None)}")
        # Log the exact command (secrets redacted, collapsed to one line for the
        # line-based log) — never truncated, so the full command being run is visible.
        command = _redact(tool_input.get("command", ""), limit=None)
        if command:
            parts.append(f"command={command}")
        return " | " + " | ".join(parts) if parts else ""
    for key in ("query", "repo_url", "url", "section_hint", "file_path"):
        if tool_input.get(key):
            return f" | {key}={_single_line(tool_input[key], 120)}"
    return ""


def _tool_finish_suffix(tool_name: str, result_str: str) -> str:
    if tool_name != "vm_run_command":
        return ""
    try:
        payload = json.loads(result_str)
    except json.JSONDecodeError:
        return ""
    if not isinstance(payload, dict):
        return ""
    parts = []
    if payload.get("step_number") not in (None, ""):
        parts.append(f"step={payload['step_number']}")
    if payload.get("exit_code") not in (None, ""):
        parts.append(f"exit={payload['exit_code']}")
    return " | " + " | ".join(parts) if parts else ""


class ReproAgent:
    """Runs the reproducibility loop against a single LLM backend."""

    def __init__(
        self,
        backend: LLMBackend,
        *,
        model: Optional[str] = None,
        max_iterations: int = _MAX_ITERATIONS,
        action_logger: Optional[Callable[[str], None]] = None,
        tool_definitions: Optional[list[dict]] = None,
        max_tokens: int = _MAX_TOKENS,
        enable_subagents: bool = True,
    ) -> None:
        self.backend = backend
        self.model = model or backend.model
        self.max_iterations = max_iterations
        self.action_logger = action_logger
        # When True, focused sub-agents (summarize / find-repo / extract-claims)
        # run before the main loop and seed it with their structured outputs.
        self.enable_subagents = enable_subagents
        self.tool_definitions = (
            tool_definitions if tool_definitions is not None else REPRO_TOOL_DEFINITIONS
        )
        # Inject the wrap-up prompt this many iterations before the cap. The
        # fixed margin is sized for the default 200-iteration cap; scale it down
        # for smaller caps (a user-set --max-iterations) so we don't wrap up
        # almost immediately and cut the run off before any real work is done.
        margin = min(_WRAP_UP_MARGIN, max(1, max_iterations // 4))
        self.wrap_up_at = max(0, max_iterations - margin)
        self._max_tokens = max_tokens

    # -- public entrypoint --------------------------------------------------

    def run(
        self,
        *,
        mode: str,
        pdf_path: str,
        pdf_source: str,
        paper_title: str,
        workdir: str,
        vm_context: Optional[VMContext] = None,
        step_budget: int = 60,
        repo_hint: Optional[str] = None,
        link_hints: Optional[dict] = None,
        abstract: str = "",
        checkpoint_path: Optional[str] = None,
        resume: bool = False,
    ) -> ReproReport:
        """Run the reproduction loop and return a structured ReproReport.

        The run always ends in a report. When the model never produces a parseable
        ``<repro_report>``, an "inconclusive" report is assembled from the gathered
        evidence instead of raising, and the checkpoint is kept so ``--resume`` can
        retry the final report.
        """
        session = ReproToolSession(pdf_path=pdf_path, vm_context=vm_context, workdir=workdir)
        prompt = system_prompt(mode)
        _emit(
            self.action_logger,
            f"Started {mode} run with {self.backend.name} model {self.model}",
        )
        fingerprint = _run_fingerprint(mode, pdf_source, repo_hint, _file_digest(pdf_path))
        try:
            transcript, tool_trace, start_iter, wrap_up_sent, last_text, prep = self._initial_state(
                session,
                mode=mode,
                paper_title=paper_title,
                pdf_source=pdf_source,
                workdir=workdir,
                step_budget=step_budget,
                repo_hint=repo_hint,
                link_hints=link_hints,
                abstract=abstract,
                checkpoint_path=checkpoint_path,
                resume=resume,
                fingerprint=fingerprint,
            )
            continuation_nudges = 0
            budget_notice_sent = False
            # A report written alongside a closing vm_disconnect call stays the
            # final answer unless the model gathers more evidence after it.
            report_candidate = ""

            for iteration in range(start_iter, self.max_iterations):
                label = iteration + 1
                evicted = evict_old_tool_results(transcript)
                if evicted:
                    _emit(self.action_logger, f"Iteration {label}: evicted {evicted} old tool result(s)")

                _emit(self.action_logger, f"Iteration {label}: requesting model response")
                started = time.monotonic()
                response = self.backend.generate(
                    system=prompt,
                    transcript=transcript,
                    tools=self.tool_definitions,
                    max_tokens=self._max_tokens,
                    on_retry=lambda m: _emit(self.action_logger, m),
                )
                last_text = response.text or ""
                _emit(
                    self.action_logger,
                    f"Iteration {label}: received response in {time.monotonic() - started:.1f}s "
                    f"(stop_reason={response.stop_reason})",
                )

                transcript.append(
                    Turn(role="assistant", text=response.text, tool_calls=response.tool_calls)
                )

                if response.tool_calls:
                    continuation_nudges = 0
                    if any(call.name != "vm_disconnect" for call in response.tool_calls):
                        report_candidate = ""  # new evidence supersedes an earlier report
                    elif looks_like_report(last_text):
                        report_candidate = last_text
                    results = self._run_tools(session, response.tool_calls, iteration, label, tool_trace)
                    transcript.append(Turn(role="user", tool_results=results))
                    if not budget_notice_sent and any(
                        _budget_exhausted(r.content) for r in results
                    ):
                        # Out of commands: say so now rather than letting the
                        # model burn iterations on refused commands.
                        _append_user_text(transcript, BUDGET_EXHAUSTED_MESSAGE)
                        budget_notice_sent = wrap_up_sent = True
                        _emit(self.action_logger, f"Iteration {label}: command budget used up; asked for the report")
                else:
                    nudge = self._continuation_nudge(response)
                    if nudge is None:
                        break  # the final report (or an attempt at it): parse below
                    if report_candidate and response.stop_reason == "complete":
                        last_text = report_candidate  # e.g. "Done." after the report
                        break
                    if continuation_nudges >= _MAX_CONTINUATION_NUDGES:
                        _emit(
                            self.action_logger,
                            f"Iteration {label}: no tool call or report after "
                            f"{continuation_nudges} nudge(s); ending the loop",
                        )
                        break
                    # A planning turn, a provider hiccup (stop reason "other",
                    # e.g. a malformed function call) or a cut-off reply is not
                    # the end of the run: nudge the model to keep going.
                    continuation_nudges += 1
                    _append_user_text(transcript, nudge)
                    _emit(
                        self.action_logger,
                        f"Iteration {label}: no tool call and no report "
                        f"(stop_reason={response.stop_reason}); nudging the model to continue "
                        f"({continuation_nudges}/{_MAX_CONTINUATION_NUDGES})",
                    )

                if iteration >= self.wrap_up_at and not wrap_up_sent:
                    _append_user_text(transcript, WRAP_UP_MESSAGE)
                    wrap_up_sent = True
                    _emit(self.action_logger, f"Iteration {label}: injected wrap-up prompt")

                if checkpoint_path:
                    try:
                        save_checkpoint(
                            checkpoint_path,
                            Checkpoint(
                                transcript=transcript,
                                tool_trace=tool_trace,
                                iteration=iteration + 1,
                                wrap_up_sent=wrap_up_sent,
                                last_text=last_text,
                                fingerprint=fingerprint,
                                extra={"prep": prep} if prep else {},
                            ),
                        )
                    except Exception as exc:
                        # Losing resumability must not crash the run itself.
                        _emit(
                            self.action_logger,
                            f"Iteration {label}: checkpoint save failed ({exc}); "
                            "continuing without checkpoint",
                        )

            if report_candidate and not looks_like_report(last_text):
                last_text = report_candidate
            raw, reason = self._finalize_report(prompt, transcript, last_text)
            if raw is None:
                _emit(
                    self.action_logger,
                    f"No final report ({reason}); writing an inconclusive report from the "
                    "gathered evidence. The checkpoint is kept for --resume.",
                )
                report = self._fallback_report(
                    mode=mode, pdf_source=pdf_source, paper_title=paper_title,
                    tool_trace=tool_trace, reason=reason,
                )
                return self._merge_prep(report, prep)

            report = build_report(
                raw=raw, mode=mode, pdf_source=pdf_source, tool_trace=tool_trace, model=self.model
            )
            report = self._merge_prep(report, prep)
            if self.enable_subagents:
                report = self._review(session, report, mode, tool_trace, workdir=workdir)
                # Review sub-agents (auditor, adjudicators) ran tools too: their
                # commands belong in the report's execution record.
                report.tool_trace = _strip_outputs(tool_trace)
                report.execution_log = extract_execution_log(tool_trace)
            _emit(self.action_logger, f"Run completed with {len(tool_trace)} tool calls")
            if checkpoint_path:
                clear_checkpoint(checkpoint_path)
            return report
        except Exception as exc:
            _emit(self.action_logger, f"Run failed: {exc}")
            raise
        finally:
            session.close()

    @staticmethod
    def _continuation_nudge(response: LLMResponse) -> Optional[str]:
        """The message that keeps a tool-less turn going, or None for a final report."""
        text = response.text or ""
        stop = response.stop_reason
        if looks_like_report(text):
            if stop != "truncated":
                return None
            # Cut off at the token limit: accept it only if it is already complete.
            try:
                load_report_payload(full_text=text, retry_json=lambda *_args: None)
                return None
            except ValueError:
                return TRUNCATED_MESSAGE
        if stop == "truncated":
            return TRUNCATED_MESSAGE
        if stop == "complete":
            return CONTINUE_MESSAGE
        return INTERRUPTED_MESSAGE.format(stop_reason=stop)

    # -- finalization ---------------------------------------------------------

    def _request_final(self, prompt: str, transcript: list[Turn], instruction: str) -> str:
        """One more turn of the run's own conversation, asking for text only.

        Tools stay advertised (providers reject a transcript containing tool calls
        without tool definitions), but any call is answered with a refusal instead
        of being run.
        """
        _append_user_text(transcript, instruction)
        evict_old_tool_results(transcript)
        response = self.backend.generate(
            system=prompt,
            transcript=transcript,
            tools=self.tool_definitions,
            max_tokens=self._max_tokens,
            on_retry=lambda m: _emit(self.action_logger, m),
        )
        transcript.append(Turn(role="assistant", text=response.text, tool_calls=response.tool_calls))
        if response.tool_calls:
            _emit(
                self.action_logger,
                f"Finalization: refused {len(response.tool_calls)} tool call(s); tools are disabled",
            )
            transcript.append(
                Turn(
                    role="user",
                    tool_results=[
                        ToolResult(call_id=call.id, name=call.name, content=TOOLS_DISABLED_RESULT)
                        for call in response.tool_calls
                    ],
                )
            )
        return response.text or ""

    def _finalize_report(
        self, prompt: str, transcript: list[Turn], last_text: str
    ) -> tuple[Optional[dict[str, Any]], str]:
        """Get a valid report payload from the run's conversation, or say why not.

        Both the request for a missing report and the repair of an invalid one
        continue the run's own transcript, so the model answers from its gathered
        evidence. (The old repair started a fresh three-turn conversation with no
        evidence at all, which invited an invented verdict.)
        """
        text = last_text or ""
        try:
            attempts = 0
            while not looks_like_report(text):
                if attempts >= _MAX_FINALIZE_ATTEMPTS:
                    return None, "the model did not output a <repro_report> block"
                attempts += 1
                _emit(
                    self.action_logger,
                    f"Requesting the final report ({attempts}/{_MAX_FINALIZE_ATTEMPTS})",
                )
                text = self._request_final(prompt, transcript, FINALIZE_MESSAGE)

            def _retry(_candidate: str, issue: Optional[str], attempt: int) -> Optional[str]:
                _emit(self.action_logger, f"Repair attempt {attempt}: requesting corrected report JSON")
                reply = self._request_final(
                    prompt,
                    transcript,
                    f"Repair attempt {attempt} of {MAX_REPAIR_ATTEMPTS}.\n{repair_prompt(issue)}",
                )
                return reply or "(no report in this reply)"

            return load_report_payload(full_text=text, retry_json=_retry), ""
        except ValueError as exc:
            return None, str(exc).splitlines()[0].rstrip(".")
        except Exception as exc:  # noqa: BLE001 - a failed final request must not lose the run
            return None, f"requesting the final report failed: {exc}"

    def _fallback_report(
        self,
        *,
        mode: str,
        pdf_source: str,
        paper_title: str,
        tool_trace: list[dict],
        reason: str,
    ) -> ReproReport:
        """An honest "inconclusive" report built only from the recorded evidence."""
        execution_log = extract_execution_log(tool_trace)
        return ReproReport(
            mode="reproduce_deep" if mode == "reproduce_deep" else "reproduce",
            paper=PaperInfo(title=paper_title or "(unknown title)", source=pdf_source),
            overall_verdict="inconclusive",
            confidence="low",
            summary=(
                "The agent did not produce a final report, so no verdict was reached. "
                f"This report records the evidence it gathered ({len(execution_log)} command(s) "
                "in the execution log); re-run with --resume to retry the final report."
            ),
            blockers=[
                f"The agent did not produce a parseable final report ({reason}); "
                "the verdict is inconclusive by default."
            ],
            tool_trace=_strip_outputs(tool_trace),
            execution_log=execution_log,
            timestamp=_utcnow(),
            agent_model=self.model,
        )

    # -- internals ----------------------------------------------------------

    def _initial_state(
        self,
        session: ReproToolSession,
        *,
        mode: str,
        paper_title: str,
        pdf_source: str,
        workdir: str,
        step_budget: int,
        repo_hint: Optional[str],
        link_hints: Optional[dict],
        abstract: str,
        checkpoint_path: Optional[str],
        resume: bool,
        fingerprint: str,
    ) -> tuple[list[Turn], list[dict], int, bool, str, Optional[dict]]:
        if resume and checkpoint_path:
            checkpoint = load_checkpoint(checkpoint_path, expected_fingerprint=fingerprint)
            if checkpoint is not None:
                _emit(
                    self.action_logger,
                    f"Resuming from checkpoint at iteration {checkpoint.iteration} "
                    f"({len(checkpoint.tool_trace)} tool calls so far)",
                )
                # The VM budget is per run: commands that already ran before the
                # crash still count, or a resumed run would get a fresh budget.
                steps_used = _vm_steps_used(checkpoint.tool_trace)
                try:
                    session.vm.restore_steps_used(steps_used)
                except Exception:  # noqa: BLE001 - a custom session may not track steps
                    pass
                # The restored transcript embeds the sub-agent prep only as
                # prose; the structured prep (paper summary, repo backfill,
                # claims) is restored from the checkpoint so _merge_prep still
                # reaches the final report on a resumed run.
                return (
                    checkpoint.transcript,
                    checkpoint.tool_trace,
                    checkpoint.iteration,
                    checkpoint.wrap_up_sent,
                    checkpoint.last_text,
                    checkpoint.extra.get("prep") or None,
                )
        tool_trace: list[dict] = []
        prep = self._prepare(session, mode, paper_title, abstract, link_hints, repo_hint, tool_trace) \
            if self.enable_subagents else None
        initial = build_initial_message(
            mode=mode,
            paper_title=paper_title,
            pdf_source=pdf_source,
            workdir=workdir,
            step_budget=step_budget,
            repo_hint=repo_hint,
            link_hints=link_hints,
            abstract=abstract,
            prep=prep,
        )
        return [Turn(role="user", text=initial)], tool_trace, 0, False, "", prep

    def _prepare(
        self,
        session: ReproToolSession,
        mode: str,
        paper_title: str,
        abstract: str,
        link_hints: Optional[dict],
        repo_hint: Optional[str],
        tool_trace: list[dict],
    ) -> dict:
        """Run the focused sub-agents concurrently and return their outputs.

        The three sub-agents are independent — each reads the PDF itself and
        touches only stateless read/search tools — so they run in parallel
        threads (the work is I/O-bound LLM/HTTP calls). Each writes to its own
        trace list; the lists are merged into ``tool_trace`` in a fixed order
        afterwards so the report timeline stays deterministic.

        Because they run concurrently, find-repo/extract-claims can't receive the
        summary sub-agent's refined title; they are handed the ``abstract`` instead
        (real title + system name) so a search-by-title discovery isn't weakened by
        a poor pre-scan ``paper_title``.
        """
        is_deep = mode == "reproduce_deep"
        traces: dict[str, list[dict]] = {
            "summarize_paper": [], "find_repository": [], "extract_claims": [],
        }

        def _summary() -> dict:
            return summarize_paper(
                self.backend, session, paper_title=paper_title,
                tool_trace=traces["summarize_paper"], action_logger=self.action_logger,
                max_tokens=self._max_tokens,
            )

        # ``summary`` is passed only in the serialized branch, where it has already
        # been computed before discovery runs — so we use its refined title/approach
        # instead of the (possibly poor) pre-scan title. In the parallel branch it is
        # not yet available, so these fall back to paper_title + abstract.
        def _repo(summary: Optional[dict] = None) -> dict:
            return find_repository(
                self.backend, session,
                paper_title=(summary or {}).get("title") or paper_title,
                summary=summary, abstract=abstract,
                link_hints=link_hints, repo_hint=repo_hint,
                tool_trace=traces["find_repository"], action_logger=self.action_logger,
                max_tokens=self._max_tokens,
            )

        def _claims(summary: Optional[dict] = None) -> list[str]:
            return extract_claims(
                self.backend, session,
                paper_title=(summary or {}).get("title") or paper_title,
                summary=summary, abstract=abstract,
                tool_trace=traces["extract_claims"], action_logger=self.action_logger,
                max_tokens=self._max_tokens,
            )

        # Parallelize the independent sub-agents — UNLESS a request interval is
        # configured for a strict gateway, in which case firing them at once would
        # bypass RateLimitPolicy's spacing and risk 429s (which the sub-agents then
        # swallow, seeding empty prep). Serialize to honor the configured pacing.
        parallel = _configured_request_interval(self.backend) <= 0
        _emit(
            self.action_logger,
            "Running preparation sub-agents "
            + ("concurrently" if parallel else "sequentially (request spacing configured)")
            + ": summarize paper, find repository"
            + (", extract claims" if is_deep else ""),
        )

        if parallel:
            with ThreadPoolExecutor(max_workers=3) as pool:
                f_summary = pool.submit(_summary)
                f_repo = pool.submit(_repo)
                f_claims = pool.submit(_claims) if is_deep else None
                # Sub-agents catch their own errors and return defaults, so
                # .result() does not raise; we just join here.
                summary = f_summary.result()
                repository = f_repo.result()
                claims = f_claims.result() if f_claims is not None else []
        else:
            summary = _summary()
            repository = _repo(summary)
            claims = _claims(summary) if is_deep else []

        for key in ("summarize_paper", "find_repository", "extract_claims"):
            tool_trace.extend(traces[key])

        # Environment inspection needs the repo URL, so it runs after discovery
        # (a second stage) rather than in the concurrent batch above.
        env_plan: dict = {}
        repo_url = (repository or {}).get("url")
        if repo_url:
            env_trace: list[dict] = []
            env_plan = inspect_environment(
                self.backend, session, repo_url=repo_url, summary=summary,
                tool_trace=env_trace, action_logger=self.action_logger,
                max_tokens=self._max_tokens,
            )
            tool_trace.extend(env_trace)

        _emit(
            self.action_logger,
            f"Preparation done: repository {'located' if repository.get('url') else 'not found'}"
            f"; {len(claims)} claim(s) extracted"
            f"; {len(env_plan.get('install_steps', [])) if env_plan else 0} install step(s) planned",
        )
        return {
            "summary": summary, "repository": repository,
            "claims": claims, "environment_plan": env_plan,
        }

    def _merge_prep(self, report: ReproReport, prep: Optional[dict]) -> ReproReport:
        """Fold sub-agent outputs into the final report (main-agent values win when set)."""
        if not prep:
            return report
        summary = prep.get("summary") or {}
        if any(summary.get(k) for k in ("problem", "approach", "key_results", "artifact_scope")):
            report.paper_summary = PaperSummary(
                problem=summary.get("problem", ""),
                approach=summary.get("approach", ""),
                key_results=summary.get("key_results", []),
                artifact_scope=summary.get("artifact_scope", ""),
            )
        if summary.get("title") and report.paper.title in ("", "(unknown title)"):
            report.paper.title = summary["title"]
        if summary.get("authors") and not report.paper.authors:
            report.paper.authors = summary["authors"]

        repository = prep.get("repository") or {}
        if repository.get("url") and not report.repository.url:
            report.repository.url = repository["url"]
            # The URL came from the sub-agent, so its found_via must come
            # along: keeping the main agent's stale "not found" would render
            # "URL: https://github.com/… / Found via: not found".
            if not report.repository.found_via or report.repository.found_via == "not found":
                report.repository.found_via = repository.get("found_via", "")
        if repository.get("license_spdx") and not report.repository.license_spdx:
            report.repository.license_spdx = repository["license_spdx"]

        context = _title_tokens(report.paper.title)
        for claim in prep.get("claims") or []:
            # The main agent often restates an extracted claim in its own words;
            # a near-duplicate would be adjudicated (and listed) twice.
            if not any(_claims_match(claim, existing, context) for existing in report.paper_claims):
                report.paper_claims.append(claim)

        env_plan = prep.get("environment_plan") or {}
        if env_plan and report.environment_plan is None and any(env_plan.values()):
            report.environment_plan = EnvironmentPlan(
                install_steps=env_plan.get("install_steps", []),
                run_command=env_plan.get("run_command", ""),
                quick_test=env_plan.get("quick_test", ""),
                dependencies=env_plan.get("dependencies", []),
                key_scripts=env_plan.get("key_scripts", []),
                hardware=env_plan.get("hardware", ""),
                notes=env_plan.get("notes", ""),
            )
        return report

    # -- post-loop review sub-agents ---------------------------------------

    def _review(
        self,
        session: ReproToolSession,
        report: ReproReport,
        mode: str,
        tool_trace: list[dict],
        *,
        workdir: str = "",
    ) -> ReproReport:
        """Refine the finished report: per-claim verification (deep), integrity audit, critic."""
        if mode == "reproduce_deep" and (report.paper_claims or report.claim_verdicts):
            report = self._verify_claims(session, report, tool_trace)
            # The adjudicated claims bound the overall verdict: "reproducible"
            # cannot stand on claims that were not reproduced or never exercised.
            note = _cap_verdict_to_claims(report)
            if note:
                report.self_critique.append(note)
                _emit(self.action_logger, note)
        # Adversarial audit runs before the critic so a flagged trick (e.g. hardcoded
        # results) is visible in the report JSON the critic reviews and can downgrade on.
        report = self._audit_integrity(session, report, tool_trace, workdir=workdir)
        report = self._critique(session, report, tool_trace)
        return report

    def _audit_integrity(
        self,
        session: ReproToolSession,
        report: ReproReport,
        tool_trace: list[dict],
        *,
        workdir: str = "",
    ) -> ReproReport:
        """Adversarial 'unspoken tricks' audit; record its concerns on the report."""
        claims = list(report.paper_claims)
        if not claims and report.paper_summary:
            claims = list(report.paper_summary.key_results)
        env_plan = report.environment_plan.model_dump() if report.environment_plan else None
        # The auditor inspects the workspace with real commands; when the main
        # loop spent the whole budget it would otherwise be refused every one.
        try:
            session.vm.ensure_remaining_steps(_AUDIT_STEP_ALLOWANCE)
        except Exception:  # noqa: BLE001 - a custom session may not track steps
            pass
        result = audit_integrity(
            self.backend,
            session,
            repo_url=report.repository.url or "",
            claims=claims,
            evidence_digest=_evidence_digest(report, tool_trace),
            environment_plan=env_plan,
            workdir=workdir,
            tool_trace=tool_trace,
            action_logger=self.action_logger,
            max_tokens=self._max_tokens,
        )
        report.integrity_concerns = [
            IntegrityConcern(**concern) for concern in result.get("concerns", [])
        ]
        assessment = result.get("overall_assessment", "")
        scope = result.get("scope_note", "")
        report.integrity_assessment = (
            f"{assessment} (Scope: {scope})" if assessment and scope else (assessment or scope)
        )
        _emit(
            self.action_logger,
            f"Integrity audit: {len(report.integrity_concerns)} concern(s) flagged",
        )
        return report

    def _verify_claims(
        self, session: ReproToolSession, report: ReproReport, tool_trace: list[dict]
    ) -> ReproReport:
        """Fan out one focused adjudicator per claim over the gathered evidence."""
        claims = list(report.paper_claims)
        # Structured priors (the main agent's own verdicts), matched to claims
        # paraphrase-tolerantly, so an adjudicator that fails to answer cannot
        # erase them. A verdict for a claim missing from paper_claims is
        # adjudicated as a claim of its own instead of being silently dropped.
        priors: list[Optional[ClaimVerdict]] = [None] * len(claims)
        context = _title_tokens(report.paper.title)
        # Exact restatements are assigned first, so a paraphrase match cannot
        # take a claim that another verdict names word for word.
        unmatched: list[ClaimVerdict] = []
        for verdict in report.claim_verdicts:
            index = next(
                (i for i, claim in enumerate(claims)
                 if priors[i] is None and _claim_key(claim) == _claim_key(verdict.claim)),
                None,
            )
            if index is None:
                unmatched.append(verdict)
            else:
                priors[index] = verdict
        for verdict in unmatched:
            index = next(
                (i for i, claim in enumerate(claims)
                 if priors[i] is None and _claims_match(claim, verdict.claim, context)),
                None,
            )
            if index is None:
                claims.append(verdict.claim)
                priors.append(verdict)
                report.paper_claims.append(verdict.claim)
            else:
                priors[index] = verdict
        digest = _evidence_digest(report, tool_trace)
        _emit(self.action_logger, f"Verifying {len(claims)} claim(s) with per-claim adjudicators")
        traces: list[list[dict]] = [[] for _ in claims]

        def _prior_text(prior: Optional[ClaimVerdict]) -> str:
            if prior is None:
                return ""
            return (
                f"status={prior.status}; evidence={'; '.join(prior.evidence[:4])}; "
                f"notes={prior.notes}"
            )

        def _one(index: int) -> dict:
            return verify_claim(
                self.backend, session, claim=claims[index], evidence_digest=digest,
                prior=_prior_text(priors[index]),
                tool_trace=traces[index], action_logger=self.action_logger,
                max_tokens=self._max_tokens,
            )

        # Read-only, so parallel unless request spacing is configured (same rule
        # as the prep sub-agents).
        if _configured_request_interval(self.backend) <= 0 and len(claims) > 1:
            with ThreadPoolExecutor(max_workers=min(4, len(claims))) as pool:
                results = list(pool.map(_one, range(len(claims))))
        else:
            results = [_one(i) for i in range(len(claims))]

        for trace in traces:
            tool_trace.extend(trace)

        # Merge, don't blindly overwrite: when an adjudicator could not produce a
        # verdict (_unresolved), keep the main run's own verdict for that claim so a
        # run that actually measured results is not collapsed to "not attempted". A
        # real adjudicator verdict (even not_reproduced) still wins, so the
        # independent check is preserved whenever it actually runs.
        merged: list[ClaimVerdict] = []
        preserved = 0
        for index, result in enumerate(results):
            unresolved = result.pop("_unresolved", False)
            prior = priors[index]
            if unresolved and prior is not None and _has_signal(prior):
                # Kept the main run's own grade because independent per-claim
                # verification could not conclude; mark it so the critic/reader
                # knows it was not independently re-confirmed.
                mark = "[kept from the main run; independent verification was inconclusive]"
                marked_notes = f"{prior.notes} {mark}".strip() if prior.notes else mark
                merged.append(prior.model_copy(update={"notes": marked_notes}))
                preserved += 1
            else:
                merged.append(ClaimVerdict(**result))
        report.claim_verdicts = merged
        reproduced = sum(1 for v in merged if v.status == "reproduced")
        suffix = f"; {preserved} preserved from the main run (adjudicator inconclusive)" if preserved else ""
        _emit(self.action_logger, f"Per-claim verification: {reproduced}/{len(merged)} reproduced{suffix}")
        return report

    def _critique(
        self, session: ReproToolSession, report: ReproReport, tool_trace: list[dict]
    ) -> ReproReport:
        """Independent honesty/completeness review; folds concerns in and can downgrade.

        The critic gets the report without its bulky provenance (the full tool
        trace and execution log used to fill the prompt's size cap, so the
        verdict, claims and blockers never reached it) plus a compact digest of
        the executed commands and their output.
        """
        compact = report.model_dump(mode="json", exclude={"tool_trace", "execution_log"})
        crit = critique_report(
            self.backend, session,
            report_json=json.dumps(compact, indent=2, ensure_ascii=False),
            evidence_digest=_evidence_digest(report, tool_trace, max_chars=10000),
            tool_trace=tool_trace, action_logger=self.action_logger,
            max_tokens=self._max_tokens,
        )
        if not crit:
            return report
        for concern in crit.get("concerns", []):
            if concern not in report.self_critique:
                report.self_critique.append(concern)
        if crit.get("overstated"):
            suggested_verdict = crit.get("suggested_verdict")
            if suggested_verdict and _VERDICT_RANK.get(suggested_verdict, 99) < _VERDICT_RANK.get(
                report.overall_verdict, -1
            ):
                _emit(
                    self.action_logger,
                    f"Report critic downgraded verdict {report.overall_verdict} -> {suggested_verdict}",
                )
                report.overall_verdict = suggested_verdict
            suggested_conf = crit.get("suggested_confidence")
            if suggested_conf and _CONFIDENCE_RANK.get(suggested_conf, 99) < _CONFIDENCE_RANK.get(
                report.confidence, -1
            ):
                report.confidence = suggested_conf
        return report

    def _run_tools(
        self,
        session: ReproToolSession,
        tool_calls: list[ToolCall],
        iteration: int,
        label: int,
        tool_trace: list[dict],
    ) -> list[ToolResult]:
        results: list[ToolResult] = []
        for call in tool_calls:
            started_at = _utcnow()
            started = time.monotonic()
            _emit(
                self.action_logger,
                f"Iteration {label}: starting tool {call.name}{_tool_start_suffix(call.name, call.arguments)}",
            )

            result_str = session.dispatch(call.name, call.arguments)

            duration = time.monotonic() - started
            status = _status_label(result_str)
            tool_trace.append(
                {
                    "iteration": iteration,
                    "tool": call.name,
                    "input": call.arguments,
                    "started_at": started_at.isoformat(),
                    "finished_at": _utcnow().isoformat(),
                    "duration_seconds": duration,
                    "status": status,
                    "output": result_str,
                    "output_preview": result_str[:300],
                }
            )
            _emit(
                self.action_logger,
                f"Iteration {label}: finished tool {call.name} in {duration:.1f}s ({status})"
                f"{_tool_finish_suffix(call.name, result_str)}",
            )
            results.append(ToolResult(call_id=call.id, name=call.name, content=result_str))
        return results
