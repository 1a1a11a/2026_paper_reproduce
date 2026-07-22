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
from agent_core.llm.transcript import ToolCall, ToolResult, Turn

from paper_agent.parsing import (
    MAX_REPAIR_ATTEMPTS,
    build_report,
    extract_report_json,
    load_report_payload,
    repair_prompt,
)
from paper_agent.prompts import WRAP_UP_MESSAGE, build_initial_message, system_prompt
from paper_agent.schema import (
    ClaimVerdict,
    EnvironmentPlan,
    IntegrityConcern,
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
_REPAIR_MAX_TOKENS = 4096
_MAX_CONTINUATION_NUDGES = 3  # text-only mid-run responses to push past before giving up
_LOG_PREVIEW_LIMIT = 220


def _run_fingerprint(mode: str, pdf_source: str, repo_hint: Optional[str]) -> str:
    """Identity of one (paper, mode) run, stored in its checkpoint.

    The default checkpoint path is fixed per mode (repro_report_<mode>.checkpoint.json),
    so without this a crashed run's checkpoint for paper A would be resumed as
    paper B's run.
    """
    key = "|".join([mode, pdf_source or "", repo_hint or ""])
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


def _evidence_digest(report: ReproReport, max_entries: int = 140, max_chars: int = 24000) -> str:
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
    """
    log = report.execution_log
    entries = list(log[-max_entries:]) if len(log) > max_entries else list(log)
    dropped = len(log) - len(entries)

    trace: list[str] = []
    if dropped > 0:
        trace.append(
            f"[... {dropped} earlier command(s) omitted; showing the {len(entries)} most recent ...]"
        )
    for entry in entries:
        trace.append(f"$ {entry.command[:180]} (exit {entry.exit_code})")
    trace_text = "\n".join(trace)

    # Newest first: the final benchmark commands hold the measured values the
    # adjudicator needs, so they must survive the char budget ahead of setup.
    outputs: list[str] = []
    budget = max_chars - len(trace_text)
    for entry in reversed(entries):
        if budget <= 0:
            break
        out = (entry.stdout or entry.stderr or "").strip().replace("\n", " ")
        if not out:
            continue
        block = f"$ {entry.command[:180]} (exit {entry.exit_code}) -> {out[:1500]}"
        outputs.append(block[:budget])
        budget -= len(block) + 1

    parts = ["Commands executed (oldest first):", trace_text]
    if outputs:
        parts += ["", "Output of the most recent commands (newest first):", "\n".join(outputs)]
    return "\n".join(parts)


def _claim_key(text: str) -> str:
    """Normalized key for matching a main-run verdict's claim to a paper_claims entry."""
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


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
        """Run the reproduction loop and return a structured ReproReport."""
        session = ReproToolSession(pdf_path=pdf_path, vm_context=vm_context)
        prompt = system_prompt(mode)
        _emit(
            self.action_logger,
            f"Started {mode} run with {self.backend.name} model {self.model}",
        )
        fingerprint = _run_fingerprint(mode, pdf_source, repo_hint)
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
                last_text = response.text
                _emit(
                    self.action_logger,
                    f"Iteration {label}: received response in {time.monotonic() - started:.1f}s "
                    f"(stop_reason={response.stop_reason})",
                )

                transcript.append(
                    Turn(role="assistant", text=response.text, tool_calls=response.tool_calls)
                )

                if response.tool_calls:
                    results = self._run_tools(session, response.tool_calls, iteration, label, tool_trace)
                    transcript.append(Turn(role="user", tool_results=results))
                elif (
                    response.stop_reason == "complete"
                    and not extract_report_json(response.text)
                    and continuation_nudges < _MAX_CONTINUATION_NUDGES
                ):
                    # A text-only planning turn is not the final report; ending
                    # here would let the repair path fabricate one with no
                    # evidence. Nudge the model to keep going.
                    continuation_nudges += 1
                    transcript.append(
                        Turn(
                            role="user",
                            text=(
                                "You stopped without the final <repro_report> block. "
                                "If the run is complete, output the final report now "
                                "inside <repro_report>...</repro_report>. Otherwise "
                                "continue by calling the tools you need."
                            ),
                        )
                    )
                    _emit(
                        self.action_logger,
                        f"Iteration {label}: text-only response without a report; "
                        f"nudging the model to continue "
                        f"({continuation_nudges}/{_MAX_CONTINUATION_NUDGES})",
                    )
                else:
                    if response.stop_reason != "complete":
                        _emit(self.action_logger, f"Iteration {label}: stopping on stop_reason={response.stop_reason}")
                    break

                if iteration >= self.wrap_up_at and not wrap_up_sent:
                    transcript[-1].text = WRAP_UP_MESSAGE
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

            report = self._parse_report(last_text, mode, pdf_source, tool_trace)
            report = self._merge_prep(report, prep)
            if self.enable_subagents:
                report = self._review(session, report, mode, tool_trace)
            _emit(self.action_logger, f"Run completed with {len(tool_trace)} tool calls")
            if checkpoint_path:
                clear_checkpoint(checkpoint_path)
            return report
        except Exception as exc:
            _emit(self.action_logger, f"Run failed: {exc}")
            raise
        finally:
            session.close()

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
            )

        def _claims(summary: Optional[dict] = None) -> list[str]:
            return extract_claims(
                self.backend, session,
                paper_title=(summary or {}).get("title") or paper_title,
                summary=summary, abstract=abstract,
                tool_trace=traces["extract_claims"], action_logger=self.action_logger,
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

        for claim in prep.get("claims") or []:
            if claim not in report.paper_claims:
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
        self, session: ReproToolSession, report: ReproReport, mode: str, tool_trace: list[dict]
    ) -> ReproReport:
        """Refine the finished report: per-claim verification (deep), integrity audit, critic."""
        if mode == "reproduce_deep" and report.paper_claims:
            report = self._verify_claims(session, report, tool_trace)
        # Adversarial audit runs before the critic so a flagged trick (e.g. hardcoded
        # results) is visible in the report JSON the critic reviews and can downgrade on.
        report = self._audit_integrity(session, report, tool_trace)
        report = self._critique(session, report, tool_trace)
        return report

    def _audit_integrity(
        self, session: ReproToolSession, report: ReproReport, tool_trace: list[dict]
    ) -> ReproReport:
        """Adversarial 'unspoken tricks' audit; record its concerns on the report."""
        claims = list(report.paper_claims)
        if not claims and report.paper_summary:
            claims = list(report.paper_summary.key_results)
        env_plan = report.environment_plan.model_dump() if report.environment_plan else None
        result = audit_integrity(
            self.backend,
            session,
            repo_url=report.repository.url or "",
            claims=claims,
            evidence_digest=_evidence_digest(report),
            environment_plan=env_plan,
            tool_trace=tool_trace,
            action_logger=self.action_logger,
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
        digest = _evidence_digest(report)
        # Structured priors (the main agent's own verdicts) keyed by normalized
        # claim text, so an adjudicator that fails to answer cannot erase them.
        prior_by_key = {_claim_key(v.claim): v for v in report.claim_verdicts}
        prior_str_by_key = {
            _claim_key(v.claim): f"status={v.status}; evidence={'; '.join(v.evidence[:4])}; notes={v.notes}"
            for v in report.claim_verdicts
        }
        _emit(self.action_logger, f"Verifying {len(claims)} claim(s) with per-claim adjudicators")
        traces: list[list[dict]] = [[] for _ in claims]

        def _one(index: int) -> dict:
            return verify_claim(
                self.backend, session, claim=claims[index], evidence_digest=digest,
                prior=prior_str_by_key.get(_claim_key(claims[index]), ""),
                tool_trace=traces[index], action_logger=self.action_logger,
            )

        # Read-only, so parallel unless request spacing is configured (same rule
        # as the prep sub-agents).
        if _configured_request_interval(self.backend) <= 0:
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
            prior = prior_by_key.get(_claim_key(claims[index]))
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
        """Independent honesty/completeness review; folds concerns in and can downgrade."""
        from paper_agent.report import format_json  # local import avoids a cycle at import time

        crit = critique_report(
            self.backend, session, report_json=format_json(report),
            tool_trace=tool_trace, action_logger=self.action_logger,
        )
        if not crit:
            return report
        report.self_critique = crit.get("concerns", [])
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

    def _parse_report(
        self, last_text: str, mode: str, pdf_source: str, tool_trace: list[dict]
    ) -> ReproReport:
        raw = load_report_payload(
            full_text=last_text,
            retry_json=self._make_retry(mode),
        )
        return build_report(
            raw=raw, mode=mode, pdf_source=pdf_source, tool_trace=tool_trace, model=self.model
        )

    def _make_retry(self, mode: str) -> Callable[[str, Optional[str], int], Optional[str]]:
        def _retry(candidate_text: str, parse_error: Optional[str], attempt: int) -> Optional[str]:
            _emit(self.action_logger, f"Repair attempt {attempt}: requesting corrected report JSON")
            transcript = [
                Turn(role="user", text="Produce the final <repro_report> JSON for this run."),
                Turn(role="assistant", text=candidate_text.strip() or "(no textual response)"),
                Turn(
                    role="user",
                    text=f"Repair attempt {attempt} of {MAX_REPAIR_ATTEMPTS}.\n{repair_prompt(parse_error)}",
                ),
            ]
            response = self.backend.generate(
                system=system_prompt(mode),
                transcript=transcript,
                tools=[],
                max_tokens=min(_REPAIR_MAX_TOKENS, self._max_tokens),
                on_retry=lambda m: _emit(self.action_logger, m),
            )
            return extract_report_json(response.text)

        return _retry
