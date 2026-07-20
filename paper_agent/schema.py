"""Pydantic models for the paper-reproducibility CLI.

These describe the *output* of a reproduction run. The input to a run is just a
PDF (local path or URL) plus a mode; everything structured here is produced by
the agent and assembled by :mod:`repro_agent.parsing`.

``CommandLogEntry`` is reused from the AE reviewer package so the VM execution
record has a single shape across both tools.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel

# Reuse the existing per-command execution record — same VM executor feeds it.
from agent_core.schema import CommandLogEntry, VMContext

Mode = Literal["reproduce", "reproduce_deep"]

# How thoroughly a paper's claims were reproduced.
Verdict = Literal[
    "reproducible",
    "partially_reproducible",
    "not_reproducible",
    "inconclusive",
]
Confidence = Literal["high", "medium", "low"]
ClaimStatus = Literal[
    "reproduced",
    "partially_reproduced",
    "not_reproduced",
    "not_attempted",
]
StepStatus = Literal["completed", "failed", "skipped", "partial"]


class PaperInfo(BaseModel):
    """What we know about the paper under evaluation."""

    title: str = "(unknown title)"
    authors: list[str] = []
    source: str = ""  # local PDF path or URL the run was given


class PaperSummary(BaseModel):
    """Structured summary produced by the paper-summarization sub-agent."""

    problem: str = ""
    approach: str = ""
    key_results: list[str] = []
    artifact_scope: str = ""  # what the artifact covers vs. the full paper


class RepoInfo(BaseModel):
    """The open-source repository the paper points to (if any)."""

    url: Optional[str] = None
    found_via: str = ""  # e.g. "stated in paper", "web search", "github search"
    cloned: bool = False
    commit: Optional[str] = None
    license_spdx: Optional[str] = None


class EnvironmentPlan(BaseModel):
    """Install/run plan produced by the environment-inspector sub-agent."""

    install_steps: list[str] = []
    run_command: str = ""  # the quickstart / main entry command
    quick_test: str = ""  # a fast smoke test to confirm the artifact works
    dependencies: list[str] = []
    key_scripts: list[str] = []  # scripts that produce the paper's results
    hardware: str = ""  # GPU/CPU/RAM the artifact requires, if stated
    notes: str = ""


class PlanStep(BaseModel):
    """One step in the evaluation plan and how it turned out."""

    step: str
    status: StepStatus = "skipped"
    detail: str = ""


class ClaimVerdict(BaseModel):
    """The reproduction outcome for a single claim from the paper."""

    claim: str
    status: ClaimStatus = "not_attempted"
    confidence: Confidence = "low"
    evidence: list[str] = []
    notes: str = ""


class IntegrityConcern(BaseModel):
    """A suspected evaluation shortcut that makes the artifact only *look* reproducible.

    Produced by the adversarial integrity auditor, which — unlike the charitable
    reproduction loop — tries to *disprove* the paper's claims (hardcoded/cached
    results, cherry-picked seeds, scaled-down runs, crippled baselines, disabled
    correctness checks, misleading timing, and so on).
    """

    category: str  # e.g. "hardcoded_or_cached_results", "crippled_baseline"
    severity: Confidence = "medium"  # high|medium|low — how badly it undermines the claims
    confidence: Confidence = "low"  # high|medium|low — how sure the auditor is
    description: str
    evidence: list[str] = []
    affected_claims: list[str] = []


class ReproReport(BaseModel):
    """The full reproducibility report for one paper."""

    mode: Mode
    paper: PaperInfo
    paper_summary: Optional[PaperSummary] = None
    repository: RepoInfo = RepoInfo()
    environment_plan: Optional[EnvironmentPlan] = None

    overall_verdict: Verdict = "inconclusive"
    confidence: Confidence = "low"
    summary: str = ""

    paper_claims: list[str] = []
    evaluation_plan: list[PlanStep] = []
    claim_verdicts: list[ClaimVerdict] = []
    reproduction_steps: list[str] = []  # human-readable commands/instructions followed
    environment: dict = {}  # os, python, hardware notes the agent observed
    blockers: list[str] = []
    recommendations: list[str] = []
    # Independent self-review of this report by the report-critic sub-agent.
    self_critique: list[str] = []
    # Adversarial "unspoken tricks" audit of the artifact by the integrity sub-agent.
    integrity_concerns: list[IntegrityConcern] = []
    integrity_assessment: str = ""  # the auditor's bottom line (+ scope note)

    # Infrastructure / provenance (filled by the CLI + agent, not the model).
    tool_trace: list[dict] = []
    execution_log: list[CommandLogEntry] = []
    timestamp: datetime
    agent_model: str


__all__ = [
    "Mode",
    "Verdict",
    "Confidence",
    "ClaimStatus",
    "StepStatus",
    "PaperInfo",
    "PaperSummary",
    "RepoInfo",
    "EnvironmentPlan",
    "PlanStep",
    "ClaimVerdict",
    "IntegrityConcern",
    "ReproReport",
    "CommandLogEntry",
    "VMContext",
]
