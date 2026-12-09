"""Pydantic data models for AE review inputs and outputs."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel


# ---------------------------------------------------------------------------
# New supporting models
# ---------------------------------------------------------------------------

class CommandLogEntry(BaseModel):
    """One recorded VM command execution."""
    command: str
    cwd: Optional[str] = None
    stdout: str
    stderr: str
    exit_code: int
    duration_seconds: float
    timestamp: datetime
    success: bool
    step_number: int
    # Which sub-agent ran the command ("" = the main loop), e.g. "audit_integrity".
    source: str = ""


class PaperSummary(BaseModel):
    """Structured summary extracted from the paper."""
    main_problem: str
    proposed_approach: str
    key_results_claimed: list[str]
    artifact_scope: str        # What the artifact covers vs. full paper
    requested_badges: list[str]


class VMContext(BaseModel):
    """SSH connection parameters for the reproduction VM."""
    host: str
    user: str
    key_path: str = ""
    password: str = ""
    port: int = 22
    step_budget: int = 50


# ---------------------------------------------------------------------------
# Core submission / review models
# ---------------------------------------------------------------------------

class ArtifactSubmission(BaseModel):
    paper_title: str
    abstract: str
    github_url: str
    paper_url: Optional[str] = None
    supplemental_notes: Optional[str] = None
    # HotCRP context (optional)
    hotcrp_url: Optional[str] = None
    hotcrp_paper_id: Optional[int] = None
    # VM context (optional)
    vm_context: Optional[VMContext] = None


class BadgeVerdict(BaseModel):
    badge: Literal["artifacts_available", "artifacts_functional", "results_reproduced"]
    recommended: bool
    confidence: Literal["high", "medium", "low"]
    evidence: list[str]
    gaps: list[str]


class ReviewResult(BaseModel):
    submission: ArtifactSubmission
    badges: list[BadgeVerdict]
    overall_summary: str
    reviewer_notes: str
    tool_trace: list[dict]
    timestamp: datetime
    agent_model: str
    paper_summary: Optional[PaperSummary] = None
    execution_log: list[CommandLogEntry] = []
    # Questions the reviewer wants relayed to the authors. The model proposes
    # them here; the CLI is what actually posts them (sanitized), so no
    # model-authored text reaches HotCRP without passing the sanitizer.
    author_questions: list[str] = []
