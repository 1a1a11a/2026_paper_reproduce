"""Resumable review checkpoints.

A VM-heavy review can run for many iterations and a long wall-clock time; a
crash near the end used to lose every gathered piece of evidence. The loop
persists a JSON checkpoint after each iteration containing the normalized
transcript plus the tool trace. On restart the loop rebuilds the conversation
from that transcript and continues where it left off.

The transcript is model-facing text (no reviewer credentials — the VM context
is hidden from the model), and the tool trace holds tool outputs only, so a
checkpoint is no more sensitive than the review report written beside it.
Live connections (SSH sessions) are not part of a checkpoint; on resume the
model simply re-runs ``vm_connect`` if it needs the VM again.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from agent_core.llm.transcript import Turn, transcript_from_dicts, transcript_to_dicts

_CHECKPOINT_VERSION = 1


@dataclass
class Checkpoint:
    transcript: list[Turn]
    tool_trace: list[dict]
    iteration: int
    wrap_up_sent: bool
    last_text: str
    # Identifies which submission (and run mode) this checkpoint belongs to, so
    # a stale checkpoint left by paper A's crashed run is never resumed as
    # paper B's review when both runs share the same checkpoint path.
    fingerprint: str = ""
    # Caller-defined JSON-serializable state that must survive a resume (e.g.
    # the repro agent's sub-agent prep, which only exists as prose in the
    # transcript and would otherwise be lost to the structured report).
    extra: dict[str, Any] = field(default_factory=dict)


def save_checkpoint(path: str | os.PathLike[str], checkpoint: Checkpoint) -> None:
    """Atomically write a checkpoint (temp file + os.replace) so a crash mid-write
    never leaves a truncated, unparseable checkpoint behind."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": _CHECKPOINT_VERSION,
        "fingerprint": checkpoint.fingerprint,
        "iteration": checkpoint.iteration,
        "wrap_up_sent": checkpoint.wrap_up_sent,
        "last_text": checkpoint.last_text,
        "transcript": transcript_to_dicts(checkpoint.transcript),
        "tool_trace": checkpoint.tool_trace,
        "extra": checkpoint.extra,
    }
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent), prefix=target.name, suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            # default=str: tool inputs occasionally carry non-JSON-native values
            # (provider SDK types); a checkpoint must degrade, not crash the run.
            json.dump(payload, fh, default=str)
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def load_checkpoint(
    path: str | os.PathLike[str],
    *,
    expected_fingerprint: Optional[str] = None,
) -> Optional[Checkpoint]:
    """Return the checkpoint at ``path``, or None if missing/unreadable/incompatible.

    With ``expected_fingerprint`` set, a checkpoint written for a different
    submission or mode is treated as incompatible.
    """
    target = Path(path)
    if not target.exists():
        return None
    try:
        data: dict[str, Any] = json.loads(target.read_text(encoding="utf-8"))
    # ValueError covers JSONDecodeError and UnicodeDecodeError: a corrupt
    # checkpoint must mean "start fresh", never a crash on every resume.
    except (OSError, ValueError):
        return None
    if data.get("version") != _CHECKPOINT_VERSION:
        return None
    if (
        expected_fingerprint is not None
        and data.get("fingerprint") != expected_fingerprint
    ):
        return None
    try:
        return Checkpoint(
            transcript=transcript_from_dicts(data.get("transcript") or []),
            tool_trace=list(data.get("tool_trace") or []),
            iteration=int(data.get("iteration", 0)),
            wrap_up_sent=bool(data.get("wrap_up_sent", False)),
            last_text=str(data.get("last_text", "")),
            fingerprint=str(data.get("fingerprint", "")),
            extra=dict(data.get("extra") or {}),
        )
    except Exception:
        return None


def clear_checkpoint(path: str | os.PathLike[str]) -> None:
    """Delete a checkpoint once the review has completed successfully."""
    try:
        Path(path).unlink()
    except OSError:
        pass
