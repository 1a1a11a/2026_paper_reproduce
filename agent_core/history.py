"""Bound the conversation transcript so long reviews don't overflow context.

Tool-result bodies (VM stdout, PDF extracts, fetched files) dominate token
usage and are re-sent on every subsequent request. Once their combined size
crosses a threshold, replace the oldest ones with a short stub, always keeping
the most recent turns intact. This directly addresses the unbounded-growth
landmine flagged in the review without discarding recent evidence the model is
still reasoning about.
"""

from __future__ import annotations

from agent_core.llm.transcript import Turn

# Roughly ~4 chars/token; 300k chars ≈ 75k tokens of tool output, comfortably
# under every current model's context window while leaving room for the system
# prompt, assistant turns, and the next response.
DEFAULT_MAX_TOOL_RESULT_CHARS = 300_000
DEFAULT_KEEP_RECENT_TURNS = 12


def _stub(name: str, size: int) -> str:
    return (
        f"[evicted: earlier {name or 'tool'} result ({size} chars) omitted to "
        "keep the conversation within the context window]"
    )


def evict_old_tool_results(
    transcript: list[Turn],
    *,
    max_chars: int = DEFAULT_MAX_TOOL_RESULT_CHARS,
    keep_recent_turns: int = DEFAULT_KEEP_RECENT_TURNS,
) -> int:
    """Stub old tool-result bodies until total size is under ``max_chars``.

    Turns within the last ``keep_recent_turns`` are preferred survivors, but
    when the oversized results all sit inside that recent window (a few huge
    reads in a row) the window shrinks — leaving only the newest turn — rather
    than silently keeping an over-budget transcript that the provider would
    reject. Returns the number of tool results that were newly evicted (0 if
    nothing changed), so the caller can log it — silent truncation would read
    as "kept everything".
    """
    def total_size() -> int:
        return sum(
            len(r.content)
            for turn in transcript
            for r in turn.tool_results
            if not r.evicted
        )

    if total_size() <= max_chars:
        return 0

    evicted = 0
    window = max(1, keep_recent_turns)
    while window >= 1:
        cutoff = max(0, len(transcript) - window)
        for turn in transcript[:cutoff]:
            for result in turn.tool_results:
                if result.evicted:
                    continue
                original = len(result.content)
                result.content = _stub(result.name, original)
                result.evicted = True
                evicted += 1
                if total_size() <= max_chars:
                    return evicted
        window -= 1
    return evicted
