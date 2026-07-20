"""Tests for transcript serialization, history eviction, and checkpoints."""

from __future__ import annotations

from agent_core.checkpoint import (
    Checkpoint,
    clear_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from agent_core.history import evict_old_tool_results
from agent_core.llm.transcript import (
    ToolCall,
    ToolResult,
    Turn,
    transcript_from_dicts,
    transcript_to_dicts,
)


# ---------------------------------------------------------------------------
# Transcript serialization
# ---------------------------------------------------------------------------

def test_transcript_round_trips_through_dicts():
    transcript = [
        Turn(role="user", text="hello"),
        Turn(
            role="assistant",
            text="thinking",
            tool_calls=[ToolCall(id="c1", name="vm_run_command",
                                 arguments={"command": "ls"}, metadata={"sig": "abc"})],
        ),
        Turn(role="user", tool_results=[ToolResult(call_id="c1", name="vm_run_command", content="out")]),
    ]
    restored = transcript_from_dicts(transcript_to_dicts(transcript))
    assert restored == transcript
    assert restored[1].tool_calls[0].metadata == {"sig": "abc"}


# ---------------------------------------------------------------------------
# History eviction
# ---------------------------------------------------------------------------

def _tool_turn(name, content):
    return Turn(role="user", tool_results=[ToolResult(call_id="c", name=name, content=content)])


def test_eviction_noop_when_under_budget():
    transcript = [_tool_turn("vm_run_command", "x" * 100)]
    assert evict_old_tool_results(transcript, max_chars=1000) == 0
    assert transcript[0].tool_results[0].evicted is False


def test_eviction_stubs_old_results_but_keeps_recent():
    # 10 turns of 200 chars = 2000; budget 700, keep 3 most recent (3×200=600 fits).
    transcript = [_tool_turn("vm_run_command", "x" * 200) for _ in range(10)]
    evicted = evict_old_tool_results(transcript, max_chars=700, keep_recent_turns=3)
    assert evicted > 0
    # Recent 3 remain intact.
    for turn in transcript[-3:]:
        assert turn.tool_results[0].evicted is False
    # Some older ones were stubbed.
    assert any(t.tool_results[0].evicted for t in transcript[:-3])
    # Stub text explains what happened (no silent truncation).
    stub = next(t.tool_results[0].content for t in transcript if t.tool_results[0].evicted)
    assert "evicted" in stub


def test_eviction_shrinks_recent_window_when_still_over_budget():
    # All the oversized results sit inside the recent window: the window must
    # shrink rather than leave an over-budget transcript the provider rejects.
    transcript = [_tool_turn("vm_read_file", "x" * 200_000) for _ in range(4)]
    evicted = evict_old_tool_results(transcript, max_chars=300_000, keep_recent_turns=12)
    assert evicted > 0
    total = sum(
        len(r.content) for t in transcript for r in t.tool_results if not r.evicted
    )
    assert total <= 300_000
    # The newest turn always survives.
    assert transcript[-1].tool_results[0].evicted is False


def test_eviction_is_idempotent():
    transcript = [_tool_turn("vm_run_command", "x" * 200) for _ in range(10)]
    first = evict_old_tool_results(transcript, max_chars=500, keep_recent_turns=3)
    second = evict_old_tool_results(transcript, max_chars=500, keep_recent_turns=3)
    assert first > 0
    assert second == 0  # already-evicted results are not re-evicted


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

def _sample_checkpoint() -> Checkpoint:
    return Checkpoint(
        transcript=[
            Turn(role="user", text="start"),
            Turn(role="assistant", tool_calls=[ToolCall(id="c1", name="vm_run_command", arguments={})]),
            Turn(role="user", tool_results=[ToolResult(call_id="c1", name="vm_run_command", content="out")]),
        ],
        tool_trace=[{"tool": "vm_run_command", "output": "out"}],
        iteration=3,
        wrap_up_sent=False,
        last_text="",
    )


def test_checkpoint_save_and_load_round_trip(tmp_path):
    path = tmp_path / "review.checkpoint.json"
    save_checkpoint(path, _sample_checkpoint())
    loaded = load_checkpoint(path)
    assert loaded is not None
    assert loaded.iteration == 3
    assert loaded.tool_trace == [{"tool": "vm_run_command", "output": "out"}]
    assert loaded.transcript[1].tool_calls[0].id == "c1"


def test_load_checkpoint_missing_returns_none(tmp_path):
    assert load_checkpoint(tmp_path / "nope.json") is None


def test_load_checkpoint_corrupt_returns_none(tmp_path):
    path = tmp_path / "bad.checkpoint.json"
    path.write_text("{not valid json")
    assert load_checkpoint(path) is None


def test_load_checkpoint_invalid_utf8_returns_none(tmp_path):
    path = tmp_path / "bad.checkpoint.json"
    path.write_bytes(b'{"version": 1, "junk": "\xff\xfe"}')
    assert load_checkpoint(path) is None


def test_load_checkpoint_rejects_fingerprint_mismatch(tmp_path):
    # A checkpoint written for one paper must never be resumed as another's.
    path = tmp_path / "review.checkpoint.json"
    checkpoint = _sample_checkpoint()
    checkpoint.fingerprint = "paper-a"
    save_checkpoint(path, checkpoint)
    assert load_checkpoint(path, expected_fingerprint="paper-b") is None
    loaded = load_checkpoint(path, expected_fingerprint="paper-a")
    assert loaded is not None
    assert loaded.fingerprint == "paper-a"
    # Without an expectation, any checkpoint loads (compat with older callers).
    assert load_checkpoint(path) is not None


def test_clear_checkpoint(tmp_path):
    path = tmp_path / "review.checkpoint.json"
    save_checkpoint(path, _sample_checkpoint())
    assert path.exists()
    clear_checkpoint(path)
    assert not path.exists()
    # Safe to call again on a missing file.
    clear_checkpoint(path)
