"""Tests proving real AI signal detection differs cleanly from evenly spaced test clips."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.analyzer import analyze_video
from app.video_processor import probe_video
from tests.conftest import KNOWN_PEAKS


def _overlaps_window(start: float, end: float, ps: float, pe: float) -> bool:
    return not (end <= ps or start >= pe)


def test_ai_analysis_finds_actual_peaks(sample_video_path: Path) -> None:
    meta = probe_video(sample_video_path)
    result = analyze_video(
        sample_video_path,
        meta=meta,
        clip_count=5,
        target_duration=6.0,
        mode="ai",
    )

    assert result.effective_mode == "ai_highlight"
    assert result.fallback_used is False
    assert result.audio_analyzed is True
    assert len(result.selected) == 5

    # Every selected clip must be honestly tagged as an AI-selected highlight
    for clip in result.selected:
        assert clip.selection_mode == "ai_highlight"
        assert clip.selection_label == "AI-Selected Highlight"
        assert clip.score > 40.0
        assert clip.selection_reason

    # Verify at least 4 of the 5 known asymmetric highlight bursts were captured
    hits = 0
    for ps, pe in KNOWN_PEAKS:
        if any(_overlaps_window(c.start_time, c.end_time, ps, pe) for c in result.selected):
            hits += 1
    assert hits >= 4, f"Expected AI picks to hit >=4/5 known peaks, got {hits}: {result.selected}"

    # Verify windows are non-overlapping
    ordered = sorted(result.selected, key=lambda c: c.start_time)
    for left, right in zip(ordered, ordered[1:]):
        assert left.end_time <= right.start_time + 0.1


def test_even_mode_is_explicitly_labeled_test_clip(sample_video_path: Path) -> None:
    meta = probe_video(sample_video_path)
    result = analyze_video(
        sample_video_path,
        meta=meta,
        clip_count=5,
        target_duration=6.0,
        mode="test_even",
    )

    assert result.effective_mode == "evenly_spaced_test"
    assert result.fallback_used is False
    assert len(result.selected) == 5
    for clip in result.selected:
        assert clip.selection_mode == "evenly_spaced_test"
        assert clip.selection_label == "Evenly Spaced Test Clip"
        assert "evenly spaced" in clip.selection_reason.lower()

    # Check spacing is uniform
    starts = [c.start_time for c in result.selected]
    diffs = [round(b - a, 1) for a, b in zip(starts, starts[1:])]
    assert max(diffs) - min(diffs) <= 0.2


def test_flat_video_honest_fallback_in_auto_mode(flat_silent_video_path: Path) -> None:
    meta = probe_video(flat_silent_video_path)
    result = analyze_video(
        flat_silent_video_path,
        meta=meta,
        clip_count=5,
        target_duration=5.0,
        mode="auto",
    )

    assert result.effective_mode == "evenly_spaced_test"
    assert result.fallback_used is True
    assert result.fallback_reason is not None
    assert len(result.selected) == 5
    assert all(c.selection_mode == "evenly_spaced_test" for c in result.selected)


def test_flat_video_refuses_to_fake_in_strict_ai_mode(flat_silent_video_path: Path) -> None:
    meta = probe_video(flat_silent_video_path)
    with pytest.raises(ValueError, match="refused to fake"):
        analyze_video(
            flat_silent_video_path,
            meta=meta,
            clip_count=5,
            target_duration=5.0,
            mode="ai",
        )
