"""Tests for SRT/ASS subtitle writers and engaging title generation."""

from __future__ import annotations

from pathlib import Path

from app.subtitles import SubtitleCue, write_ass, write_srt
from app.title_generator import generate_title


def test_write_srt_formats_and_clamps(tmp_path: Path) -> None:
    out = tmp_path / "clip.srt"
    cues = [
        SubtitleCue(start=-1.0, end=2.5, text="First highlight cue with enough words to test wrapping cleanly"),
        SubtitleCue(start=2.0, end=99.0, text="Second cue clamped to clip duration"),
    ]
    write_srt(cues, clip_duration=6.0, path=out)
    text = out.read_text(encoding="utf-8")
    assert "00:00:00,000 --> 00:00:02,500" in text
    assert "00:00:02,500 --> 00:00:06,000" in text
    assert "First highlight cue" in text


def test_write_ass_includes_title_badge_and_escapes_braces(tmp_path: Path) -> None:
    out = tmp_path / "clip.ass"
    cues = [SubtitleCue(start=0.5, end=3.0, text="Look at {this} jump!")]
    write_ass(
        cues=cues,
        clip_duration=5.0,
        path=out,
        video_width=720,
        video_height=1280,
        title="Peak {Action} Burst",
        badge_text="AI PICK #1 · 92/100",
        is_test_clip=False,
    )
    text = out.read_text(encoding="utf-8")
    assert "PlayResX: 720" in text
    assert "PlayResY: 1280" in text
    assert "AI PICK #1 · 92/100" in text
    assert "Peak (Action) Burst" in text
    assert "Look at (this) jump!" in text


def test_titles_are_unique_and_mode_honest() -> None:
    used: set[str] = set()
    ai_titles = [
        generate_title(i, "ai_highlight", "audio_energy", used_titles=used)
        for i in range(1, 6)
    ]
    assert len(set(ai_titles)) == 5
    assert all("test slice" not in t.lower() for t in ai_titles)

    test_title = generate_title(1, "evenly_spaced_test", "even_slice")
    assert "test slice" in test_title.lower()

    whisper_title = generate_title(
        1,
        "ai_highlight",
        "combined",
        transcript_text="We finally landed the biggest comeback of the season!",
        transcript_source="whisper",
    )
    assert whisper_title
    assert "test slice" not in whisper_title.lower()
