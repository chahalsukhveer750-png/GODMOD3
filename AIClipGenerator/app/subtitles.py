"""Subtitle formatting utilities (SRT and styled ASS) for highlight clips."""

from __future__ import annotations

import textwrap
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SubtitleCue:
    """A single timed subtitle caption relative to a clip's start time."""

    start: float
    end: float
    text: str


def _format_srt_timestamp(seconds: float) -> str:
    clamped = max(0.0, seconds)
    total_ms = int(round(clamped * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _format_ass_timestamp(seconds: float) -> str:
    clamped = max(0.0, seconds)
    total_cs = int(round(clamped * 100))
    hours, rem = divmod(total_cs, 360_000)
    minutes, rem = divmod(rem, 6000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def wrap_caption(text: str, max_chars: int = 34) -> str:
    """Wrap caption text onto up to two balanced lines."""
    clean = " ".join(text.strip().split())
    if not clean:
        return ""
    lines = textwrap.wrap(clean, width=max_chars, break_long_words=False)
    if len(lines) <= 2:
        return "\n".join(lines)
    # Collapse overflow into two readable lines
    midpoint = max(1, len(lines) // 2)
    return "\n".join([" ".join(lines[:midpoint]), " ".join(lines[midpoint:])])


def _escape_ass_text(text: str) -> str:
    return (
        text.replace("\\", r"\\")
        .replace("{", "(")
        .replace("}", ")")
        .replace("\n", r"\N")
    )


def normalize_cues(cues: list[SubtitleCue], clip_duration: float) -> list[SubtitleCue]:
    """Clamp cues inside [0, clip_duration] and guarantee monotonic non-empty spans."""
    normalized: list[SubtitleCue] = []
    for cue in sorted(cues, key=lambda c: c.start):
        start = max(0.0, min(cue.start, max(0.0, clip_duration - 0.1)))
        end = max(start + 0.1, min(cue.end, clip_duration))
        text = " ".join(cue.text.strip().split())
        if not text:
            continue
        if normalized and start < normalized[-1].end:
            start = normalized[-1].end
            if end <= start + 0.05:
                continue
        normalized.append(SubtitleCue(start=start, end=end, text=text))
    return normalized


def write_srt(cues: list[SubtitleCue], clip_duration: float, path: Path) -> Path:
    """Write normalized cues to a UTF-8 SRT file."""
    valid_cues = normalize_cues(cues, clip_duration)
    blocks: list[str] = []
    for idx, cue in enumerate(valid_cues, start=1):
        wrapped = wrap_caption(cue.text, max_chars=38)
        blocks.append(
            f"{idx}\n"
            f"{_format_srt_timestamp(cue.start)} --> {_format_srt_timestamp(cue.end)}\n"
            f"{wrapped}\n"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(blocks), encoding="utf-8")
    return path


def write_ass(
    cues: list[SubtitleCue],
    clip_duration: float,
    path: Path,
    video_width: int,
    video_height: int,
    title: str | None = None,
    badge_text: str | None = None,
    is_test_clip: bool = False,
) -> Path:
    """Write a crisp, high-contrast ASS subtitle + optional title/badge script."""
    valid_cues = normalize_cues(cues, clip_duration)

    # Scale typography proportionally to frame size so 9:16 and 16:9 both read cleanly
    min_dim = min(video_width, video_height)
    is_portrait = video_height > video_width
    sub_font_size = max(18, int(round(min_dim * (0.042 if is_portrait else 0.045))))
    title_font_size = max(20, int(round(min_dim * (0.052 if is_portrait else 0.048))))
    badge_font_size = max(13, int(round(min_dim * 0.028)))
    margin_lr = max(24, int(round(video_width * 0.06)))
    margin_bottom = max(28, int(round(video_height * (0.14 if is_portrait else 0.075))))
    margin_top = max(22, int(round(video_height * (0.065 if is_portrait else 0.05))))
    badge_top = max(10, int(round(margin_top * 0.45)))

    # ASS colors are &HAABBGGRR (alpha 00 = opaque, FF = transparent)
    # Teal #0d6e62 -> BB=62 GG=6E RR=0D | Amber #b45309 -> BB=09 GG=53 RR=B4
    accent_bg = "&H1A0953B4" if is_test_clip else "&H1A626E0D"
    max_sub_chars = 30 if is_portrait else 40
    max_title_chars = 24 if is_portrait else 38

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {video_width}
PlayResY: {video_height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Subtitle,DejaVu Sans,{sub_font_size},&H00FFFFFF,&H00FFFFFF,&H00121417,&H96000000,-1,0,0,0,100,100,0,0,3,6,0,2,{margin_lr},{margin_lr},{margin_bottom},1
Style: Title,DejaVu Sans,{title_font_size},&H00FFFFFF,&H00FFFFFF,&H00121417,&HB4121417,-1,0,0,0,100,100,0,0,3,8,0,8,{margin_lr},{margin_lr},{margin_top + badge_font_size + 14},1
Style: Badge,DejaVu Sans,{badge_font_size},&H00FFFFFF,&H00FFFFFF,{accent_bg},{accent_bg},-1,0,0,0,100,100,1,0,3,5,0,8,{margin_lr},{margin_lr},{badge_top},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    full_end = _format_ass_timestamp(clip_duration)
    title_end = _format_ass_timestamp(min(clip_duration, max(3.5, clip_duration * 0.45)))

    if badge_text:
        safe_badge = _escape_ass_text(badge_text.upper())
        events.append(f"Dialogue: 2,0:00:00.00,{full_end},Badge,,0,0,0,,{safe_badge}")

    if title:
        wrapped_title = _escape_ass_text(wrap_caption(title, max_chars=max_title_chars))
        events.append(f"Dialogue: 2,0:00:00.00,{title_end},Title,,0,0,0,,{wrapped_title}")

    for cue in valid_cues:
        wrapped = _escape_ass_text(wrap_caption(cue.text, max_chars=max_sub_chars))
        start_s = _format_ass_timestamp(cue.start)
        end_s = _format_ass_timestamp(cue.end)
        events.append(f"Dialogue: 1,{start_s},{end_s},Subtitle,,0,0,0,,{wrapped}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return path
