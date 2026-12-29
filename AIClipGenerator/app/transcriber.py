"""Speech transcription (optional Whisper) with honest signal-based caption fallback."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

from app.analyzer import HighlightCandidate, TimelinePoint
from app.config import ENABLE_WHISPER, WHISPER_MODEL
from app.subtitles import SubtitleCue
from app.video_processor import extract_clip_audio

logger = logging.getLogger(__name__)

_WHISPER_BACKEND: tuple[str, object] | None = None
_WHISPER_CHECKED = False


def _load_whisper_backend() -> tuple[str, object] | None:
    """Lazily detect faster-whisper or openai-whisper if installed and enabled."""
    global _WHISPER_BACKEND, _WHISPER_CHECKED
    if ENABLE_WHISPER in {"0", "false", "no", "off"}:
        return None
    if _WHISPER_CHECKED:
        return _WHISPER_BACKEND
    _WHISPER_CHECKED = True

    try:
        from faster_whisper import WhisperModel  # type: ignore

        model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
        _WHISPER_BACKEND = ("faster_whisper", model)
        logger.info("Loaded faster-whisper model '%s'", WHISPER_MODEL)
        return _WHISPER_BACKEND
    except Exception:
        pass

    try:
        import whisper  # type: ignore

        model = whisper.load_model(WHISPER_MODEL)
        _WHISPER_BACKEND = ("openai_whisper", model)
        logger.info("Loaded openai-whisper model '%s'", WHISPER_MODEL)
        return _WHISPER_BACKEND
    except Exception:
        pass

    _WHISPER_BACKEND = None
    return None


def get_whisper_status() -> dict[str, str | bool]:
    """Report whether local Whisper speech-to-text is currently available."""
    if ENABLE_WHISPER in {"0", "false", "no", "off"}:
        return {"available": False, "backend": "disabled"}
    for mod_name, label in [("faster_whisper", "faster-whisper"), ("whisper", "openai-whisper")]:
        try:
            __import__(mod_name)
            return {"available": True, "backend": label, "model": WHISPER_MODEL}
        except Exception:
            continue
    return {"available": False, "backend": "signal_captions"}


def _transcribe_with_whisper(wav_path: Path) -> list[SubtitleCue]:
    backend = _load_whisper_backend()
    if backend is None:
        return []
    kind, model = backend
    cues: list[SubtitleCue] = []
    if kind == "faster_whisper":
        segments, _ = model.transcribe(str(wav_path), vad_filter=True)  # type: ignore[attr-defined]
        for seg in segments:
            text = (seg.text or "").strip()
            if text:
                cues.append(SubtitleCue(start=float(seg.start), end=float(seg.end), text=text))
    elif kind == "openai_whisper":
        result = model.transcribe(str(wav_path), fp16=False)  # type: ignore[attr-defined]
        for seg in result.get("segments", []):
            text = (seg.get("text") or "").strip()
            if text:
                cues.append(SubtitleCue(start=float(seg["start"]), end=float(seg["end"]), text=text))
    return cues


def _format_mmss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def _build_signal_captions(
    candidate: HighlightCandidate,
    timeline: list[TimelinePoint],
    audio_analyzed: bool,
) -> list[SubtitleCue]:
    """Build honest, signal-grounded subtitle captions when no Whisper transcript exists."""
    dur = max(1.0, candidate.duration)

    if candidate.selection_mode != "ai_highlight":
        return [
            SubtitleCue(
                start=0.0,
                end=min(dur, dur * 0.55),
                text=f"Test Slice #{candidate.rank} ({_format_mmss(candidate.start_time)}–{_format_mmss(candidate.end_time)})",
            ),
            SubtitleCue(
                start=min(dur - 0.5, dur * 0.55),
                end=dur,
                text="Evenly spaced sample — not AI ranked",
            ),
        ]

    # Build 2-3 punchy cues tied to what the signal curve actually detected
    s_i = max(0, min(len(timeline) - 1, int(candidate.start_time)))
    e_i = max(s_i + 1, min(len(timeline), int(candidate.end_time + 0.99)))
    seg = timeline[s_i:e_i] if timeline else []

    if seg:
        peak_pt = max(seg, key=lambda p: p.combined)
        peak_rel = max(0.0, min(dur - 0.5, float(peak_pt.second) - candidate.start_time))
    else:
        peak_rel = dur * 0.4

    dom_phrase = {
        "audio_energy": "Loud audio energy surge detected",
        "audio_onset": "Sudden sound spike detected",
        "motion": "High visual motion burst",
        "scene_cut": "Sharp scene transition ahead",
        "combined": "Peak audio & visual action",
    }.get(candidate.dominant_signal, "Highlight peak detected")

    cues: list[SubtitleCue] = [
        SubtitleCue(
            start=0.0,
            end=min(dur, max(2.2, dur * 0.36)),
            text=f"AI Highlight #{candidate.rank} · Score {candidate.score:.0f}/100",
        )
    ]

    mid_start = max(cues[0].end, min(dur - 1.2, peak_rel))
    mid_end = min(dur, max(mid_start + 1.5, dur * 0.72))
    if mid_end > mid_start + 0.3:
        cues.append(SubtitleCue(start=mid_start, end=mid_end, text=dom_phrase))

    if dur - mid_end >= 1.2:
        metrics = []
        if audio_analyzed:
            metrics.append(f"Audio {candidate.audio_score:.0f}")
        metrics.append(f"Motion {candidate.motion_score:.0f}")
        metrics.append(f"Scene {candidate.scene_score:.0f}")
        cues.append(SubtitleCue(start=mid_end, end=dur, text=" · ".join(metrics)))

    return cues


def generate_clip_subtitles(
    video_path: Path,
    candidate: HighlightCandidate,
    timeline: list[TimelinePoint],
    audio_analyzed: bool,
    has_audio: bool,
) -> tuple[list[SubtitleCue], str, str]:
    """Return `(cues, transcript_source, plain_text)` for a single clip.

    `transcript_source` is `"whisper"` only when a real speech model produced text;
    otherwise `"signal_captions"` so the UI never misleads the user.
    """
    if has_audio and audio_analyzed and _load_whisper_backend() is not None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            clip_wav = Path(tmp_dir) / "clip.wav"
            try:
                extract_clip_audio(video_path, candidate.start_time, candidate.duration, clip_wav)
                whisper_cues = _transcribe_with_whisper(clip_wav)
                if whisper_cues:
                    full_text = " ".join(c.text for c in whisper_cues).strip()
                    return whisper_cues, "whisper", full_text
            except Exception as exc:
                logger.warning("Whisper transcription failed for clip %d: %s", candidate.rank, exc)

    fallback_cues = _build_signal_captions(candidate, timeline, audio_analyzed)
    plain = " ".join(c.text for c in fallback_cues).strip()
    return fallback_cues, "signal_captions", plain
