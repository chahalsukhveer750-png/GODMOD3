"""Whisper Speech-to-Text transcription with timestamped segments and graceful fallback.

Uses `faster-whisper` as the primary backend (passing FFmpeg-decoded 16 kHz mono PCM
NumPy arrays directly to avoid PyAV version incompatibilities), with optional fallback
to `openai-whisper` if installed. Never crashes the pipeline or falsely claims Whisper
succeeded when installation, model download, or transcription fails.
"""

from __future__ import annotations

import logging
import re
import tempfile
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from app.config import ENABLE_WHISPER, WHISPER_MODEL
from app.subtitles import SubtitleCue
from app.video_processor import extract_audio_wav

logger = logging.getLogger(__name__)

WHISPER_FEATURE_LABEL = "Whisper Speech-to-Text"
SIGNAL_CAPTION_LABEL = "Signal-Based Captions (No Speech Transcript)"

# Words/punctuation patterns that often signal compelling spoken moments
_EXCITEMENT_WORDS = {
    "amazing", "awesome", "best", "biggest", "breakthrough", "crazy", "critical",
    "discover", "epic", "finally", "first", "forget", "game", "changer", "huge",
    "important", "incredible", "insane", "key", "lesson", "mistake", "never",
    "now", "problem", "proof", "reason", "remember", "result", "reveal", "secret",
    "shocking", "solution", "stop", "story", "surprising", "tip", "top", "trick",
    "truth", "unbelievable", "warning", "watch", "why", "win", "winner", "wow",
}

_WHISPER_BACKEND: tuple[str, object] | None = None
_WHISPER_CHECKED = False
_WHISPER_LOAD_ERROR: str | None = None
_LAST_TRANSCRIPTION_OK = False


@dataclass(frozen=True)
class TranscriptSegment:
    """A single timestamped speech segment returned by Whisper."""

    start: float
    end: float
    text: str
    words_per_sec: float = 0.0
    interest_score: float = 0.0


@dataclass
class FullTranscript:
    """Complete timestamped transcription result for a video."""

    available: bool
    source: str  # "whisper" | "none" | "disabled" | "unavailable" | "error"
    label: str
    backend: str | None
    model_name: str | None
    language: str | None
    language_probability: float
    segments: list[TranscriptSegment]
    error: str | None = None

    @property
    def full_text(self) -> str:
        return " ".join(seg.text for seg in self.segments).strip()

    def to_dict(self) -> dict:
        return {
            "available": self.available,
            "source": self.source,
            "label": self.label,
            "backend": self.backend,
            "model_name": self.model_name,
            "language": self.language,
            "language_probability": round(self.language_probability, 3),
            "segment_count": len(self.segments),
            "error": self.error,
            "full_text": self.full_text,
            "segments": [asdict(seg) for seg in self.segments],
        }


def _score_segment(text: str, duration: float) -> tuple[float, float]:
    """Compute speech rate (words/sec) and a simple excitement/hook score (0..100)."""
    clean = text.strip()
    words = re.findall(r"[A-Za-z0-9']+", clean)
    wps = len(words) / max(0.35, duration)
    lower_words = {w.lower() for w in words}
    hits = len(lower_words & _EXCITEMENT_WORDS)

    # Base presence score for any clear spoken phrase, scaled by pacing + cues
    score = 45.0
    score += min(25.0, max(0.0, (wps - 1.2) * 14.0))
    score += min(20.0, hits * 8.0)
    if "?" in clean:
        score += 7.0
    if "!" in clean:
        score += 8.0
    return round(wps, 2), round(min(100.0, score), 1)


def _load_wav_float32(wav_path: Path) -> np.ndarray:
    """Read a mono 16-bit PCM WAV file into a float32 NumPy array in [-1, 1]."""
    with wave.open(str(wav_path), "rb") as wf:
        if wf.getnchannels() != 1:
            raise ValueError(f"Expected mono WAV, got {wf.getnchannels()} channels.")
        raw = wf.readframes(wf.getnframes())
    if not raw:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def reset_whisper_cache() -> None:
    """Reset cached Whisper model state (useful for tests)."""
    global _WHISPER_BACKEND, _WHISPER_CHECKED, _WHISPER_LOAD_ERROR
    _WHISPER_BACKEND = None
    _WHISPER_CHECKED = False
    _WHISPER_LOAD_ERROR = None


def _load_whisper_backend() -> tuple[str, object] | None:
    """Lazily initialize faster-whisper (or openai-whisper fallback)."""
    global _WHISPER_BACKEND, _WHISPER_CHECKED, _WHISPER_LOAD_ERROR
    if ENABLE_WHISPER in {"0", "false", "no", "off"}:
        _WHISPER_LOAD_ERROR = "Whisper is disabled via AICLIP_ENABLE_WHISPER."
        return None
    if _WHISPER_CHECKED:
        return _WHISPER_BACKEND
    _WHISPER_CHECKED = True

    errors: list[str] = []

    try:
        from faster_whisper import WhisperModel  # type: ignore

        model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
        _WHISPER_BACKEND = ("faster-whisper", model)
        _WHISPER_LOAD_ERROR = None
        logger.info("Loaded faster-whisper model '%s'", WHISPER_MODEL)
        return _WHISPER_BACKEND
    except ImportError as exc:
        errors.append(f"faster-whisper not installed ({exc})")
    except Exception as exc:
        errors.append(f"faster-whisper failed to initialize ({exc})")

    try:
        import whisper  # type: ignore

        model = whisper.load_model(WHISPER_MODEL)
        _WHISPER_BACKEND = ("openai-whisper", model)
        _WHISPER_LOAD_ERROR = None
        logger.info("Loaded openai-whisper model '%s'", WHISPER_MODEL)
        return _WHISPER_BACKEND
    except ImportError:
        pass
    except Exception as exc:
        errors.append(f"openai-whisper failed to initialize ({exc})")

    _WHISPER_LOAD_ERROR = "; ".join(errors) if errors else "No Whisper package installed."
    _WHISPER_BACKEND = None
    return None


def get_whisper_status() -> dict[str, str | bool | None]:
    """Report Whisper availability honestly without claiming success before a run."""
    if ENABLE_WHISPER in {"0", "false", "no", "off"}:
        return {
            "available": False,
            "installed": False,
            "verified": False,
            "backend": "disabled",
            "label": "Whisper Disabled",
            "model": WHISPER_MODEL,
            "error": "Disabled via AICLIP_ENABLE_WHISPER",
        }

    for mod_name, label in [("faster_whisper", "faster-whisper"), ("whisper", "openai-whisper")]:
        try:
            __import__(mod_name)
            return {
                "available": True,
                "installed": True,
                "verified": _LAST_TRANSCRIPTION_OK,
                "backend": label,
                "label": WHISPER_FEATURE_LABEL,
                "model": WHISPER_MODEL,
                "error": _WHISPER_LOAD_ERROR,
            }
        except Exception:
            continue

    return {
        "available": False,
        "installed": False,
        "verified": False,
        "backend": "none",
        "label": SIGNAL_CAPTION_LABEL,
        "model": WHISPER_MODEL,
        "error": _WHISPER_LOAD_ERROR or "Install faster-whisper (`pip install faster-whisper`).",
    }


def transcribe_video(
    video_path: Path,
    has_audio: bool,
    enabled: bool = True,
) -> FullTranscript:
    """Transcribe an entire video once into timestamped segments using Whisper."""
    global _LAST_TRANSCRIPTION_OK

    if not enabled:
        return FullTranscript(
            available=False,
            source="disabled",
            label=SIGNAL_CAPTION_LABEL,
            backend=None,
            model_name=None,
            language=None,
            language_probability=0.0,
            segments=[],
            error="Whisper transcription turned off for this run.",
        )

    if not has_audio:
        return FullTranscript(
            available=False,
            source="none",
            label=SIGNAL_CAPTION_LABEL,
            backend=None,
            model_name=None,
            language=None,
            language_probability=0.0,
            segments=[],
            error="Video has no audio track to transcribe.",
        )

    backend_info = _load_whisper_backend()
    if backend_info is None:
        return FullTranscript(
            available=False,
            source="unavailable",
            label=SIGNAL_CAPTION_LABEL,
            backend=None,
            model_name=WHISPER_MODEL,
            language=None,
            language_probability=0.0,
            segments=[],
            error=_WHISPER_LOAD_ERROR or "Whisper backend is not installed.",
        )

    backend_name, model = backend_info
    with tempfile.TemporaryDirectory() as tmp_dir:
        wav_path = Path(tmp_dir) / "full_audio.wav"
        try:
            extract_audio_wav(video_path, wav_path, sample_rate=16000)
            audio_array = _load_wav_float32(wav_path)
        except Exception as exc:
            logger.warning("Audio extraction failed before Whisper transcription: %s", exc)
            return FullTranscript(
                available=False,
                source="error",
                label=SIGNAL_CAPTION_LABEL,
                backend=backend_name,
                model_name=WHISPER_MODEL,
                language=None,
                language_probability=0.0,
                segments=[],
                error=f"Audio extraction failed: {exc}",
            )

        if audio_array.size < 1600 or float(np.max(np.abs(audio_array))) < 1e-4:
            return FullTranscript(
                available=False,
                source="none",
                label=SIGNAL_CAPTION_LABEL,
                backend=backend_name,
                model_name=WHISPER_MODEL,
                language=None,
                language_probability=0.0,
                segments=[],
                error="Audio track is silent; no speech detected.",
            )

        try:
            segments: list[TranscriptSegment] = []
            language: str | None = None
            lang_prob = 0.0

            if backend_name == "faster-whisper":
                raw_segments, info = model.transcribe(  # type: ignore[attr-defined]
                    audio_array,
                    vad_filter=True,
                    beam_size=3,
                )
                language = getattr(info, "language", None)
                lang_prob = float(getattr(info, "language_probability", 0.0) or 0.0)
                for seg in raw_segments:
                    text = (seg.text or "").strip()
                    if not text:
                        continue
                    s_t = round(max(0.0, float(seg.start)), 2)
                    e_t = round(max(s_t + 0.1, float(seg.end)), 2)
                    wps, score = _score_segment(text, e_t - s_t)
                    segments.append(
                        TranscriptSegment(
                            start=s_t,
                            end=e_t,
                            text=text,
                            words_per_sec=wps,
                            interest_score=score,
                        )
                    )
            else:
                result = model.transcribe(audio_array, fp16=False)  # type: ignore[attr-defined]
                language = result.get("language")
                lang_prob = 1.0 if language else 0.0
                for seg in result.get("segments", []):
                    text = (seg.get("text") or "").strip()
                    if not text:
                        continue
                    s_t = round(max(0.0, float(seg["start"])), 2)
                    e_t = round(max(s_t + 0.1, float(seg["end"])), 2)
                    wps, score = _score_segment(text, e_t - s_t)
                    segments.append(
                        TranscriptSegment(
                            start=s_t,
                            end=e_t,
                            text=text,
                            words_per_sec=wps,
                            interest_score=score,
                        )
                    )

            if not segments:
                return FullTranscript(
                    available=False,
                    source="none",
                    label=SIGNAL_CAPTION_LABEL,
                    backend=backend_name,
                    model_name=WHISPER_MODEL,
                    language=language,
                    language_probability=lang_prob,
                    segments=[],
                    error="No spoken dialogue detected in the audio track.",
                )

            _LAST_TRANSCRIPTION_OK = True
            return FullTranscript(
                available=True,
                source="whisper",
                label=WHISPER_FEATURE_LABEL,
                backend=backend_name,
                model_name=WHISPER_MODEL,
                language=language,
                language_probability=lang_prob,
                segments=segments,
                error=None,
            )
        except Exception as exc:
            logger.exception("Whisper transcription failed")
            return FullTranscript(
                available=False,
                source="error",
                label=SIGNAL_CAPTION_LABEL,
                backend=backend_name,
                model_name=WHISPER_MODEL,
                language=None,
                language_probability=0.0,
                segments=[],
                error=f"Transcription failed: {exc}",
            )


def _format_mmss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def write_transcript_txt(transcript: FullTranscript, path: Path) -> Path:
    """Save a readable timestamped plain-text transcript."""
    lines = [
        f"Source : {transcript.label}",
        f"Model  : {transcript.backend or 'none'} ({transcript.model_name or 'n/a'})",
    ]
    if transcript.language:
        lines.append(f"Language: {transcript.language} ({transcript.language_probability * 100:.0f}%)")
    lines.append("")
    for seg in transcript.segments:
        lines.append(f"[{_format_mmss(seg.start)} -> {_format_mmss(seg.end)}] {seg.text}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def slice_transcript_for_clip(
    transcript: FullTranscript | None,
    start_time: float,
    end_time: float,
) -> list[SubtitleCue]:
    """Extract timestamp-aligned Whisper cues overlapping `[start_time, end_time]`."""
    if transcript is None or not transcript.available or not transcript.segments:
        return []
    clip_dur = max(0.1, end_time - start_time)
    cues: list[SubtitleCue] = []
    for seg in transcript.segments:
        if seg.end <= start_time or seg.start >= end_time:
            continue
        rel_start = max(0.0, seg.start - start_time)
        rel_end = min(clip_dur, seg.end - start_time)
        if rel_end - rel_start >= 0.15:
            cues.append(SubtitleCue(start=rel_start, end=rel_end, text=seg.text))
    return cues


def _build_signal_captions(
    candidate,
    timeline: list,
    audio_analyzed: bool,
) -> list[SubtitleCue]:
    """Build honest, signal-grounded subtitle captions when no Whisper speech exists."""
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
        "speech": "Key spoken moment detected",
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
    candidate,
    timeline: list,
    audio_analyzed: bool,
    full_transcript: FullTranscript | None = None,
) -> tuple[list[SubtitleCue], str, str, str]:
    """Return `(cues, transcript_source, transcript_label, plain_text)` for a clip."""
    whisper_cues = slice_transcript_for_clip(
        full_transcript, candidate.start_time, candidate.end_time
    )
    if whisper_cues:
        plain = " ".join(c.text for c in whisper_cues).strip()
        return whisper_cues, "whisper", WHISPER_FEATURE_LABEL, plain

    fallback_cues = _build_signal_captions(candidate, timeline, audio_analyzed)
    plain = " ".join(c.text for c in fallback_cues).strip()
    return fallback_cues, "signal_captions", SIGNAL_CAPTION_LABEL, plain
