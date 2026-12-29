"""Multi-modal video analysis engine for detecting interesting highlight moments.

Signals extracted per 1-second bucket:
- Visual motion: mean absolute pixel difference between consecutive downscaled frames (OpenCV)
- Scene cuts: HSV color histogram Bhattacharyya distance between consecutive frames (OpenCV)
- Audio loudness: RMS energy computed from 16 kHz mono PCM WAV extracted via FFmpeg (NumPy)
- Audio onset: positive jump in RMS loudness relative to the preceding second (NumPy)
- Speech timestamps (when Whisper Speech-to-Text succeeds): timestamped segment density
  and hook-word/punctuation excitement score mapped onto the timeline

Always records clearly whether clips came from real signal/AI analysis
(`selection_mode == "ai_highlight"`) or evenly spaced slicing
(`selection_mode == "evenly_spaced_test"`).
"""

from __future__ import annotations

import math
import tempfile
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from app.config import SCORE_WEIGHTS
from app.video_processor import VideoMetadata, extract_audio_wav


@dataclass
class TimelinePoint:
    """Per-second normalized analysis measurements (0..100 scale)."""

    second: int
    audio_energy: float
    audio_onset: float
    motion: float
    scene_cut: float
    speech: float
    combined: float


@dataclass
class HighlightCandidate:
    """A selected clip window along with provenance and signal breakdown."""

    rank: int
    start_time: float
    end_time: float
    duration: float
    peak_time: float
    score: float
    audio_score: float
    motion_score: float
    scene_score: float
    speech_score: float
    z_score: float
    dominant_signal: str
    selection_mode: str  # "ai_highlight" | "evenly_spaced_test"
    selection_label: str  # "AI-Selected Highlight" | "Evenly Spaced Test Clip"
    selection_reason: str


@dataclass
class AnalysisResult:
    """Full video analysis output including curve and selected windows."""

    requested_mode: str  # "auto" | "ai" | "test_even"
    effective_mode: str  # "ai_highlight" | "evenly_spaced_test"
    effective_label: str
    fallback_used: bool
    fallback_reason: str | None
    audio_analyzed: bool
    speech_analyzed: bool
    signal_std: float
    clip_duration: float
    timeline: list[TimelinePoint]
    selected: list[HighlightCandidate]
    evenly_spaced_reference: list[dict[str, float]]

    def to_summary_dict(self) -> dict:
        return {
            "requested_mode": self.requested_mode,
            "effective_mode": self.effective_mode,
            "effective_label": self.effective_label,
            "fallback_used": self.fallback_used,
            "fallback_reason": self.fallback_reason,
            "audio_analyzed": self.audio_analyzed,
            "speech_analyzed": self.speech_analyzed,
            "signal_std": round(self.signal_std, 2),
            "timeline": [asdict(pt) for pt in self.timeline],
            "evenly_spaced_reference": self.evenly_spaced_reference,
        }


def _robust_normalize(arr: np.ndarray) -> np.ndarray:
    """Scale a non-negative signal to [0, 100] while tolerating isolated outliers."""
    if arr.size == 0:
        return arr
    p_low = float(np.percentile(arr, 5))
    p_high = float(np.percentile(arr, 98))
    if p_high - p_low < 1e-6:
        a_min, a_max = float(np.min(arr)), float(np.max(arr))
        if a_max - a_min < 1e-6:
            return np.zeros_like(arr, dtype=np.float32)
        return np.clip(((arr - a_min) / (a_max - a_min)) * 100.0, 0.0, 100.0).astype(np.float32)
    return np.clip(((arr - p_low) / (p_high - p_low)) * 100.0, 0.0, 100.0).astype(np.float32)


def _compute_audio_curve(video_path: Path, n_seconds: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """Extract per-second audio RMS energy and positive onset deltas."""
    zeros = np.zeros(n_seconds, dtype=np.float32)
    with tempfile.TemporaryDirectory() as tmp_dir:
        wav_path = Path(tmp_dir) / "audio.wav"
        try:
            extract_audio_wav(video_path, wav_path, sample_rate=16000)
        except Exception:
            return zeros, zeros.copy(), False

        try:
            with wave.open(str(wav_path), "rb") as wf:
                sr = wf.getframerate()
                frames = wf.readframes(wf.getnframes())
            if not frames or sr <= 0:
                return zeros, zeros.copy(), False
            samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        except Exception:
            return zeros, zeros.copy(), False

    rms_vals = np.zeros(n_seconds, dtype=np.float32)
    for sec in range(n_seconds):
        s_idx = sec * sr
        e_idx = min(samples.size, (sec + 1) * sr)
        if e_idx > s_idx:
            seg = samples[s_idx:e_idx]
            rms_vals[sec] = float(np.sqrt(np.mean(seg * seg) + 1e-12))

    if float(np.max(rms_vals)) < 1e-4:
        return zeros, zeros.copy(), False

    onset_vals = np.zeros(n_seconds, dtype=np.float32)
    if n_seconds > 1:
        diff = np.diff(rms_vals, prepend=rms_vals[0])
        onset_vals = np.maximum(0.0, diff)

    return _robust_normalize(rms_vals), _robust_normalize(onset_vals), True


def _compute_visual_curve(video_path: Path, n_seconds: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample frames via OpenCV to measure visual motion and scene-cut intensity."""
    motion = np.zeros(n_seconds, dtype=np.float32)
    scene_cut = np.zeros(n_seconds, dtype=np.float32)
    counts = np.zeros(n_seconds, dtype=np.float32)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video file: {video_path}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if not math.isfinite(fps) or fps <= 0:
            fps = 30.0
        step_frames = max(1, int(round(fps / 2.0)))

        prev_gray: np.ndarray | None = None
        prev_hist: np.ndarray | None = None
        frame_idx = 0

        while True:
            ret = cap.grab()
            if not ret:
                break
            if frame_idx % step_frames == 0:
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    frame_idx += 1
                    continue

                h, w = frame.shape[:2]
                if w > 320:
                    new_w = 320
                    new_h = max(2, int(round(h * (320.0 / w))))
                    small = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
                else:
                    small = frame

                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
                hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
                cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)

                sec_idx = min(n_seconds - 1, max(0, int(frame_idx / fps)))
                if prev_gray is not None and prev_gray.shape == gray.shape:
                    diff = float(np.mean(cv2.absdiff(gray, prev_gray)))
                    motion[sec_idx] += diff
                    hist_dist = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
                    scene_cut[sec_idx] += hist_dist
                    counts[sec_idx] += 1.0

                prev_gray = gray
                prev_hist = hist
            frame_idx += 1
    finally:
        cap.release()

    nonzero = counts > 0
    motion[nonzero] /= counts[nonzero]
    scene_cut[nonzero] /= counts[nonzero]

    return _robust_normalize(motion), _robust_normalize(scene_cut)


def _compute_speech_curve(full_transcript, n_seconds: int) -> tuple[np.ndarray, bool]:
    """Map Whisper timestamped transcript segments onto a per-second [0, 100] curve."""
    speech = np.zeros(n_seconds, dtype=np.float32)
    if (
        full_transcript is None
        or not getattr(full_transcript, "available", False)
        or not getattr(full_transcript, "segments", None)
    ):
        return speech, False

    for seg in full_transcript.segments:
        s_i = max(0, min(n_seconds - 1, int(math.floor(seg.start))))
        e_i = max(s_i + 1, min(n_seconds, int(math.ceil(seg.end))))
        score = float(getattr(seg, "interest_score", 60.0))
        for sec in range(s_i, e_i):
            overlap_s = max(float(sec), float(seg.start))
            overlap_e = min(float(sec + 1), float(seg.end))
            coverage = max(0.0, min(1.0, overlap_e - overlap_s))
            speech[sec] = max(speech[sec], score * max(0.45, coverage))

    if float(np.max(speech)) <= 1.0:
        return np.zeros(n_seconds, dtype=np.float32), False

    return np.clip(speech, 0.0, 100.0).astype(np.float32), True


def _compute_evenly_spaced_windows(duration: float, clip_count: int, target_duration: float) -> list[tuple[float, float]]:
    """Return evenly spaced clip windows spanning the video (used for test/fallback mode)."""
    if duration <= 0 or clip_count <= 0:
        return []
    clip_len = min(target_duration, max(1.0, duration / clip_count if duration < target_duration * clip_count else target_duration))
    if duration <= clip_len:
        return [(0.0, duration) for _ in range(clip_count)]

    usable = max(0.0, duration - clip_len)
    if clip_count == 1:
        start = usable / 2.0
        return [(round(start, 2), round(start + clip_len, 2))]

    step = usable / (clip_count - 1)
    windows: list[tuple[float, float]] = []
    for i in range(clip_count):
        start = round(min(usable, i * step), 2)
        end = round(min(duration, start + clip_len), 2)
        windows.append((start, end))
    return windows


def _dominant_signal_name(
    audio_e: float,
    audio_o: float,
    motion: float,
    scene: float,
    speech: float,
    audio_available: bool,
    speech_available: bool,
) -> str:
    scores = {
        "motion": motion,
        "scene_cut": scene,
    }
    if audio_available:
        scores["audio_energy"] = audio_e
        scores["audio_onset"] = audio_o
    if speech_available:
        scores["speech"] = speech
    best_name, best_val = max(scores.items(), key=lambda kv: kv[1])
    sorted_vals = sorted(scores.values(), reverse=True)
    if len(sorted_vals) >= 2 and abs(sorted_vals[0] - sorted_vals[1]) < 8.0 and best_val > 50.0:
        return "combined"
    return best_name


def _format_reason(
    dominant: str,
    audio_e: float,
    motion: float,
    scene: float,
    speech: float,
    z_score: float,
    combined: float,
    audio_available: bool,
    speech_available: bool,
) -> str:
    parts: list[str] = []
    if dominant == "speech" and speech_available:
        parts.append(f"Whisper speech highlight ({speech:.0f}/100)")
    elif dominant in {"audio_energy", "audio_onset"} and audio_available:
        parts.append(f"Audio peak ({audio_e:.0f}/100)")
    elif dominant == "motion":
        parts.append(f"Motion burst ({motion:.0f}/100)")
    elif dominant == "scene_cut":
        parts.append(f"Strong scene shift ({scene:.0f}/100)")
    else:
        parts.append(f"Multi-signal peak ({combined:.0f}/100)")

    extras: list[str] = []
    if speech_available and dominant != "speech" and speech >= 45:
        extras.append(f"speech {speech:.0f}")
    if audio_available and dominant not in {"audio_energy", "audio_onset"} and audio_e >= 50:
        extras.append(f"audio {audio_e:.0f}")
    if dominant != "motion" and motion >= 45:
        extras.append(f"motion {motion:.0f}")
    if dominant != "scene_cut" and scene >= 45:
        extras.append(f"scene {scene:.0f}")
    if z_score >= 0.4:
        extras.append(f"+{z_score:.1f}σ above average")

    if extras:
        parts.append(" · ".join(extras))
    return " — ".join(parts)


def analyze_video(
    video_path: Path,
    meta: VideoMetadata,
    clip_count: int = 5,
    target_duration: float = 10.0,
    mode: str = "auto",
    full_transcript=None,
) -> AnalysisResult:
    """Analyze a video and select `clip_count` highlights (or evenly spaced test clips)."""
    if mode not in {"auto", "ai", "test_even"}:
        raise ValueError(f"Unsupported mode '{mode}'. Choose 'auto', 'ai', or 'test_even'.")

    duration = meta.duration
    n_seconds = max(1, int(math.ceil(duration)))

    max_non_overlap = max(2.0, duration / max(1, clip_count))
    if duration >= target_duration * clip_count:
        clip_len = float(target_duration)
    elif duration >= 10.0:
        clip_len = round(min(float(target_duration), max_non_overlap), 2)
    else:
        clip_len = round(max(1.5, min(float(target_duration), duration * 0.6)), 2)

    even_windows = _compute_evenly_spaced_windows(duration, clip_count, clip_len)
    even_ref = [{"start_time": s, "end_time": e} for s, e in even_windows]

    motion_curve, scene_curve = _compute_visual_curve(video_path, n_seconds)
    audio_curve, onset_curve, audio_ok = (
        _compute_audio_curve(video_path, n_seconds)
        if meta.has_audio
        else (np.zeros(n_seconds, dtype=np.float32), np.zeros(n_seconds, dtype=np.float32), False)
    )
    speech_curve, speech_ok = _compute_speech_curve(full_transcript, n_seconds)

    # Dynamically renormalize weights over the signals actually available
    active_weights: dict[str, tuple[float, np.ndarray]] = {
        "motion": (SCORE_WEIGHTS["motion"], motion_curve),
        "scene_cut": (SCORE_WEIGHTS["scene_cut"], scene_curve),
    }
    if audio_ok:
        active_weights["audio_energy"] = (SCORE_WEIGHTS["audio_energy"], audio_curve)
        active_weights["audio_onset"] = (SCORE_WEIGHTS["audio_onset"], onset_curve)
    if speech_ok:
        active_weights["speech_score"] = (SCORE_WEIGHTS["speech_score"], speech_curve)

    total_w = sum(w for w, _ in active_weights.values())
    combined = np.zeros(n_seconds, dtype=np.float32)
    for w, curve in active_weights.values():
        combined += curve * (w / total_w)

    if n_seconds >= 3:
        kernel = np.array([0.2, 0.6, 0.2], dtype=np.float32)
        smoothed = np.convolve(combined, kernel, mode="same")
    else:
        smoothed = combined.copy()

    signal_mean = float(np.mean(smoothed))
    signal_std = float(np.std(smoothed))

    timeline = [
        TimelinePoint(
            second=i,
            audio_energy=round(float(audio_curve[i]), 1),
            audio_onset=round(float(onset_curve[i]), 1),
            motion=round(float(motion_curve[i]), 1),
            scene_cut=round(float(scene_curve[i]), 1),
            speech=round(float(speech_curve[i]), 1),
            combined=round(float(smoothed[i]), 1),
        )
        for i in range(n_seconds)
    ]

    def _build_even_result(fallback_used: bool, fallback_reason: str | None) -> AnalysisResult:
        selected_even: list[HighlightCandidate] = []
        for idx, (s, e) in enumerate(even_windows, start=1):
            s_i = min(n_seconds - 1, max(0, int(s)))
            e_i = min(n_seconds, max(s_i + 1, int(math.ceil(e))))
            seg_len = round(e - s, 2)
            a_sc = float(np.mean(audio_curve[s_i:e_i])) if audio_ok else 0.0
            m_sc = float(np.mean(motion_curve[s_i:e_i]))
            sc_sc = float(np.mean(scene_curve[s_i:e_i]))
            sp_sc = float(np.mean(speech_curve[s_i:e_i])) if speech_ok else 0.0
            comb_sc = float(np.mean(smoothed[s_i:e_i]))
            reason = (
                f"Fallback evenly spaced slice — {fallback_reason}"
                if fallback_used and fallback_reason
                else "Manual evenly spaced test slice (uniform interval, no AI highlight ranking)"
            )
            selected_even.append(
                HighlightCandidate(
                    rank=idx,
                    start_time=s,
                    end_time=e,
                    duration=seg_len,
                    peak_time=round(s + seg_len / 2.0, 2),
                    score=round(comb_sc, 1),
                    audio_score=round(a_sc, 1),
                    motion_score=round(m_sc, 1),
                    scene_score=round(sc_sc, 1),
                    speech_score=round(sp_sc, 1),
                    z_score=round((comb_sc - signal_mean) / max(signal_std, 1.0), 2),
                    dominant_signal="even_slice",
                    selection_mode="evenly_spaced_test",
                    selection_label="Evenly Spaced Test Clip",
                    selection_reason=reason,
                )
            )
        return AnalysisResult(
            requested_mode=mode,
            effective_mode="evenly_spaced_test",
            effective_label="Evenly Spaced Test Clips",
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
            audio_analyzed=audio_ok,
            speech_analyzed=speech_ok,
            signal_std=signal_std,
            clip_duration=clip_len,
            timeline=timeline,
            selected=selected_even,
            evenly_spaced_reference=even_ref,
        )

    if mode == "test_even":
        return _build_even_result(fallback_used=False, fallback_reason=None)

    low_variance = signal_std < 1.5
    if low_variance:
        reason = "Video has almost no measurable speech, audio, or visual variation (static/flat signal)"
        if mode == "ai":
            raise ValueError(
                f"AI highlight detection refused to fake peaks: {reason}. "
                "Try a video with more speech/action/sound or switch to 'Evenly Spaced Test Clips'."
            )
        return _build_even_result(fallback_used=True, fallback_reason=reason)

    max_start = max(0.0, duration - clip_len)
    if max_start <= 0.5:
        reason = f"Video ({duration:.1f}s) is too short to rank distinct segments"
        if mode == "ai":
            raise ValueError(f"AI highlight detection needs a longer video: {reason}.")
        return _build_even_result(fallback_used=True, fallback_reason=reason)

    window_scores: list[tuple[float, float, float]] = []
    step_s = 1.0 if duration >= 15.0 else 0.5
    cur = 0.0
    while cur <= max_start + 1e-6:
        s = min(max_start, cur)
        e = min(duration, s + clip_len)
        s_i = min(n_seconds - 1, max(0, int(math.floor(s))))
        e_i = min(n_seconds, max(s_i + 1, int(math.ceil(e))))
        seg = smoothed[s_i:e_i]
        w_score = float(0.60 * np.max(seg) + 0.40 * np.mean(seg))
        peak_offset = int(np.argmax(seg))
        peak_sec = min(duration, s + peak_offset + 0.5)
        window_scores.append((w_score, round(s, 2), round(peak_sec, 2)))
        cur += step_s

    window_scores.sort(key=lambda item: item[0], reverse=True)
    chosen: list[tuple[float, float, float, float]] = []
    min_gap = max(0.0, min(clip_len * 0.95, max(0.5, (duration - clip_len) / max(1, clip_count) * 0.85)))

    for w_score, s, peak in window_scores:
        if len(chosen) >= clip_count:
            break
        e = round(min(duration, s + clip_len), 2)
        overlaps = any(not (e <= cs + 0.05 or s >= ce - 0.05) for _, cs, ce, _ in chosen)
        too_close = any(abs(s - cs) < min_gap for _, cs, _, _ in chosen)
        if not overlaps and not too_close:
            chosen.append((w_score, s, e, peak))

    if len(chosen) < clip_count:
        for w_score, s, peak in window_scores:
            if len(chosen) >= clip_count:
                break
            e = round(min(duration, s + clip_len), 2)
            overlaps = any(not (e <= cs + 0.05 or s >= ce - 0.05) for _, cs, ce, _ in chosen)
            if not overlaps:
                chosen.append((w_score, s, e, peak))

    if len(chosen) < clip_count:
        for s, e in even_windows:
            if len(chosen) >= clip_count:
                break
            if all(abs(s - cs) >= 0.4 for _, cs, _, _ in chosen):
                s_i = min(n_seconds - 1, max(0, int(s)))
                e_i = min(n_seconds, max(s_i + 1, int(math.ceil(e))))
                seg = smoothed[s_i:e_i]
                chosen.append((float(np.mean(seg)), s, e, round(s + (e - s) / 2.0, 2)))

    chosen.sort(key=lambda item: item[0], reverse=True)

    selected: list[HighlightCandidate] = []
    for idx, (w_score, s, e, peak) in enumerate(chosen, start=1):
        s_i = min(n_seconds - 1, max(0, int(math.floor(s))))
        e_i = min(n_seconds, max(s_i + 1, int(math.ceil(e))))
        a_sc = float(np.max(audio_curve[s_i:e_i])) if audio_ok else 0.0
        o_sc = float(np.max(onset_curve[s_i:e_i])) if audio_ok else 0.0
        m_sc = float(np.max(motion_curve[s_i:e_i]))
        sc_sc = float(np.max(scene_curve[s_i:e_i]))
        sp_sc = float(np.max(speech_curve[s_i:e_i])) if speech_ok else 0.0
        dom = _dominant_signal_name(a_sc, o_sc, m_sc, sc_sc, sp_sc, audio_ok, speech_ok)
        z = (w_score - signal_mean) / max(signal_std, 1.0)
        reason = _format_reason(dom, a_sc, m_sc, sc_sc, sp_sc, z, w_score, audio_ok, speech_ok)

        selected.append(
            HighlightCandidate(
                rank=idx,
                start_time=s,
                end_time=e,
                duration=round(e - s, 2),
                peak_time=peak,
                score=round(min(100.0, max(0.0, w_score)), 1),
                audio_score=round(a_sc, 1),
                motion_score=round(m_sc, 1),
                scene_score=round(sc_sc, 1),
                speech_score=round(sp_sc, 1),
                z_score=round(z, 2),
                dominant_signal=dom,
                selection_mode="ai_highlight",
                selection_label="AI-Selected Highlight",
                selection_reason=reason,
            )
        )

    return AnalysisResult(
        requested_mode=mode,
        effective_mode="ai_highlight",
        effective_label="AI-Selected Highlights",
        fallback_used=False,
        fallback_reason=None,
        audio_analyzed=audio_ok,
        speech_analyzed=speech_ok,
        signal_std=signal_std,
        clip_duration=clip_len,
        timeline=timeline,
        selected=selected,
        evenly_spaced_reference=even_ref,
    )
