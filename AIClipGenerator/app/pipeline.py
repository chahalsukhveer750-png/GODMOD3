"""End-to-end highlight clip generation pipeline with Whisper Speech-to-Text."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from app.analyzer import analyze_video
from app.config import DEFAULT_CLIP_COUNT, DEFAULT_CLIP_DURATION, OUTPUT_DIR
from app.subtitles import write_ass, write_srt
from app.title_generator import generate_title
from app.transcriber import (
    WHISPER_FEATURE_LABEL,
    generate_clip_subtitles,
    transcribe_video,
    write_transcript_txt,
)
from app.video_processor import (
    extract_thumbnail,
    probe_video,
    render_clip,
    target_dimensions,
)

ProgressCallback = Callable[[int, str], None]


def _slugify(value: str, max_len: int = 36) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return (slug[:max_len] or "clip").rstrip("_")


def create_job_id() -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{ts}_{uuid.uuid4().hex[:8]}"


def run_pipeline(
    source_video: Path,
    original_filename: str | None = None,
    job_id: str | None = None,
    output_root: Path | None = None,
    clip_count: int = DEFAULT_CLIP_COUNT,
    clip_duration: float = DEFAULT_CLIP_DURATION,
    mode: str = "auto",
    aspect_ratio: str = "original",
    burn_subtitles: bool = True,
    burn_titles: bool = True,
    enable_whisper: bool = True,
    progress_cb: ProgressCallback | None = None,
) -> dict:
    """Process an uploaded MP4 into highlight clips, timestamped transcripts, subtitles, and manifest.json."""

    def report(pct: int, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, msg)

    if aspect_ratio not in {"original", "vertical"}:
        raise ValueError("aspect_ratio must be 'original' or 'vertical'.")

    job_id = job_id or create_job_id()
    out_root = output_root or OUTPUT_DIR
    job_dir = out_root / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    report(6, "Inspecting video metadata with FFprobe…")
    meta = probe_video(source_video)

    report(14, f"Transcribing speech with {WHISPER_FEATURE_LABEL}…" if enable_whisper else "Skipping speech transcription…")
    full_transcript = transcribe_video(
        video_path=source_video,
        has_audio=meta.has_audio,
        enabled=enable_whisper,
    )

    transcript_json_url: str | None = None
    transcript_txt_url: str | None = None
    if full_transcript.available and full_transcript.segments:
        t_json = job_dir / "transcript.json"
        t_txt = job_dir / "transcript.txt"
        t_json.write_text(json.dumps(full_transcript.to_dict(), indent=2), encoding="utf-8")
        write_transcript_txt(full_transcript, t_txt)
        transcript_json_url = f"/api/jobs/{job_id}/files/{t_json.name}"
        transcript_txt_url = f"/api/jobs/{job_id}/files/{t_txt.name}"

    report(30, "Analyzing visual motion, scene cuts, audio energy, and transcript timestamps…")
    analysis = analyze_video(
        video_path=source_video,
        meta=meta,
        clip_count=clip_count,
        target_duration=clip_duration,
        mode=mode,
        full_transcript=full_transcript,
    )

    out_w, out_h = target_dimensions(meta.width, meta.height, aspect_ratio)
    used_titles: set[str] = set()
    clips_manifest: list[dict] = []

    total = len(analysis.selected)
    for idx, cand in enumerate(analysis.selected, start=1):
        pct_base = 40 + int(((idx - 1) / max(1, total)) * 54)
        report(pct_base, f"Generating clip {idx} of {total} ({cand.selection_label})…")

        cues, transcript_source, transcript_label, plain_text = generate_clip_subtitles(
            candidate=cand,
            timeline=analysis.timeline,
            audio_analyzed=analysis.audio_analyzed,
            full_transcript=full_transcript,
        )

        title = generate_title(
            rank=cand.rank,
            selection_mode=cand.selection_mode,
            dominant_signal=cand.dominant_signal,
            transcript_text=plain_text,
            transcript_source=transcript_source,
            used_titles=used_titles,
        )

        prefix = "ai_clip" if cand.selection_mode == "ai_highlight" else "test_even_clip"
        stem = f"{prefix}_{cand.rank:02d}_{_slugify(title)}"
        mp4_path = job_dir / f"{stem}.mp4"
        srt_path = job_dir / f"{stem}.srt"
        ass_path = job_dir / f"{stem}.ass"
        thumb_path = job_dir / f"{stem}.jpg"

        write_srt(cues, cand.duration, srt_path)

        render_ass_path: Path | None = None
        if burn_subtitles or burn_titles:
            is_test = cand.selection_mode != "ai_highlight"
            badge_text = "TEST SLICE · EVENLY SPACED" if is_test else f"AI PICK #{cand.rank} · {cand.score:.0f}/100"
            write_ass(
                cues=cues if burn_subtitles else [],
                clip_duration=cand.duration,
                path=ass_path,
                video_width=out_w,
                video_height=out_h,
                title=title if burn_titles else None,
                badge_text=badge_text if burn_titles else None,
                is_test_clip=is_test,
            )
            render_ass_path = ass_path

        render_clip(
            source_video=source_video,
            output_mp4=mp4_path,
            start_time=cand.start_time,
            duration=cand.duration,
            aspect_ratio=aspect_ratio,
            meta=meta,
            ass_path=render_ass_path,
            has_audio=meta.has_audio,
        )

        if ass_path.is_file():
            ass_path.unlink()

        peak_offset = cand.peak_time - cand.start_time
        thumb_time = min(max(0.2, peak_offset), max(0.2, cand.duration - 0.2))
        extract_thumbnail(mp4_path, thumb_path, at_seconds=thumb_time)

        clips_manifest.append({
            "rank": cand.rank,
            "title": title,
            "filename": mp4_path.name,
            "subtitle_file": srt_path.name,
            "thumbnail_file": thumb_path.name,
            "url": f"/api/jobs/{job_id}/files/{mp4_path.name}",
            "subtitle_url": f"/api/jobs/{job_id}/files/{srt_path.name}",
            "thumbnail_url": f"/api/jobs/{job_id}/files/{thumb_path.name}",
            "start_time": cand.start_time,
            "end_time": cand.end_time,
            "duration": cand.duration,
            "peak_time": cand.peak_time,
            "score": cand.score,
            "audio_score": cand.audio_score,
            "motion_score": cand.motion_score,
            "scene_score": cand.scene_score,
            "speech_score": cand.speech_score,
            "z_score": cand.z_score,
            "dominant_signal": cand.dominant_signal,
            "selection_mode": cand.selection_mode,
            "selection_label": cand.selection_label,
            "selection_reason": cand.selection_reason,
            "transcript_source": transcript_source,
            "transcript_label": transcript_label,
            "captions": [
                {"start": round(c.start, 2), "end": round(c.end, 2), "text": c.text}
                for c in cues
            ],
            "file_size_bytes": mp4_path.stat().st_size,
        })

    report(96, "Saving output manifest…")
    transcript_payload = full_transcript.to_dict()
    transcript_payload["transcript_url"] = transcript_json_url
    transcript_payload["transcript_txt_url"] = transcript_txt_url

    manifest = {
        "job_id": job_id,
        "status": "completed",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_filename": original_filename or source_video.name,
        "output_dir": str(job_dir.resolve()),
        "settings": {
            "clip_count": clip_count,
            "target_duration": clip_duration,
            "requested_mode": mode,
            "aspect_ratio": aspect_ratio,
            "burn_subtitles": burn_subtitles,
            "burn_titles": burn_titles,
            "enable_whisper": enable_whisper,
        },
        "source_video": {
            "duration": round(meta.duration, 2),
            "width": meta.width,
            "height": meta.height,
            "fps": meta.fps,
            "has_audio": meta.has_audio,
            "codec": meta.codec,
            "file_size_bytes": meta.file_size_bytes,
        },
        "transcript": transcript_payload,
        "analysis": analysis.to_summary_dict(),
        "clips": clips_manifest,
        "zip_url": f"/api/jobs/{job_id}/download-all",
    }

    manifest_path = job_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    display_dir = (
        f"output/{job_id}/"
        if out_root.resolve() == OUTPUT_DIR.resolve()
        else str(job_dir.resolve())
    )
    report(100, f"Done! Saved {len(clips_manifest)} clips to {display_dir}")
    return manifest
