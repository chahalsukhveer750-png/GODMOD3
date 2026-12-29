"""FFmpeg and ffprobe wrapper for metadata probing, audio extraction, and clip rendering."""

from __future__ import annotations

import json
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

from app.config import find_binary


@dataclass(frozen=True)
class VideoMetadata:
    """Core technical metadata extracted via ffprobe."""

    duration: float
    width: int
    height: int
    fps: float
    has_audio: bool
    codec: str
    file_size_bytes: int


def _run_cmd(cmd: list[str], cwd: Path | None = None, timeout: int = 300) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        stderr_tail = (result.stderr or "").strip()[-800:]
        raise RuntimeError(f"FFmpeg command failed ({result.returncode}): {stderr_tail}")
    return result


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str or rate_str in {"0/0", "N/A"}:
        return 30.0
    if "/" in rate_str:
        num_s, den_s = rate_str.split("/", 1)
        try:
            num, den = float(num_s), float(den_s)
            if den > 0:
                return round(num / den, 3)
        except ValueError:
            return 30.0
    try:
        return round(float(rate_str), 3)
    except ValueError:
        return 30.0


def probe_video(video_path: Path) -> VideoMetadata:
    """Inspect a video file with ffprobe and validate it has a decodable video stream."""
    ffprobe = find_binary("ffprobe")
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cmd = [
        ffprobe,
        "-v", "error",
        "-show_format",
        "-show_streams",
        "-of", "json",
        str(video_path),
    ]
    result = _run_cmd(cmd, timeout=30)
    data = json.loads(result.stdout)

    streams = data.get("streams", [])
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise ValueError("Uploaded file does not contain a readable video stream.")

    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    fmt = data.get("format", {})

    duration = float(fmt.get("duration") or video_stream.get("duration") or 0.0)
    if duration <= 0.0:
        raise ValueError("Could not determine a valid duration for the uploaded video.")

    width = int(video_stream.get("width") or 0)
    height = int(video_stream.get("height") or 0)
    if width <= 0 or height <= 0:
        raise ValueError("Video stream has invalid dimensions.")

    fps = _parse_fps(video_stream.get("r_frame_rate") or video_stream.get("avg_frame_rate"))
    codec = str(video_stream.get("codec_name") or "unknown")
    size = int(fmt.get("size") or video_path.stat().st_size)

    return VideoMetadata(
        duration=duration,
        width=width,
        height=height,
        fps=fps,
        has_audio=audio_stream is not None,
        codec=codec,
        file_size_bytes=size,
    )


def extract_audio_wav(video_path: Path, out_wav: Path, sample_rate: int = 16000) -> Path:
    """Extract mono 16-bit PCM WAV audio from video for loudness/Whisper analysis."""
    ffmpeg = find_binary("ffmpeg")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-i", str(video_path),
        "-vn",
        "-ac", "1",
        "-ar", str(sample_rate),
        "-c:a", "pcm_s16le",
        str(out_wav),
    ]
    _run_cmd(cmd, timeout=180)
    return out_wav


def extract_clip_audio(
    video_path: Path,
    start_time: float,
    duration: float,
    out_wav: Path,
    sample_rate: int = 16000,
) -> Path:
    """Extract a clip's mono PCM audio segment for speech transcription."""
    ffmpeg = find_binary("ffmpeg")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-ss", f"{max(0.0, start_time):.3f}",
        "-i", str(video_path),
        "-t", f"{max(0.1, duration):.3f}",
        "-vn",
        "-ac", "1",
        "-ar", str(sample_rate),
        "-c:a", "pcm_s16le",
        str(out_wav),
    ]
    _run_cmd(cmd, timeout=120)
    return out_wav


def target_dimensions(src_width: int, src_height: int, aspect_ratio: str) -> tuple[int, int]:
    """Compute even output pixel dimensions for original or 9:16 vertical exports."""
    if aspect_ratio == "vertical":
        # 720x1280 gives crisp mobile-ready quality and fast encoding everywhere
        return (720, 1280)
    # Keep original aspect ratio, capped at 1280 wide for snappy processing/downloads
    w, h = src_width, src_height
    if w > 1280:
        scale = 1280 / w
        w = 1280
        h = int(round(h * scale))
    if h > 1280:
        scale = 1280 / h
        h = 1280
        w = int(round(w * scale))
    w = max(2, w - (w % 2))
    h = max(2, h - (h % 2))
    return (w, h)


def render_clip(
    source_video: Path,
    output_mp4: Path,
    start_time: float,
    duration: float,
    aspect_ratio: str,
    meta: VideoMetadata,
    ass_path: Path | None = None,
    has_audio: bool = True,
) -> Path:
    """Cut, optionally reframe to 9:16, burn ASS subtitles/title, and export MP4 via FFmpeg."""
    ffmpeg = find_binary("ffmpeg")
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    out_w, out_h = target_dimensions(meta.width, meta.height, aspect_ratio)

    # Escape filename safely when passed inside libass filter; running with cwd=ass_path.parent
    # avoids Windows/POSIX colon escaping bugs on absolute paths.
    use_ass = ass_path is not None and ass_path.is_file()
    ass_name = ass_path.name if use_ass else ""

    if aspect_ratio == "vertical":
        filter_parts = [
            f"[0:v]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{out_h},boxblur=20:5[bg]",
            f"[0:v]scale={out_w}:{out_h}:force_original_aspect_ratio=decrease[fg]",
            "[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1[framed]",
        ]
        if use_ass:
            filter_parts.append(f"[framed]ass={ass_name}[outv]")
            map_v = "[outv]"
        else:
            map_v = "[framed]"
        filter_args = ["-filter_complex", ";".join(filter_parts), "-map", map_v]
    else:
        vf_chain = [f"scale={out_w}:{out_h}:force_original_aspect_ratio=decrease", f"pad={out_w}:{out_h}:(ow-iw)/2:(oh-ih)/2", "setsar=1"]
        if use_ass:
            vf_chain.append(f"ass={ass_name}")
        filter_args = ["-vf", ",".join(vf_chain), "-map", "0:v:0"]

    cmd: list[str] = [
        ffmpeg,
        "-y",
        "-ss", f"{max(0.0, start_time):.3f}",
        "-i", str(source_video.resolve()),
        "-t", f"{max(0.5, duration):.3f}",
        *filter_args,
    ]

    if has_audio:
        cmd.extend(["-map", "0:a:0?", "-c:a", "aac", "-b:a", "128k", "-ac", "2"])
    else:
        cmd.append("-an")

    cmd.extend([
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(output_mp4.resolve()),
    ])

    run_cwd = ass_path.parent.resolve() if use_ass else None
    _run_cmd(cmd, cwd=run_cwd, timeout=300)
    return output_mp4


def extract_thumbnail(video_path: Path, out_jpg: Path, at_seconds: float = 1.0) -> Path:
    """Save a JPEG preview thumbnail from a rendered clip."""
    ffmpeg = find_binary("ffmpeg")
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-ss", f"{max(0.0, at_seconds):.3f}",
        "-i", str(video_path),
        "-frames:v", "1",
        "-q:v", "3",
        str(out_jpg),
    ]
    _run_cmd(cmd, timeout=30)
    return out_jpg


def build_output_zip(job_dir: Path, zip_path: Path | None = None) -> Path:
    """Bundle all clips, subtitles, thumbnails, and manifest.json into a ZIP archive."""
    if zip_path is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
        tmp.close()
        zip_path = Path(tmp.name)

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in sorted(job_dir.iterdir()):
            if item.is_file() and item.suffix.lower() in {".mp4", ".srt", ".jpg", ".json", ".txt"}:
                zf.write(item, arcname=item.name)
    return zip_path
