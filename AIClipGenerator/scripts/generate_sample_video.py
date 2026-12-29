"""Generate a realistic synthetic MP4 video with distinct calm vs high-energy segments.

Useful for testing AIClipGenerator locally without hunting for a large sample MP4.
The generated video contains 5 clearly placed high-energy bursts (bright motion +
color shifts + loud audio) surrounded by calm, quiet background segments.
"""

from __future__ import annotations

import argparse
import math
import subprocess
import tempfile
import wave
from pathlib import Path

import cv2
import numpy as np


def generate_sample_mp4(
    output_path: Path,
    duration_sec: int = 60,
    width: int = 640,
    height: int = 360,
    fps: int = 20,
    peak_starts: list[tuple[int, int]] | None = None,
) -> Path:
    """Create an H.264/AAC MP4 with calm baseline and distinct audio+visual peaks."""
    if peak_starts is None:
        # Deliberately asymmetric bursts so AI picks differ visibly from evenly spaced slices!
        peak_starts = [(4, 8), (15, 19), (24, 28), (41, 45), (52, 56)]

    def is_peak(t: float) -> bool:
        return any(s <= t < e for s, e in peak_starts)

    sr = 16000
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        raw_video = tmp / "raw.mp4"
        raw_audio = tmp / "raw.wav"

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(raw_video), fourcc, float(fps), (width, height))
        if not writer.isOpened():
            raise RuntimeError("OpenCV VideoWriter failed to open.")

        total_frames = duration_sec * fps
        rng = np.random.default_rng(42)

        for i in range(total_frames):
            t = i / fps
            if is_peak(t):
                # High motion + distinct scene color palette shifts during highlight bursts
                palette = [
                    (32, 110, 210),
                    (195, 70, 35),
                    (40, 165, 110),
                    (180, 120, 20),
                ]
                bg = palette[int(t * 2.5) % len(palette)]
                frame = np.full((height, width, 3), bg, dtype=np.uint8)
                cx = int((math.sin(t * 9.0) * 0.38 + 0.5) * width)
                cy = int((math.cos(t * 7.0) * 0.34 + 0.5) * height)
                cv2.circle(frame, (cx, cy), 46, (255, 255, 255), -1)
                cv2.rectangle(
                    frame,
                    (width - cx - 35, max(0, cy - 35)),
                    (width - cx + 35, min(height, cy + 35)),
                    (20, 20, 20),
                    -1,
                )
                cv2.putText(
                    frame,
                    f"HIGHLIGHT BURST  t={t:04.1f}s",
                    (26, 52),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.95,
                    (255, 255, 255),
                    3,
                    cv2.LINE_AA,
                )
            else:
                # Calm, low-motion dark-slate scene
                frame = np.full((height, width, 3), (38, 42, 48), dtype=np.uint8)
                x = int(width * 0.5 + math.sin(t * 0.4) * 6)
                cv2.circle(frame, (x, height // 2), 18, (90, 96, 106), -1)
                cv2.putText(
                    frame,
                    f"calm section  t={t:04.1f}s",
                    (26, 52),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (160, 166, 174),
                    2,
                    cv2.LINE_AA,
                )
            writer.write(frame)
        writer.release()

        # Synthesize matching WAV: quiet hum in calm sections, energetic chord/pulse in peak sections
        t_axis = np.arange(duration_sec * sr, dtype=np.float32) / sr
        audio = 0.012 * np.sin(2.0 * math.pi * 180.0 * t_axis)
        for s, e in peak_starts:
            mask = (t_axis >= s) & (t_axis < e)
            seg_t = t_axis[mask]
            burst = (
                0.42 * np.sin(2.0 * math.pi * 440.0 * seg_t)
                + 0.28 * np.sin(2.0 * math.pi * 660.0 * seg_t)
                + 0.12 * rng.normal(0.0, 1.0, size=seg_t.shape).astype(np.float32)
            )
            audio[mask] = np.clip(burst, -0.95, 0.95)

        pcm = (audio * 32767.0).astype(np.int16)
        with wave.open(str(raw_audio), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())

        # Mux into universally playable H.264 + AAC MP4 using FFmpeg
        cmd = [
            "ffmpeg",
            "-y",
            "-i", str(raw_video),
            "-i", str(raw_audio),
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "128k",
            "-shortest",
            "-movflags", "+faststart",
            str(output_path),
        ]
        subprocess.run(cmd, check=True, capture_output=True)

    return output_path


def generate_flat_silent_mp4(output_path: Path, duration_sec: int = 20) -> Path:
    """Generate a completely static, silent MP4 for testing honest fallback behavior."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-f", "lavfi",
        "-i", f"color=c=#334155:s=320x180:r=10:d={duration_sec}",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        str(output_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a synthetic sample MP4 video.")
    parser.add_argument("output", nargs="?", type=Path, default=Path("sample_video.mp4"))
    parser.add_argument("--duration", type=int, default=60)
    args = parser.parse_args()
    out = generate_sample_mp4(args.output, duration_sec=args.duration)
    print(f"Generated sample MP4: {out.resolve()} ({out.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
