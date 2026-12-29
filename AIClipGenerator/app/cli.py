"""Command-line interface for AIClipGenerator."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.config import DEFAULT_CLIP_COUNT, DEFAULT_CLIP_DURATION, OUTPUT_DIR
from app.pipeline import run_pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="aiclip",
        description="Analyze an MP4 video and generate 5 highlight clips with subtitles and titles.",
    )
    parser.add_argument("video", type=Path, help="Path to input MP4 video")
    parser.add_argument("--clips", type=int, default=DEFAULT_CLIP_COUNT, help="Number of clips to generate (default: 5)")
    parser.add_argument("--duration", type=float, default=DEFAULT_CLIP_DURATION, help="Target clip length in seconds (default: 10)")
    parser.add_argument(
        "--mode",
        choices=["auto", "ai", "test_even"],
        default="auto",
        help="auto: AI highlights with honest fallback; ai: strict AI only; test_even: evenly spaced test slices",
    )
    parser.add_argument(
        "--aspect",
        choices=["original", "vertical"],
        default="original",
        help="Output framing (default: original; vertical creates 9:16 mobile clip)",
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Base folder to save clip outputs")
    parser.add_argument("--no-subtitles", action="store_true", help="Do not burn subtitles into video")
    parser.add_argument("--no-titles", action="store_true", help="Do not burn title/badge overlay into video")
    parser.add_argument("--no-whisper", action="store_true", help="Skip Whisper Speech-to-Text transcription")

    args = parser.parse_args(argv)
    if not args.video.is_file():
        print(f"Error: file not found: {args.video}", file=sys.stderr)
        return 1

    def on_progress(pct: int, msg: str) -> None:
        print(f"[{pct:3d}%] {msg}")

    manifest = run_pipeline(
        source_video=args.video,
        original_filename=args.video.name,
        output_root=args.output_dir,
        clip_count=args.clips,
        clip_duration=args.duration,
        mode=args.mode,
        aspect_ratio=args.aspect,
        burn_subtitles=not args.no_subtitles,
        burn_titles=not args.no_titles,
        enable_whisper=not args.no_whisper,
        progress_cb=on_progress,
    )

    tr = manifest.get("transcript", {})
    print(f"\nMode used : {manifest['analysis']['effective_label']}")
    print(f"Transcript: {tr.get('label', 'n/a')} ({tr.get('segment_count', 0)} segments)")
    if tr.get("error") and not tr.get("available"):
        print(f"Whisper   : {tr['error']}")
    if manifest["analysis"]["fallback_used"]:
        print(f"Fallback  : {manifest['analysis']['fallback_reason']}")
    print(f"Output dir: {manifest['output_dir']}\n")
    for clip in manifest["clips"]:
        print(
            f"  #{clip['rank']} [{clip['selection_label']}] "
            f"{clip['start_time']:.1f}s–{clip['end_time']:.1f}s "
            f"(score {clip['score']:.1f}, speech {clip.get('speech_score', 0):.0f}) -> {clip['filename']}"
        )
        print(f"     Title : {clip['title']}")
        print(f"     Sub   : {clip['transcript_label']}")
        print(f"     Why   : {clip['selection_reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
