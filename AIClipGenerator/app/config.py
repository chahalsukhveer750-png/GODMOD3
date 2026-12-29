"""Configuration and filesystem paths for AIClipGenerator."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
APP_DIR = BASE_DIR / "app"
STATIC_DIR = APP_DIR / "static"
TEMPLATES_DIR = APP_DIR / "templates"

UPLOAD_DIR = Path(os.getenv("AICLIP_UPLOAD_DIR", BASE_DIR / "uploads"))
OUTPUT_DIR = Path(os.getenv("AICLIP_OUTPUT_DIR", BASE_DIR / "output"))

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Defaults
DEFAULT_CLIP_COUNT = 5
DEFAULT_CLIP_DURATION = 10.0  # seconds
MIN_CLIP_DURATION = 3.0
MAX_CLIP_DURATION = 60.0
MAX_UPLOAD_MB = int(os.getenv("AICLIP_MAX_UPLOAD_MB", "500"))
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".m4v"}  # primarily MP4

# Optional Whisper model name (tiny, base, small, etc.)
WHISPER_MODEL = os.getenv("AICLIP_WHISPER_MODEL", "base")
ENABLE_WHISPER = os.getenv("AICLIP_ENABLE_WHISPER", "auto").lower()

# Weights for multi-modal highlight scoring (renormalized dynamically when audio or speech is absent)
SCORE_WEIGHTS = {
    "audio_energy": 0.28,
    "audio_onset": 0.10,
    "motion": 0.22,
    "scene_cut": 0.12,
    "speech_score": 0.28,
}

# Font lookup order for FFmpeg drawtext / subtitles
_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/Library/Fonts/Arial.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/arial.ttf",
]


def find_font_path() -> str | None:
    """Return the first available TrueType font path on the host."""
    env_font = os.getenv("AICLIP_FONT_PATH")
    if env_font and Path(env_font).is_file():
        return env_font
    for candidate in _FONT_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    return None


def find_binary(name: str) -> str:
    """Locate an executable such as ffmpeg or ffprobe."""
    path = shutil.which(name)
    if not path:
        raise RuntimeError(
            f"Required binary '{name}' was not found on PATH. "
            "Install FFmpeg (e.g. `sudo apt install ffmpeg` or `brew install ffmpeg`)."
        )
    return path
