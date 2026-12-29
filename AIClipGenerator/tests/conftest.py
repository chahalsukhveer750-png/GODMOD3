"""Shared fixtures generating real MP4 test videos using FFmpeg and OpenCV."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.generate_sample_video import generate_flat_silent_mp4, generate_sample_mp4

# Intentionally asymmetric burst positions so we can prove AI analysis finds the real peaks
KNOWN_PEAKS = [(3, 6), (11, 14), (20, 23), (34, 37), (43, 46)]


@pytest.fixture(scope="session")
def sample_video_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp("videos")
    return generate_sample_mp4(
        out_dir / "dynamic_sample.mp4",
        duration_sec=50,
        width=480,
        height=270,
        fps=15,
        peak_starts=KNOWN_PEAKS,
    )


@pytest.fixture(scope="session")
def flat_silent_video_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp("videos_flat")
    return generate_flat_silent_mp4(out_dir / "flat_silent.mp4", duration_sec=25)
