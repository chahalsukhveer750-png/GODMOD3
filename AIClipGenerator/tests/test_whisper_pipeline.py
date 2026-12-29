"""Real end-to-end Whisper Speech-to-Text integration tests (zero mocking on happy path)."""

from __future__ import annotations

import io
import shutil
import subprocess
import wave
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main as main_module
from app import transcriber as transcriber_module
from app.pipeline import run_pipeline

SPOKEN_SEGMENTS = [
    (2, "Welcome everyone, this is our biggest breakthrough moment of the year!"),
    (11, "Here is the secret tip nobody tells you about fast video editing."),
    (21, "Watch this surprising result happen right before your eyes!"),
    (32, "Remember this critical lesson so you never make that mistake again."),
    (42, "Finally, let us celebrate an incredible win for the whole team!"),
]


def _build_spoken_mp4(output_path: Path, duration_sec: int = 50) -> Path:
    """Create a real spoken-English H.264/AAC MP4 using espeak-ng and FFmpeg."""
    if shutil.which("espeak-ng") is None:
        pytest.skip("espeak-ng not installed; cannot synthesize spoken MP4 fixture.")

    sr = 16000
    full_audio = np.zeros(duration_sec * sr, dtype=np.float32)

    tmp_dir = output_path.parent / "tts_parts"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for idx, (start_sec, phrase) in enumerate(SPOKEN_SEGMENTS):
        raw_wav = tmp_dir / f"seg_{idx}.wav"
        wav_16k = tmp_dir / f"seg_{idx}_16k.wav"
        subprocess.run(
            ["espeak-ng", "-s", "145", "-w", str(raw_wav), phrase],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(raw_wav),
                "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le",
                str(wav_16k),
            ],
            check=True,
            capture_output=True,
        )
        with wave.open(str(wav_16k), "rb") as wf:
            samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        s_idx = start_sec * sr
        e_idx = min(full_audio.size, s_idx + samples.size)
        full_audio[s_idx:e_idx] = np.clip(samples[: e_idx - s_idx] * 0.9, -0.98, 0.98)

    merged_wav = tmp_dir / "merged.wav"
    pcm = (full_audio * 32767.0).astype(np.int16)
    with wave.open(str(merged_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    # Combine with a simple calm visual stream so Whisper speech timestamps drive ranking!
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", f"color=c=#1e293b:s=480x270:r=10:d={duration_sec}",
            "-i", str(merged_wav),
            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            "-shortest", "-movflags", "+faststart",
            str(output_path),
        ],
        check=True,
        capture_output=True,
    )
    return output_path


@pytest.fixture(scope="module")
def spoken_video_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("spoken_mp4")
    return _build_spoken_mp4(d / "spoken_demo.mp4", duration_sec=50)


def test_real_whisper_end_to_end_pipeline_and_api(monkeypatch, tmp_path: Path, spoken_video_path: Path) -> None:
    upload_dir = tmp_path / "uploads"
    output_dir = tmp_path / "output"
    upload_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(main_module, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(main_module, "OUTPUT_DIR", output_dir)

    with TestClient(main_module.app) as client:
        with spoken_video_path.open("rb") as f:
            resp = client.post(
                "/api/upload",
                files={"file": ("spoken_demo.mp4", f, "video/mp4")},
                data={
                    "clip_count": "5",
                    "clip_duration": "6",
                    "mode": "auto",
                    "aspect_ratio": "original",
                    "burn_subtitles": "true",
                    "burn_titles": "true",
                    "enable_whisper": "true",
                },
            )
        assert resp.status_code == 200
        job_id = resp.json()["job_id"]

        manifest = client.get(f"/api/jobs/{job_id}").json()
        assert manifest["status"] == "completed"

        tr = manifest["transcript"]
        assert tr["available"] is True, f"Whisper failed: {tr.get('error')}"
        assert tr["source"] == "whisper"
        assert tr["label"] == "Whisper Speech-to-Text"
        assert tr["backend"] == "faster-whisper"
        assert tr["language"] == "en"
        assert tr["segment_count"] >= 3

        lower_text = tr["full_text"].lower()
        matched_keywords = [
            kw for kw in ["breakthrough", "secret", "result", "lesson", "mistake", "team", "editing"]
            if kw in lower_text
        ]
        assert len(matched_keywords) >= 3, f"Unexpected Whisper transcript text: {tr['full_text']}"

        # Verify transcript timestamps genuinely participated in highlight selection
        assert manifest["analysis"]["speech_analyzed"] is True
        assert any(c["speech_score"] > 0 for c in manifest["clips"])
        assert any(pt["speech"] > 0 for pt in manifest["analysis"]["timeline"])

        # Verify transcript files saved, downloadable, and included in ZIP
        job_dir = output_dir / job_id
        assert (job_dir / "transcript.json").is_file()
        assert (job_dir / "transcript.txt").is_file()
        txt_resp = client.get(tr["transcript_txt_url"])
        assert txt_resp.status_code == 200
        assert "Whisper Speech-to-Text" in txt_resp.text

        zip_resp = client.get(manifest["zip_url"])
        assert zip_resp.status_code == 200
        with zipfile.ZipFile(io.BytesIO(zip_resp.content)) as zf:
            names = zf.namelist()
            assert "transcript.json" in names
            assert "transcript.txt" in names

        # At least 4 of the 5 clips should carry real Whisper subtitles labeled "Whisper Speech-to-Text"
        whisper_clips = [c for c in manifest["clips"] if c["transcript_source"] == "whisper"]
        assert len(whisper_clips) >= 4
        assert all(c["transcript_label"] == "Whisper Speech-to-Text" for c in whisper_clips)

        # Verify health endpoint now reports verified=True after a real transcription succeeded
        health = client.get("/api/health").json()
        assert health["whisper"]["installed"] is True
        assert health["whisper"]["verified"] is True


def test_whisper_error_falls_back_gracefully(monkeypatch, tmp_path: Path, spoken_video_path: Path) -> None:
    """If Whisper crashes at runtime, the pipeline still finishes and honestly reports the error."""

    class _BrokenModel:
        def transcribe(self, *args, **kwargs):
            raise RuntimeError("Simulated Whisper decoder crash")

    monkeypatch.setattr(
        transcriber_module,
        "_load_whisper_backend",
        lambda: ("faster-whisper", _BrokenModel()),
    )

    manifest = run_pipeline(
        source_video=spoken_video_path,
        original_filename="spoken_demo.mp4",
        output_root=tmp_path / "out_err",
        clip_count=5,
        clip_duration=6.0,
        mode="auto",
        enable_whisper=True,
    )
    assert manifest["status"] == "completed"
    assert len(manifest["clips"]) == 5
    assert manifest["transcript"]["available"] is False
    assert manifest["transcript"]["source"] == "error"
    assert "Simulated Whisper decoder crash" in manifest["transcript"]["error"]
    assert all(c["transcript_source"] == "signal_captions" for c in manifest["clips"])
    assert all(c["transcript_label"] != "Whisper Speech-to-Text" for c in manifest["clips"])


def test_whisper_unavailable_falls_back_gracefully(monkeypatch, tmp_path: Path, spoken_video_path: Path) -> None:
    """If Whisper is not installed, the pipeline does not crash or mislabel clips."""
    monkeypatch.setattr(transcriber_module, "_load_whisper_backend", lambda: None)
    monkeypatch.setattr(transcriber_module, "_WHISPER_LOAD_ERROR", "faster-whisper not installed")

    manifest = run_pipeline(
        source_video=spoken_video_path,
        original_filename="spoken_demo.mp4",
        output_root=tmp_path / "out_unavail",
        clip_count=5,
        clip_duration=6.0,
        mode="auto",
        enable_whisper=True,
    )
    assert manifest["status"] == "completed"
    assert manifest["transcript"]["available"] is False
    assert manifest["transcript"]["source"] == "unavailable"
    assert "not installed" in manifest["transcript"]["error"]
    assert all(c["transcript_source"] == "signal_captions" for c in manifest["clips"])
