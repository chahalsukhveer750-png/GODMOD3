"""End-to-end API tests: upload MP4 -> process 5 clips -> inspect -> download -> ZIP -> delete."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from app import main as main_module
from app.video_processor import probe_video


def _configure_temp_dirs(monkeypatch, tmp_path: Path) -> tuple[Path, Path]:
    upload_dir = tmp_path / "uploads"
    output_dir = tmp_path / "output"
    upload_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(main_module, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(main_module, "OUTPUT_DIR", output_dir)
    return upload_dir, output_dir


def test_health_and_homepage(monkeypatch, tmp_path: Path) -> None:
    _configure_temp_dirs(monkeypatch, tmp_path)
    with TestClient(main_module.app) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert "AIClipGenerator" in page.text
        assert "Evenly Spaced Test" in page.text

        health = client.get("/api/health")
        assert health.status_code == 200
        data = health.json()
        assert data["ffmpeg"] is True
        assert data["ffprobe"] is True


def test_rejects_non_mp4_upload(monkeypatch, tmp_path: Path) -> None:
    _configure_temp_dirs(monkeypatch, tmp_path)
    with TestClient(main_module.app) as client:
        resp = client.post(
            "/api/upload",
            files={"file": ("notes.txt", b"hello world", "text/plain")},
        )
        assert resp.status_code == 400
        assert "MP4" in resp.json()["detail"]


def test_full_upload_generate_5_clips_and_zip(monkeypatch, tmp_path: Path, sample_video_path: Path) -> None:
    _, output_dir = _configure_temp_dirs(monkeypatch, tmp_path)

    with TestClient(main_module.app) as client:
        with sample_video_path.open("rb") as f:
            upload_resp = client.post(
                "/api/upload",
                files={"file": ("dynamic_sample.mp4", f, "video/mp4")},
                data={
                    "clip_count": "5",
                    "clip_duration": "6",
                    "mode": "auto",
                    "aspect_ratio": "vertical",
                    "burn_subtitles": "true",
                    "burn_titles": "true",
                },
            )
        assert upload_resp.status_code == 200
        job_id = upload_resp.json()["job_id"]

        # TestClient runs BackgroundTasks synchronously before returning from POST
        job_resp = client.get(f"/api/jobs/{job_id}")
        assert job_resp.status_code == 200
        manifest = job_resp.json()
        assert manifest["status"] == "completed"
        assert manifest["analysis"]["effective_mode"] == "ai_highlight"
        assert manifest["analysis"]["fallback_used"] is False
        assert len(manifest["clips"]) == 5

        job_folder = output_dir / job_id
        assert (job_folder / "manifest.json").is_file()

        for clip in manifest["clips"]:
            mp4_file = job_folder / clip["filename"]
            srt_file = job_folder / clip["subtitle_file"]
            jpg_file = job_folder / clip["thumbnail_file"]
            assert mp4_file.is_file() and mp4_file.stat().st_size > 1000
            assert srt_file.is_file() and "-->" in srt_file.read_text(encoding="utf-8")
            assert jpg_file.is_file() and jpg_file.stat().st_size > 500
            assert clip["filename"].startswith("ai_clip_")
            assert clip["selection_mode"] == "ai_highlight"
            assert clip["transcript_source"] == "signal_captions"

            # Probe rendered clip to confirm valid 9:16 H.264/AAC MP4
            clip_meta = probe_video(mp4_file)
            assert clip_meta.width == 720
            assert clip_meta.height == 1280
            assert clip_meta.has_audio is True
            assert clip_meta.duration >= 4.0

        # Stream a clip file via API
        first_clip = manifest["clips"][0]
        file_resp = client.get(first_clip["url"])
        assert file_resp.status_code == 200
        assert file_resp.headers["content-type"] == "video/mp4"

        # Download ZIP containing all 5 MP4s, 5 SRTs, 5 JPGs, and manifest.json
        zip_resp = client.get(manifest["zip_url"])
        assert zip_resp.status_code == 200
        with zipfile.ZipFile(io.BytesIO(zip_resp.content)) as zf:
            names = zf.namelist()
            assert len([n for n in names if n.endswith(".mp4")]) == 5
            assert len([n for n in names if n.endswith(".srt")]) == 5
            assert len([n for n in names if n.endswith(".jpg")]) == 5
            assert "manifest.json" in names

        # Confirm job appears in history
        list_resp = client.get("/api/jobs")
        assert list_resp.status_code == 200
        assert any(j["job_id"] == job_id for j in list_resp.json()["jobs"])

        # Delete job cleanly
        del_resp = client.delete(f"/api/jobs/{job_id}")
        assert del_resp.status_code == 200
        assert not job_folder.exists()


def test_even_test_mode_api_labels(monkeypatch, tmp_path: Path, sample_video_path: Path) -> None:
    _, output_dir = _configure_temp_dirs(monkeypatch, tmp_path)

    with TestClient(main_module.app) as client:
        with sample_video_path.open("rb") as f:
            upload_resp = client.post(
                "/api/upload",
                files={"file": ("sample.mp4", f, "video/mp4")},
                data={
                    "clip_count": "5",
                    "clip_duration": "6",
                    "mode": "test_even",
                    "aspect_ratio": "original",
                    "burn_subtitles": "true",
                    "burn_titles": "true",
                },
            )
        assert upload_resp.status_code == 200
        job_id = upload_resp.json()["job_id"]
        manifest = client.get(f"/api/jobs/{job_id}").json()
        assert manifest["status"] == "completed"
        assert manifest["analysis"]["effective_mode"] == "evenly_spaced_test"
        assert all(c["filename"].startswith("test_even_clip_") for c in manifest["clips"])
        assert all(c["selection_label"] == "Evenly Spaced Test Clip" for c in manifest["clips"])
        assert (output_dir / job_id / "manifest.json").is_file()
