"""FastAPI web server and REST API for AIClipGenerator."""

from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

from app import __version__
from app.config import (
    ALLOWED_EXTENSIONS,
    DEFAULT_CLIP_COUNT,
    DEFAULT_CLIP_DURATION,
    MAX_CLIP_DURATION,
    MAX_UPLOAD_MB,
    MIN_CLIP_DURATION,
    OUTPUT_DIR,
    STATIC_DIR,
    TEMPLATES_DIR,
    UPLOAD_DIR,
    find_font_path,
)
from app.pipeline import create_job_id, run_pipeline
from app.transcriber import get_whisper_status
from app.video_processor import build_output_zip

app = FastAPI(title="AIClipGenerator", version=__version__)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# In-memory tracker for active background jobs; completed jobs are persisted in output/<job_id>/manifest.json
_JOBS_LOCK = threading.Lock()
_ACTIVE_JOBS: dict[str, dict[str, Any]] = {}


def _safe_job_dir(job_id: str) -> Path:
    if not job_id or "/" in job_id or "\\" in job_id or ".." in job_id:
        raise HTTPException(status_code=400, detail="Invalid job ID.")
    job_dir = (OUTPUT_DIR / job_id).resolve()
    if OUTPUT_DIR.resolve() not in job_dir.parents:
        raise HTTPException(status_code=400, detail="Invalid job path.")
    return job_dir


def _read_manifest(job_dir: Path) -> dict[str, Any] | None:
    manifest_path = job_dir / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _update_job(job_id: str, **fields: Any) -> None:
    with _JOBS_LOCK:
        if job_id in _ACTIVE_JOBS:
            _ACTIVE_JOBS[job_id].update(fields)


def _process_job_worker(
    job_id: str,
    upload_path: Path,
    original_filename: str,
    clip_count: int,
    clip_duration: float,
    mode: str,
    aspect_ratio: str,
    burn_subtitles: bool,
    burn_titles: bool,
    enable_whisper: bool,
) -> None:
    try:
        _update_job(job_id, status="processing", progress=5, message="Starting video processing…")
        manifest = run_pipeline(
            source_video=upload_path,
            original_filename=original_filename,
            job_id=job_id,
            output_root=OUTPUT_DIR,
            clip_count=clip_count,
            clip_duration=clip_duration,
            mode=mode,
            aspect_ratio=aspect_ratio,
            burn_subtitles=burn_subtitles,
            burn_titles=burn_titles,
            enable_whisper=enable_whisper,
            progress_cb=lambda pct, msg: _update_job(job_id, status="processing", progress=pct, message=msg),
        )
        _update_job(
            job_id,
            status="completed",
            progress=100,
            message=f"Generated {len(manifest['clips'])} clips.",
            manifest=manifest,
        )
    except Exception as exc:
        _update_job(
            job_id,
            status="failed",
            progress=100,
            message=str(exc),
            error=str(exc),
        )
    finally:
        # Remove raw uploaded copy once processing completes so disk stays clean
        if upload_path.is_file():
            try:
                upload_path.unlink()
            except OSError:
                pass


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request=request, name="index.html", context={"version": __version__})


@app.get("/api/health")
async def health() -> dict[str, Any]:
    ffmpeg_ok = shutil.which("ffmpeg") is not None
    ffprobe_ok = shutil.which("ffprobe") is not None
    return {
        "status": "ok" if (ffmpeg_ok and ffprobe_ok) else "degraded",
        "version": __version__,
        "ffmpeg": ffmpeg_ok,
        "ffprobe": ffprobe_ok,
        "font_found": find_font_path() is not None,
        "whisper": get_whisper_status(),
        "output_dir": str(OUTPUT_DIR.resolve()),
        "max_upload_mb": MAX_UPLOAD_MB,
    }


@app.post("/api/upload")
async def upload_and_process(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    clip_count: int = Form(DEFAULT_CLIP_COUNT),
    clip_duration: float = Form(DEFAULT_CLIP_DURATION),
    mode: str = Form("auto"),
    aspect_ratio: str = Form("original"),
    burn_subtitles: bool = Form(True),
    burn_titles: bool = Form(True),
    enable_whisper: bool = Form(True),
) -> dict[str, Any]:
    original_name = Path(file.filename or "upload.mp4").name
    ext = Path(original_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext or 'unknown'}'. Please upload an MP4 video.",
        )

    if mode not in {"auto", "ai", "test_even"}:
        raise HTTPException(status_code=400, detail="Invalid mode. Use 'auto', 'ai', or 'test_even'.")
    if aspect_ratio not in {"original", "vertical"}:
        raise HTTPException(status_code=400, detail="Invalid aspect_ratio. Use 'original' or 'vertical'.")

    clip_count = max(1, min(10, int(clip_count)))
    clip_duration = max(MIN_CLIP_DURATION, min(MAX_CLIP_DURATION, float(clip_duration)))

    job_id = create_job_id()
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    upload_path = UPLOAD_DIR / f"{job_id}{ext}"

    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    written = 0
    try:
        with upload_path.open("wb") as out_f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds the {MAX_UPLOAD_MB} MB upload limit.",
                    )
                out_f.write(chunk)
    except HTTPException:
        if upload_path.is_file():
            upload_path.unlink()
        raise
    except Exception as exc:
        if upload_path.is_file():
            upload_path.unlink()
        raise HTTPException(status_code=500, detail=f"Failed to save upload: {exc}") from exc

    if written == 0:
        if upload_path.is_file():
            upload_path.unlink()
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    with _JOBS_LOCK:
        _ACTIVE_JOBS[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "progress": 2,
            "message": "Upload saved. Queued for analysis…",
            "source_filename": original_name,
        }

    background_tasks.add_task(
        _process_job_worker,
        job_id,
        upload_path,
        original_name,
        clip_count,
        clip_duration,
        mode,
        aspect_ratio,
        burn_subtitles,
        burn_titles,
        enable_whisper,
    )

    return {"job_id": job_id, "status": "queued", "message": "Processing started."}


@app.get("/api/jobs")
async def list_jobs() -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    # Active or recently finished jobs in memory
    with _JOBS_LOCK:
        for jid, info in _ACTIVE_JOBS.items():
            seen_ids.add(jid)
            if info.get("status") == "completed" and "manifest" in info:
                m = info["manifest"]
                items.append({
                    "job_id": jid,
                    "status": "completed",
                    "created_at": m.get("created_at"),
                    "source_filename": m.get("source_filename"),
                    "clip_count": len(m.get("clips", [])),
                    "effective_mode": m.get("analysis", {}).get("effective_mode"),
                    "effective_label": m.get("analysis", {}).get("effective_label"),
                    "fallback_used": m.get("analysis", {}).get("fallback_used", False),
                    "thumbnail_url": m["clips"][0]["thumbnail_url"] if m.get("clips") else None,
                })
            else:
                items.append({
                    "job_id": jid,
                    "status": info.get("status"),
                    "progress": info.get("progress", 0),
                    "message": info.get("message", ""),
                    "source_filename": info.get("source_filename"),
                    "clip_count": 0,
                })

    # Persisted jobs on disk in output/
    if OUTPUT_DIR.is_dir():
        for entry in sorted(OUTPUT_DIR.iterdir(), reverse=True):
            if not entry.is_dir() or entry.name in seen_ids:
                continue
            m = _read_manifest(entry)
            if not m:
                continue
            items.append({
                "job_id": m.get("job_id", entry.name),
                "status": "completed",
                "created_at": m.get("created_at"),
                "source_filename": m.get("source_filename"),
                "clip_count": len(m.get("clips", [])),
                "effective_mode": m.get("analysis", {}).get("effective_mode"),
                "effective_label": m.get("analysis", {}).get("effective_label"),
                "fallback_used": m.get("analysis", {}).get("fallback_used", False),
                "thumbnail_url": m["clips"][0]["thumbnail_url"] if m.get("clips") else None,
            })

    items.sort(key=lambda x: x.get("job_id", ""), reverse=True)
    return {"jobs": items[:30]}


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str) -> dict[str, Any]:
    job_dir = _safe_job_dir(job_id)

    with _JOBS_LOCK:
        active = _ACTIVE_JOBS.get(job_id)
        if active is not None:
            if active["status"] == "completed" and "manifest" in active:
                return active["manifest"]
            if active["status"] in {"queued", "processing", "failed"}:
                return {
                    "job_id": job_id,
                    "status": active["status"],
                    "progress": active.get("progress", 0),
                    "message": active.get("message", ""),
                    "error": active.get("error"),
                }

    manifest = _read_manifest(job_dir)
    if manifest is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return manifest


@app.get("/api/jobs/{job_id}/files/{filename}")
async def get_job_file(job_id: str, filename: str, download: bool = False) -> FileResponse:
    job_dir = _safe_job_dir(job_id)
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    file_path = (job_dir / filename).resolve()
    if job_dir not in file_path.parents or not file_path.is_file():
        raise HTTPException(status_code=404, detail="File not found.")

    media_types = {
        ".mp4": "video/mp4",
        ".srt": "application/x-subrip; charset=utf-8",
        ".jpg": "image/jpeg",
        ".json": "application/json",
        ".txt": "text/plain; charset=utf-8",
    }
    media_type = media_types.get(file_path.suffix.lower(), "application/octet-stream")
    headers = {}
    if download or file_path.suffix.lower() in {".srt", ".txt"}:
        headers["Content-Disposition"] = f'attachment; filename="{file_path.name}"'
    return FileResponse(path=str(file_path), media_type=media_type, headers=headers)


@app.get("/api/jobs/{job_id}/download-all")
async def download_all_clips(job_id: str, background_tasks: BackgroundTasks) -> FileResponse:
    job_dir = _safe_job_dir(job_id)
    if not job_dir.is_dir() or not (job_dir / "manifest.json").is_file():
        raise HTTPException(status_code=404, detail="Job output folder not found.")

    zip_path = build_output_zip(job_dir)
    background_tasks.add_task(lambda p: p.unlink(missing_ok=True), zip_path)
    return FileResponse(
        path=str(zip_path),
        media_type="application/zip",
        filename=f"AIClipGenerator_{job_id}.zip",
    )


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str) -> dict[str, Any]:
    job_dir = _safe_job_dir(job_id)
    with _JOBS_LOCK:
        _ACTIVE_JOBS.pop(job_id, None)
    if job_dir.is_dir():
        shutil.rmtree(job_dir)
        return {"deleted": True, "job_id": job_id}
    raise HTTPException(status_code=404, detail="Job not found.")
