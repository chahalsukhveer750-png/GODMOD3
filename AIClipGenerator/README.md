# AIClipGenerator

Turn any MP4 video into **5 share-ready highlight clips** with **subtitles, engaging titles, preview thumbnails, and a mobile-friendly web UI** — powered by Python, FastAPI, OpenCV, and FFmpeg.

No paid API keys required. Runs completely locally out of the box.

## Features

- **MP4 Upload & Validation** — Drag-and-drop or mobile file picker, validated with `ffprobe`.
- **Real Multi-Modal Video Analysis** — Analyzes every second of the video using:
  - **Audio loudness & onset bursts** (16 kHz mono PCM WAV via FFmpeg + NumPy RMS energy & derivative spikes)
  - **Visual motion activity** (mean absolute frame difference via OpenCV)
  - **Scene cuts & transitions** (HSV histogram Bhattacharyya distance via OpenCV)
- **Honest AI vs Test Clip Labeling** — Clearly distinguishes real signal-ranked highlights from evenly spaced test slices across:
  - Filename prefix (`ai_clip_01_...` vs `test_even_clip_01_...`)
  - Burned-in video badge (`AI PICK #1 · 91/100` vs `TEST SLICE · EVENLY SPACED`)
  - Web UI badges & colors (**Teal** = AI-Selected Highlight, **Amber** = Evenly Spaced Test Clip)
  - Signal timeline SVG comparing selected windows directly against evenly spaced reference intervals
  - `manifest.json` fields (`selection_mode`, `selection_label`, `selection_reason`, `fallback_used`, `fallback_reason`, `transcript_source`)
- **Whisper Speech-to-Text (`faster-whisper`)** — Automatically transcribes uploaded videos once using local `faster-whisper` (via FFmpeg-decoded 16 kHz mono PCM NumPy arrays, avoiding PyAV 19 incompatibilities):
  - Generates full timestamped transcripts (`transcript.json` and `transcript.txt`)
  - Feeds speech timestamps, pacing, and hook keywords directly into highlight clip ranking
  - Slices real spoken captions into every clip's `.srt` file and burned-in `.ass` subtitles, clearly labeled **`Whisper Speech-to-Text`**
  - Gracefully falls back to **Signal-Based Captions (No Speech Transcript)** with an explicit error/status note if Whisper isn't installed, fails, or no speech is detected
- **Original or Vertical 9:16 Framing** — Export in original aspect ratio or mobile-ready 9:16 (720×1280 with blurred background fill for Reels, Shorts, and TikTok).
- **Saved Output Folder & ZIP Download** — Every job saves all 5 `.mp4` clips, `.srt` subtitle files, `.jpg` thumbnails, `transcript.json`/`transcript.txt` (when speech is detected), and `manifest.json` inside `output/<job_id>/`, with one-tap **Download All (.zip)**.
- **Mobile-Friendly Web Interface + CLI** — Responsive single-page app built for phones, tablets, and desktops, plus a terminal CLI.

## Project Structure

```text
AIClipGenerator/
├── app/
│   ├── __init__.py
│   ├── config.py            # Paths, defaults, scoring weights, font & FFmpeg lookup
│   ├── analyzer.py          # OpenCV + NumPy/FFmpeg + Whisper speech highlight detection
│   ├── transcriber.py       # faster-whisper Whisper Speech-to-Text + graceful fallback
│   ├── title_generator.py   # Hook/signal-driven titles (distinct from test slice labels)
│   ├── subtitles.py         # SRT & responsive ASS subtitle script builders
│   ├── video_processor.py   # FFmpeg / ffprobe wrapper (probe, audio, render, thumb, zip)
│   ├── pipeline.py          # End-to-end processing pipeline -> output/<job_id>/
│   ├── cli.py               # Terminal CLI (`python -m app.cli`)
│   ├── main.py              # FastAPI server & REST API
│   ├── templates/
│   │   └── index.html       # Mobile-first web UI
│   └── static/
│       ├── styles.css
│       └── app.js
├── scripts/
│   └── generate_sample_video.py  # Generates a synthetic test MP4 with real bursts
├── tests/                   # Unit + end-to-end API + real Whisper transcription pytest suite
├── output/                  # Generated highlight clips saved here per job
├── uploads/                 # Temporary uploads (cleaned up after processing)
├── requirements.txt
└── README.md
```

## Prerequisites

- **Python 3.10+**
- **FFmpeg & ffprobe** installed on your `PATH` (with `libx264`, `aac`, and `libass` enabled):
  - **Ubuntu / Debian**: `sudo apt update && sudo apt install -y ffmpeg fonts-dejavu-core`
  - **macOS**: `brew install ffmpeg`
  - **Windows**: `winget install Gyan.FFmpeg` (or download from ffmpeg.org and add `bin/` to `PATH`)

## Quick Start (Run the Web App)

From inside the `AIClipGenerator/` directory:

```bash
# 1. Create and activate a virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1

# 2. Install Python dependencies (includes faster-whisper)
pip install -r requirements.txt

# 3. Start the web server
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open **`http://localhost:8000`** in your browser.
On the same Wi-Fi network, you can also open it on your phone using `http://<your-computer-ip>:8000`.

### Whisper Speech-to-Text Model Configuration

`faster-whisper` is included in `requirements.txt` and runs locally on CPU (`int8`) by default. On the first transcription, it automatically downloads the configured model (`base` by default) from Hugging Face.

```bash
# Optional: pick a faster or more accurate model (tiny, base, small, medium)
export AICLIP_WHISPER_MODEL=base

# Optional: disable Whisper globally
export AICLIP_ENABLE_WHISPER=false
```

## Run from the Command Line (CLI)

```bash
# Generate a test MP4 (optional)
python3 scripts/generate_sample_video.py sample.mp4

# Run Whisper Speech-to-Text + AI highlight detection (saves 5 clips in output/<job_id>/)
python3 -m app.cli sample.mp4

# Export 9:16 vertical clips for Reels / Shorts / TikTok
python3 -m app.cli sample.mp4 --aspect vertical --duration 8

# Skip Whisper for ultra-fast signal-only analysis
python3 -m app.cli sample.mp4 --no-whisper

# Force evenly spaced test clips (clearly labeled as test slices)
python3 -m app.cli sample.mp4 --mode test_even
```

## Selection Modes Explained

| Mode | Behavior | Label in UI & Output |
| :--- | :--- | :--- |
| `auto` (default) | Runs real audio + visual analysis (+ Whisper Speech-to-Text timestamps when speech is detected). Falls back to evenly spaced slicing **only** if a video has virtually zero variation (flat/static) or is too short to rank. | **AI-Selected Highlight** (or **Evenly Spaced Test Clip** with explicit fallback notice) |
| `ai` | Strict AI analysis only. Returns a clear error instead of ever falling back silently. | **AI-Selected Highlight** |
| `test_even` | Slices the video at uniform intervals for testing or side-by-side comparison. | **Evenly Spaced Test Clip** |

## Output Format

Each run writes a folder at `output/<job_id>/`:

- `ai_clip_01_<title>.mp4` … `ai_clip_05_<title>.mp4` (or `test_even_clip_01_...` in test mode)
- `ai_clip_01_<title>.srt` … (matching subtitle files)
- `ai_clip_01_<title>.jpg` … (peak-moment preview thumbnails)
- `transcript.json` & `transcript.txt` (full timestamped **Whisper Speech-to-Text** transcript when speech is detected)
- `manifest.json` (source metadata, transcript metadata, per-second signal timeline, clip scores, reasons, selection mode, transcript source)

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Check FFmpeg, font, and Whisper availability |
| `POST` | `/api/upload` | Upload MP4 and start background clip generation |
| `GET` | `/api/jobs` | List active and saved output jobs |
| `GET` | `/api/jobs/{job_id}` | Poll job progress or fetch full completed `manifest.json` |
| `GET` | `/api/jobs/{job_id}/files/{filename}` | Stream/download an MP4, SRT, JPG, or JSON file |
| `GET` | `/api/jobs/{job_id}/download-all` | Download the entire output folder as a `.zip` |
| `DELETE` | `/api/jobs/{job_id}` | Remove a saved output folder |

## Environment Variables

- `AICLIP_UPLOAD_DIR` — Custom temp upload folder (default: `./uploads`)
- `AICLIP_OUTPUT_DIR` — Custom output folder (default: `./output`)
- `AICLIP_MAX_UPLOAD_MB` — Max MP4 upload size in MB (default: `500`)
- `AICLIP_WHISPER_MODEL` — Whisper model size (default: `base`)
- `AICLIP_ENABLE_WHISPER` — `auto` (default) or `false` to disable Whisper
- `AICLIP_FONT_PATH` — Custom TrueType font path if desired

## Running the Tests

```bash
pytest -v
```

The test suite generates real synthetic MP4 videos using FFmpeg and OpenCV, verifies that AI analysis picks actual audio/visual peaks (not evenly spaced windows), verifies honest fallback labeling on flat silent videos, verifies SRT/ASS subtitle and title generation, and tests the full FastAPI upload → process → download → ZIP → delete workflow.
