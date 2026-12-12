# HACKSTAGE 2026 — Automated Artist UGC & Concert Clipper

Turns raw concert footage + a master audio track into 9:16 social-ready clips, with a prompt-based
re-edit loop and FCPXML / JSON export for NLE fallback. Full spec:
[`hackstage_2026_implementation_plan.md`](hackstage_2026_implementation_plan.md).

## Quick start

Requirements: Python 3.11 (or 3.12), Node 20+, `ffmpeg` on `PATH`, a Gemini API key.

```bash
cp .env.example .env            # add GEMINI_API_KEY

# Backend (http://localhost:8000, docs at /docs)
cd backend
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000

# Frontend (http://localhost:5173), in a second terminal
cd frontend
npm install
npm run dev
```

Vite proxies `/api` and `/static` to the backend, so the frontend needs no extra config.

Backend tests: `cd backend && pytest` (no Gemini key needed; tests use the fallbacks).

## Desktop app

A small native window for lyric clips: paste lyrics, pick a video, generate. It starts the
backend itself, so nothing else needs to be running.

```bash
cd backend && uv pip install -r requirements.txt -r ../desktop/requirements.txt && cd ..
backend/.venv/bin/python desktop/app.py              # macOS / Linux
backend\.venv\Scripts\python desktop\app.py          # Windows
backend/.venv/bin/python desktop/app.py <job_id>     # reopen a finished job's clips
```

Each video type has its own tab. The editor under the clips changes the selected clip's text
font (any font installed on the computer), size and colour, and re-renders that clip.

Settings (`.env`): `VISION_PROVIDER=auto|qwen|gemini` picks what describes the shots (`auto`:
local Qwen3-VL on Apple silicon when at least `QWEN_MIN_FREE_GB` of memory is free, otherwise
Gemini; Qwen falls back to Gemini, Gemini to the shot tags). `CLIPS_PER_TYPE` sets clips per type.

**Adding a video type:** add a module to `backend/strategies/` defining `STRATEGY`, a subclass
of `strategies.base.Strategy` with a `score(segment)` and a `recipe` (see `kinetic_lyrics.py`).
It is found automatically: every song segment gets a score from it in the shared scoring pass
(`segments.json` in the job folder), and it gets its own clips and tab.

Uses the system web engine via pywebview (WebKit on macOS, WebView2 on Windows, GTK/Qt on
Linux, which needs `pywebview[gtk]` or `pywebview[qt]`). The UI is `desktop/ui/`; the backend
endpoints it uses are in `backend/clips_api.py`.

## How the code is split

Every service starts as a **stub with the final signature** that returns mock data from
`backend/fixtures/`. So the whole pipeline (upload → status → result → re-edit → export) runs
end to end from the first hour. Each dev replaces only their own stubs.

| Dev | Owns | Contract |
| --- | --- | --- |
| 1 | `backend/services/ingest.py`, `audio_analyzer.py` | `VideoMeta`, `AudioAnalysis` → `audio_analysis.json` |
| 2 | `backend/services/visual_segmenter.py`, `gemini_ranker.py` | `RawShot`, `ShotsResult` → `shots.json` |
| 3 | `backend/schemas.py`, `config.py`, `main.py`, `services/director.py` | `Timeline` → `timeline.json`, API |
| 4 | `backend/services/renderer.py`, `exporters.py` | `output.mp4`, `export.fcpxml`, `export.json` |
| 5 | `frontend/**` | `frontend/src/api/types.ts` mirrors `schemas.py` |

**`backend/schemas.py` is locked.** Change it only with team agreement, and update
`frontend/src/api/types.ts` and `backend/fixtures/*.json` in the same commit.

Runtime artifacts go to `workspace/{job_id}/` (git-ignored): `source.mp4`, `proxy.mp4`,
`audio.wav`, `audio_analysis.json`, `shots.json`, `timeline.json`, `output.mp4`, `export.fcpxml`,
plus `job.json` (upload params) and `status.json` (pipeline stage).

### API

| Method | Path | Notes |
| --- | --- | --- |
| POST | `/api/jobs` | multipart: `video`, optional `audio`, `template`, `artist_prompt` |
| GET | `/api/jobs/{id}/status` | `{stage, progress, error}` |
| GET | `/api/jobs/{id}/result` | `{timeline, shots, video_url}` |
| POST | `/api/jobs/{id}/reedit` | `{"prompt": "..."}` → same shape as result |
| GET | `/api/jobs/{id}/export/{fcpxml\|json\|mp4}` | file download |
| GET | `/api/health` | sanity check, also reports whether the Gemini key is set |

## AI Disclosure (EU AI Act Art. 5.2)

Every rendered MP4 carries an "AI-Assisted Edit" badge and metadata tag (on by default,
`ai_disclosure_badge` in `timeline.json`).

**AI models**
- Google Gemini `gemini-3.5-flash-lite` (via `google-genai`): shot tagging, timeline generation, re-edit
- Meta MMS forced aligner (`MahmoudAshraf/mms-300m-1130-forced-aligner`, wav2vec2, via
  `transformers` + `torch`): times every word of the artist's full lyric sheet over the song
  (`services/song_map.py`), used by the lyrics x footage engine when lyrics are provided
- Qwen3-VL-4B-Instruct (4-bit MLX, `mlx-community/Qwen3-VL-4B-Instruct-4bit`, via `mlx-vlm`):
  runs locally and describes every shot (subject, visible singing, shot size, mood, lighting)
  for the engine's planner (`services/footage_map.py`)
- OpenAI Whisper via `faster-whisper` (`base` by default, `WHISPER_MODEL`): lyric word timestamps;
  pasted lyrics are aligned to its timings (`services/lyrics_align.py`)

**Open-source libraries**
- Backend: FastAPI, Uvicorn, Pydantic, python-multipart, python-dotenv, PySceneDetect,
  OpenCV, librosa, soundfile, NumPy, Pillow, faster-whisper, OpenTimelineIO, pytest,
  torch, transformers, mlx-vlm
- Media: FFmpeg
- Frontend: React, Vite, TypeScript, Tailwind CSS
- Font: Roboto Condensed (SIL Open Font License, `backend/assets/fonts/`), used for burned-in text

**Datasets**
- TODO: list any test footage / audio used and its license.

> Keep this section current: anyone who adds a dependency or model adds it here.
