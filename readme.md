# AfterGlow — HACKSTAGE 2026 Concert Clipper

**Turn live-performance footage into social-ready edits, without starting from scratch.**

For the detailed engineering plan, see
[`hackstage_2026_implementation_plan.md`](hackstage_2026_implementation_plan.md).

## What the project does

AfterGlow is an AI-assisted editing tool for artists, managers, and social-media teams. Give it
concert footage and, optionally, a separate master audio track. It finds promising moments,
assembles vertical clip drafts, and gives a human editor a place to review, refine, and export them.

The goal is to make the first edit faster—not to replace the editor or automatically publish
anything. People remain in control of which cut to use and what to change.

## How it works

1. **Add footage.** Upload a concert video and optionally a cleaner master audio track. Add a short
   direction such as “focus on the crowd and stage lights.”
2. **Find useful moments.** The system makes a smaller working copy of the video, detects shots,
   and filters out many blurry, dark, or low-motion frames.
3. **Understand the music and visuals.** Audio analysis finds beats and a high-energy section.
   Gemini can label selected still frames with tags such as “crowd,” “artist close-up,” and
   “stage lights.”
4. **Create edit drafts.** The editing director combines strong shots with the music and creates
   five concepts: two beat-cut edits, two lyric-focused edits, and one continuous long-take edit.
5. **Review and export.** Preview the primary result, inspect selected shots, request a change in
   plain language, and export a ready-to-post video or an edit timeline for another editor.

The standard video output is vertical **9:16 (1080 × 1920)**. A subtle “AI-Assisted Edit” visual
badge and metadata are enabled by default.

## What the team can use

- **MP4:** a vertical clip ready for review or social posting.
- **FCPXML:** an editable timeline for Final Cut Pro and compatible NLE workflows, including
  DaVinci Resolve and Premiere Pro. In the desktop app, the FCPXML button under a clip saves it:
  same cuts, 9:16 crops and punch-ins, the song on its own audio lane, the hype cut sound on a
  second lane, and the lyrics as titles in the clip's font, size and colour. Media is linked by
  absolute path, so open it on the computer that made it.
- **Timeline JSON:** a portable edit recipe for custom tools and future integrations.
- **Prompt re-editing:** ask for a change such as faster cuts or a different caption; the system
  updates the edit without repeating the video analysis.

The backend creates five edit variants for each job and exposes them in its result. The current
dashboard focuses on the primary result rather than offering a dedicated variant selector.

## Current prototype notes

- The implemented backend upload flow is `POST /api/jobs`; each request starts one job.
- The frontend also contains multi-clip and additional style-preset controls that call
  `POST /api/batches`; that backend endpoint is not yet implemented. For a reliable end-to-end
  run, use the single-job POV Concert Cut or Kinetic Lyrics path.
- Gemini is optional for local testing. Without a Gemini key, deterministic fallbacks can still
  produce an edit, but AI visual tags and creative selections will be limited.
- This is a prototype. Review captions, shot choices, and exports before using them publicly.

## Run locally

### Requirements

- Python 3.11 or 3.12 recommended
- Node.js 20+
- `ffmpeg` and `ffprobe` available on `PATH`
- A Gemini API key for the full AI-assisted experience (optional for fallback testing)

### Backend

From the repository root:

```bash
cp .env.example .env
```

Add your `GEMINI_API_KEY` to `.env` to enable Gemini features. Then start the backend:

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r ../requirements.txt
uvicorn main:app --reload --port 8000
```

The API and interactive API docs are available at `http://localhost:8000` and
`http://localhost:8000/docs`.

### Frontend

In a second terminal, from the repository root:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api` and `/static` requests to the backend.

### If OpenTimelineIO fails to install

## Desktop app

A small native window for lyric clips: paste lyrics, pick a video, generate. It starts the
backend itself, so nothing else needs to be running.

```bash
cd backend && uv pip install -r ../requirements.txt && cd ..
backend/.venv/bin/python desktop/app.py              # macOS / Linux
backend\.venv\Scripts\python desktop\app.py          # Windows
backend/.venv/bin/python desktop/app.py <job_id>     # reopen a finished job's clips
```

Each video type has its own tab. The editor under the clips changes the selected clip's text
font (any font installed on the computer), size, colour and the active-word highlight (off by
default: every word in the text colour; on: the word being sung in the highlight colour). A
text change only redraws the text over the clip's `base_clean.mp4` (cut, cropped and graded,
kept next to `output.mp4`), so it takes ~1.5-2 s instead of a full render.

Video types:
- **Kinetic Lyrics** (`strategies/kinetic_lyrics.py`): a 7-15 s part of the song, cut on the
  beat, lyrics appearing word by word; an LLM picks the part and the shots.
- **Hype Beat** (`strategies/hype_beat.py`, built by `services/hype_engine.py`): ~7-15 s around
  one chorus stanza. 6-8 cuts of 0.2 s alternating wide / three-quarter shots of the artist, each
  cut (and the drop onto the close-up) hit with the sound effect from `sound_effects/`, then a
  close-up for the whole chorus stanza (every consecutive line until a section change or a pause
  over 1.5 s; lines are never cut) with the words appearing one by one (`red_impact` or
  `cyan_pop`), then a 3 s three-quarter hold, all over one continuous slice of the song. The
  close-up is the live footage when that moment is a clean close-up, else one or more close shots
  chained on a line boundary, a beat or between two words (never inside a word). Rule-based (no
  LLM). Choruses come from `[Chorus]`/`[Refren]` headers or, in unlabelled lyrics, from repeated
  lines and pairs of consecutive lines; parenthetical ad-libs like "(skrr, skrr)" are ignored
  when comparing lines.
- **Call to Action** (`strategies/cta.py`, built by `services/cta_engine.py`): 7.0-8.0 s over the
  loudest chorus (beat to beat), 3-5 cuts of ~1.5-2.5 s on the beat alternating wide stage,
  three-quarter and crowd shots (a shot where someone visibly sings only where it is the live,
  in-sync footage), one continuous slice of the song, no cut sound. On screen: only a CTA caption
  (one of the approved lines in `cta_engine.CTA_CAPTIONS`, a different one per clip; a prompt
  like `caption: ...` overrides it) and the AI badge, no lyrics. The caption is editable in the
  desktop editor with the font, size and colour (fast re-style). Rule-based (no LLM).

Close-up and three-quarter shots are cropped to 9:16 around the performer's face in the cut's
own window (`services/face_center.py`: YuNet face detection on 3 frames, the largest face, never
the gap between two people, median over the frames).

The hype cut sound: the first audio file in `sound_effects/` (`.mp3`, `.wav`, `.m4a`, `.ogg`,
or any file whose content is audio) or `HYPE_CUT_SFX=<path>`; without one, clips render without
it. It is mixed at the song's full level (`amix ... normalize=0`) with a peak limiter at 0.95.

Settings (`.env`): `VISION_PROVIDER=auto|qwen|gemini` picks what describes the shots (`auto`:
local Qwen3-VL on Apple silicon when at least `QWEN_MIN_FREE_GB` of memory is free, otherwise
Gemini; Qwen falls back to Gemini, Gemini to the shot tags). `CLIPS_PER_TYPE` sets clips per type.

**Adding a video type:** add a module to `backend/strategies/` defining `STRATEGY`, a subclass
of `strategies.base.Strategy` with a `score(segment)` and a `recipe` (see `kinetic_lyrics.py`).
It is found automatically: every song segment gets a score from it in the shared scoring pass
(`segments.json` in the job folder), and it gets its own clips and tab. `segment_kinds` picks
which segments it scores (`span`: 7-15 s runs of lines; `anchor`: the stanza (whole lines) a short edit
shows), and overriding `plan_clip(**ctx)` builds its own timeline instead of the beat grid.

Speed: after a 0.2 s audio extraction the job runs two branches in parallel (audio: beats ->
song map; video: proxy -> shots -> quality -> descriptions of the montage shots), joined where
the footage under the chosen song parts is described. Every job writes per-stage times
(`ingest`, `proxy`, `audio`, `vision`, `quality`, `song_map`, `footage_map`, `planner`,
`render`) and the wall-clock total (`wall`; parallel stages overlap) to `timings.json` and the
log. MMS and Demucs run on CUDA, then Apple MPS, then CPU (falling back to the CPU on GPU
errors). Clips render 2 at a time on machines with 24 GB+ RAM, 1 at a time otherwise, with the
hardware H.264 encoder when it works (`h264_videotoolbox` on macOS, `h264_nvenc` on NVIDIA;
`VIDEO_ENCODER=auto|videotoolbox|nvenc|x264`), else libx264.

Uses the system web engine via pywebview (WebKit on macOS, WebView2 on Windows, GTK/Qt on
Linux, which needs `pywebview[gtk]` or `pywebview[qt]`). The UI is `desktop/ui/`; the backend
endpoints it uses are in `backend/clips_api.py`.

## How the code is split

```bash
cd backend
grep -v '^opentimelineio' ../requirements.txt > /tmp/afterglow-requirements.txt
python -m pip install -r /tmp/afterglow-requirements.txt
```

This workaround does not edit the repository’s `requirements.txt`.

## Data and privacy

- Job files are kept locally in `workspace/{job_id}/`; this folder is Git-ignored.
- Video and audio analysis runs locally. When Gemini is enabled, selected still-frame contact
  sheets—not the raw video—are sent to Google for visual tagging. The director receives shot
  metadata rather than video.
- Whisper lyric transcription runs locally through `faster-whisper`. Its model files may be
  downloaded the first time lyric transcription is used.
- No training dataset is bundled. Demo footage is supplied separately; confirm its source and
  usage rights before sharing a public demo.

## Developer reference

### Project layout and ownership

| Dev | Main files | Responsibility |
| --- | --- | --- |
| 1 | `backend/services/ingest.py`, `audio_analyzer.py` | Proxy/audio preparation, beats, energy window, optional lyric timestamps |
| 2 | `backend/services/visual_segmenter.py`, `gemini_ranker.py` | Shot detection, image quality, visual tags and shot ranking |
| 3 | `backend/schemas.py`, `config.py`, `main.py`, `services/director.py` | Data contracts, API, job orchestration and edit decisions |
| 4 | `backend/services/renderer.py`, `exporters.py` | MP4 rendering, FCPXML and JSON export |
| 5 | `frontend/**` | Upload, progress, preview, timeline, re-edit and export interface |

`backend/schemas.py` is a shared contract. Coordinate with the team before changing it, and update
`frontend/src/api/types.ts` and fixtures together.

### Runtime files

Each job is stored under `workspace/{job_id}/`. Typical files include the original upload,
`proxy.mp4`, `audio.wav`, `audio_analysis.json`, `shots.json`, timelines, rendered videos, and
exports. Generated files are local runtime data, not source files to commit.

### API

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/api/jobs` | Upload a video, optional audio, template, and artist prompt |
| `GET` | `/api/jobs/{job_id}/status` | Check processing stage and progress |
| `GET` | `/api/jobs/{job_id}/result` | Get the primary edit, shot analysis, and variants |
| `POST` | `/api/jobs/{job_id}/reedit` | Re-edit with `{"prompt":"..."}`; optional `variant_id` targets a variant |
| `GET` | `/api/jobs/{job_id}/export/{mp4\|fcpxml\|json}` | Download an export; optional `variant_id` query parameter |
| `GET` | `/api/jobs/{job_id}/clips/{clip_id}/export/{fcpxml\|json}` | A desktop clip as FCPXML v1.10 or the JSON bundle |
| `GET` | `/api/health` | Check backend health and whether a Gemini key is configured |

### Tests

From the `backend/` directory, with the virtual environment active:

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
- YuNet face detector (OpenCV Zoo `face_detection_yunet_2023mar.onnx`, via OpenCV's
  `FaceDetectorYN`): centres the 9:16 crop on the performer's face (`services/face_center.py`)

**Open-source libraries**
- Backend: FastAPI, Uvicorn, Pydantic, python-multipart, python-dotenv, PySceneDetect,
  OpenCV, librosa, soundfile, NumPy, Pillow, faster-whisper, OpenTimelineIO, pytest,
  torch, transformers, mlx-vlm
- Media: FFmpeg
- Frontend: React, Vite, TypeScript, Tailwind CSS
- Font: Roboto Condensed (SIL Open Font License, `backend/assets/fonts/`), used for burned-in text

## AI and open-source disclosure (EU AI Act Art. 5.2)

Rendered videos include a subtle “AI-Assisted Edit” badge and metadata by default, supporting
disclosure under EU AI Act Art. 9.2.

### AI models

- **Google Gemini `gemini-3.5-flash-lite`** (via `google-genai`, configurable with `GEMINI_MODEL`):
  visual tagging from contact sheets, creative edit decisions, prompt-based re-editing, lyric-span
  and shot planning in the lyrics engine, and shot descriptions when `VISION_PROVIDER=gemini`.
- **Meta MMS forced aligner** (`MahmoudAshraf/mms-300m-1130-forced-aligner`, wav2vec2, via
  `transformers` + `torch`): times every word of the artist's lyric sheet over the whole song
  (`services/song_map.py`).
- **Demucs `htdemucs`** (Meta, via `demucs`): separates the vocals before lyric alignment.
- **Qwen3-VL-4B-Instruct** (4-bit MLX, `mlx-community/Qwen3-VL-4B-Instruct-4bit`, via `mlx-vlm`):
  local shot descriptions (subject, visible singing, shot size, mood, lighting) for the engine
  (`services/footage_map.py`).
- **Whisper** via `faster-whisper` (`base` by default, `WHISPER_MODEL`): local word-level lyric
  timestamps for the selected audio window in the 5-variant pipeline.
- **YuNet face detector** (OpenCV Zoo, `face_detection_yunet_2023mar.onnx`, MIT licence, via
  OpenCV's `FaceDetectorYN`; downloaded once to `~/.cache/afterglow-models/`, `FACE_MODEL_PATH`):
  locates the performer's face to centre the 9:16 crop of close-up and three-quarter shots and to
  check Gemini's subject position (`services/face_center.py`, `services/gemini_ranker.py`).

### Open-source software

- Backend: FastAPI, Uvicorn, Pydantic, python-multipart, python-dotenv, PySceneDetect, OpenCV,
  librosa, soundfile, NumPy, Pillow, faster-whisper, google-genai, pytest, torch, transformers,
  demucs, mlx-vlm.
- Desktop app: pywebview.
- Font: Roboto Condensed (SIL Open Font License, `backend/assets/fonts/`), the default burned-in
  text font; the desktop editor can switch to any font already installed on the computer.
- Export dependency: OpenTimelineIO is listed in `requirements.txt`, but the current FCPXML exporter
  does not import it and uses Python’s built-in XML library instead.
- Media: FFmpeg.
- Frontend: React, Vite, TypeScript, Tailwind CSS.

### Data

The repository does not include a training dataset. Any separately supplied test or demo footage
must be documented with its source and usage rights before public distribution.
