# HACKSTAGE 2026 — Automated Artist UGC & Concert Clipper
**Agent-Ready Implementation Specification & 5-Person Parallel Execution Plan**

---

## 1. System Overview & Locked Stack

This system ingests raw concert/artist footage and a master audio track, segments and ranks visual moments using deterministic signal processing + **Gemini API**, generates a canonical Edit Decision List (`timeline.json`), renders 9:16 social-ready MP4s, supports a prompt-based re-edit loop, and exports **FCPXML** + **JSON** for human NLE fallback (Premiere Pro, DaVinci Resolve, Final Cut, or custom editor adapters).

### Locked Tech Stack
* **Backend:** Python 3.11+, FastAPI, Uvicorn, Pydantic v2, `ThreadPoolExecutor` / `BackgroundTasks`
* **Media & Audio:** `ffmpeg` (CLI via `subprocess`), `scenedetect`, `opencv-python-headless`, `librosa`, `faster-whisper` (optional for lyric template)
* **AI / VLM:** `google-genai` SDK (`gemini-2.5-flash` for contact-sheet vision tagging, hook generation, and EDL/prompt mutation)
* **Fallback Export:** `opentimelineio` (or direct FCPXML v1.10 template generator) + canonical `timeline.json`
* **Frontend:** React (Vite + TypeScript) + Tailwind CSS
* **Storage:** Local filesystem `/workspace/{job_id}/` (zero database setup overhead; state persisted as JSON files per job)

### Hackathon Rule Constraints (Mandatory)
* **Deadline:** Sunday, Dec 13, 2026, **10:00 EET** (hard cutoff; freeze code at 08:30).
* **Intermediate Evaluation:** Working end-to-end demo must be visible on screen by **Saturday 18:00**.
* **EU AI Act Compliance (Art. 9.2):** All rendered MP4s must include a toggleable/default subtle `"AI-Assisted Edit"` metadata tag/badge.
* **AI Disclosure (Art. 5.2):** `README.md` must list all open-source libraries, datasets, and AI models used.

---

## 2. Repository Structure

All 5 developers work in a single monorepo with strict folder ownership to prevent merge conflicts.

```text
hackstage-clipper/
├── backend/
│   ├── main.py                  # [Dev 3] FastAPI app, routes, job state manager
│   ├── schemas.py               # [SHARED - LOCK AT HOUR 1] Pydantic models for all JSON contracts
│   ├── config.py                # [Dev 3] Env vars (GEMINI_API_KEY, workspace paths)
│   ├── services/
│   │   ├── ingest.py            # [Dev 1] Proxy generation (480p), WAV extraction
│   │   ├── audio_analyzer.py    # [Dev 1] librosa beat/drop detection + faster-whisper lyrics
│   │   ├── visual_segmenter.py  # [Dev 2] PySceneDetect + 2s sub-slicing + OpenCV blur/motion filter
│   │   ├── gemini_ranker.py     # [Dev 2] 4x4 contact-sheet builder + Gemini Vision tagging + scoring
│   │   ├── director.py          # [Dev 3] Gemini EDL generator + prompt re-edit mutator
│   │   ├── renderer.py          # [Dev 4] FFmpeg 9:16 vertical renderer (POV + Kinetic Lyrics)
│   │   └── exporters.py         # [Dev 4] FCPXML (.fcpxml) + JSON bundle exporter
│   └── requirements.txt
├── frontend/                    # [Dev 5] Vite + React + TypeScript + Tailwind
│   ├── src/
│   │   ├── api/client.ts
│   │   ├── components/
│   │   │   ├── UploadPanel.tsx
│   │   │   ├── TimelineHeatmap.tsx
│   │   │   ├── VideoPreview.tsx
│   │   │   ├── PromptEditor.tsx
│   │   │   └── ExportModal.tsx
│   │   └── App.tsx
└── workspace/                   # Git-ignored runtime job artifacts
    └── {job_id}/
        ├── source.mp4
        ├── proxy.mp4
        ├── audio.wav
        ├── audio_analysis.json
        ├── shots.json
        ├── timeline.json
        ├── output.mp4
        └── export.fcpxml
```

---

## 3. Canonical Data Contracts (`backend/schemas.py`)

**CRITICAL FOR AGENTS:** Do not alter these schemas without updating `schemas.py` and notifying all modules. Every service reads/writes these exact JSON structures so teams can develop with mock JSON files in parallel from Hour 1.

### 3.1 `audio_analysis.json` (Output of Dev 1)
```json
{
  "duration": 184.5,
  "bpm": 128.0,
  "beats": [0.46, 0.93, 1.40, 1.87],
  "best_window": {
    "start": 42.10,
    "end": 54.80,
    "energy_score": 0.94
  },
  "words": [
    { "word": "came", "start": 42.15, "end": 42.40 },
    { "word": "out", "start": 42.42, "end": 42.68 }
  ]
}
```

### 3.2 `shots.json` (Output of Dev 2)
```json
{
  "video_width": 1920,
  "video_height": 1080,
  "fps": 30.0,
  "shots": [
    {
      "shot_id": "s_001",
      "start": 12.0,
      "end": 14.0,
      "sharpness": 0.85,
      "motion": 0.72,
      "tags": ["artist_closeup", "stage_lights"],
      "visual_energy": 8.5,
      "subject_x_center": 0.5,
      "composite_score": 0.84,
      "keyframe_path": "workspace/{job_id}/keyframes/s_001.jpg"
    }
  ]
}
```

### 3.3 `timeline.json` (Output of Dev 3, Input to Dev 4 & Dev 5)
```json
{
  "job_id": "abc123",
  "template": "pov_concert_cut",
  "aspect_ratio": "9:16",
  "ai_disclosure_badge": true,
  "audio": {
    "source_file": "source.mp4",
    "start": 42.10,
    "end": 54.80
  },
  "overlay_hook": {
    "text": "this song would go platinum in the 2000s",
    "start": 0.0,
    "end": 4.5,
    "y_pos": 0.25
  },
  "lyrics": [
    { "text": "came out tonight", "start": 0.5, "end": 1.8 }
  ],
  "clips": [
    {
      "clip_id": "c_01",
      "shot_id": "s_001",
      "source_file": "source.mp4",
      "in_sec": 12.0,
      "out_sec": 13.4,
      "timeline_start": 0.0,
      "timeline_end": 1.4,
      "crop_x": 0.5,
      "tags": ["artist_closeup", "stage_lights"]
    }
  ]
}
```

### 3.4 FastAPI Endpoints (`backend/main.py`)
* `POST /api/jobs` — Multipart upload (`video`, optional `audio`, `template`, `artist_prompt`). Returns `{ "job_id": "..." }`.
* `GET /api/jobs/{job_id}/status` — Returns `{ "stage": "ingest|audio|vision|director|render|done|error", "progress": 0-100 }`.
* `GET /api/jobs/{job_id}/result` — Returns `timeline.json`, `shots.json` summary, and `/static/{job_id}/output.mp4`.
* `POST /api/jobs/{job_id}/reedit` — Body: `{ "prompt": "more crowd shots, faster cuts" }`. Mutates `timeline.json`, re-renders `output.mp4`, returns updated timeline + video URL.
* `GET /api/jobs/{job_id}/export/{format}` — `format` in `["fcpxml", "json", "mp4"]`. Returns downloadable file.

---

## 4. 5-Person Parallel Work Split (Agent Task Specs)

### Dev 1: Ingest, Proxy & Audio Intelligence
**Owned Files:** `backend/services/ingest.py`, `backend/services/audio_analyzer.py`

**Agent Instructions:**
1. **`ingest.py`:**
   * Implement `create_proxies(source_path: str, job_dir: str) -> dict`.
   * Run FFmpeg via `subprocess.run`:
     * Generate `proxy.mp4`: `480p` height (`scale=-2:480`), `15fps`, `-preset ultrafast`, `-crf 28`.
     * Extract `audio.wav`: `22050Hz`, mono (`-ac 1 -ar 22050`). If a separate master audio track is uploaded, extract `audio.wav` from that instead.
   * Return video metadata (`width`, `height`, `fps`, `duration`) via `ffprobe`.
2. **`audio_analyzer.py`:**
   * Implement `analyze_audio(wav_path: str, extract_lyrics: bool = False) -> AudioAnalysis`.
   * Use `librosa.load` + `librosa.beat.beat_track` to extract `bpm` and `beats` (list of timestamps in seconds).
   * Compute RMS energy (`librosa.feature.rms`) with a sliding 12–15 second window to find `best_window` (highest sustained energy/chorus drop).
   * If `extract_lyrics=True`, run `faster-whisper` (`tiny` or `base` model, `word_timestamps=True`) on the `best_window` slice only (keeps runtime under 3 seconds).
   * Save output to `workspace/{job_id}/audio_analysis.json`.

**Acceptance Criteria:** Processes a 3-minute 1080p video into proxy + `audio_analysis.json` in `< 10 seconds`.

---

### Dev 2: Visual Segmentation & Gemini Contact-Sheet Ranker
**Owned Files:** `backend/services/visual_segmenter.py`, `backend/services/gemini_ranker.py`

**Agent Instructions:**
1. **`visual_segmenter.py`:**
   * Implement `segment_video(proxy_path: str, job_dir: str) -> list[RawShot]`.
   * Run `PySceneDetect` (`ContentDetector(threshold=27.0)`) on `proxy.mp4`.
   * **Sub-slicing rule:** Any detected scene longer than `4.0s` must be split into `2.0s` sub-windows (handles continuous handheld concert footage).
   * For each shot, extract the middle keyframe via OpenCV (`cv2.VideoCapture`), compute Laplacian variance (`sharpness`), and frame-diff magnitude (`motion`).
   * Filter out the bottom 40% blurriest/static shots before sending to Gemini. Save surviving keyframes to `workspace/{job_id}/keyframes/{shot_id}.jpg`.
2. **`gemini_ranker.py`:**
   * Implement `rank_shots(shots: list[RawShot], job_dir: str, user_focus: str) -> ShotsResult`.
   * **Contact-Sheet Packing:** Using Pillow (`PIL`), stitch surviving keyframes into `4x4` grid images (16 shots per image, `1280x720` total) with a bright red ID label (`s_001`, `s_002`...) burned into the top-left corner of each tile.
   * Call `google-genai` (`gemini-2.5-flash`) with the contact sheets and `response_mime_type="application/json"`.
   * Prompt Gemini to return for each `shot_id`: `tags` (from `["stage_fire", "stage_lights", "crowd", "artist_closeup", "artist_entry", "wide_stage", "silhouette", "unusable"]`), `visual_energy` (1–10), and `subject_x_center` (0.0–1.0 for smart vertical cropping).
   * Compute deterministic `composite_score`:
     `0.40 * (visual_energy / 10) + 0.30 * sharpness_norm + 0.30 * motion_norm`.
   * Save sorted results to `workspace/{job_id}/shots.json`.

**Acceptance Criteria:** Tags and ranks 30–60 shots using `<= 4` Gemini API calls in `< 8 seconds` with valid JSON output.

---

### Dev 3: Director LLM, Prompt Re-Edit Loop & FastAPI Orchestrator
**Owned Files:** `backend/schemas.py`, `backend/config.py`, `backend/main.py`, `backend/services/director.py`

**Agent Instructions:**
1. **`schemas.py` & `main.py`:**
   * Lock Pydantic models matching Section 3 in Hour 1.
   * Build FastAPI endpoints (`POST /api/jobs`, `GET /status`, `GET /result`, `POST /reedit`, `GET /export/{format}`).
   * Serve `/workspace` via `StaticFiles` with CORS enabled for `localhost:5173`.
   * Orchestrate the pipeline asynchronously in `BackgroundTasks`, updating a `status.json` file at each stage.
2. **`director.py`:**
   * Implement `generate_timeline(audio: AudioAnalysis, shots: ShotsResult, template: str, user_prompt: str) -> Timeline`.
   * Filter `audio.beats` to those inside `audio.best_window`. Group beats into cut intervals (every 2 or 4 beats = `0.8s–1.8s` per clip).
   * Pass the top 25 ranked shots (metadata only, no images) + beat intervals + template type (`pov_concert_cut` or `kinetic_lyrics`) to `gemini-2.5-flash` with strict JSON schema output matching `Timeline`.
   * Gemini selects the shot sequence (matching high-energy shots to beat drops, no duplicate consecutive shots) and writes a native TikTok `overlay_hook.text`.
   * Implement `mutate_timeline(current_timeline: Timeline, shots: ShotsResult, edit_prompt: str) -> Timeline`: sends current `timeline.json` + available `shots.json` + user's natural-language tweak (e.g., *"swap clip 2 for stage fire, change caption to..."*) to Gemini and returns a mutated `timeline.json` in `< 3 seconds` without re-running video analysis.

**Acceptance Criteria:** Full pipeline orchestration works end-to-end; `/reedit` mutates `timeline.json` cleanly in `< 3 seconds`.

---

### Dev 4: FFmpeg 9:16 Renderer & Fallback Exporters (FCPXML + JSON)
**Owned Files:** `backend/services/renderer.py`, `backend/services/exporters.py`

**Agent Instructions:**
1. **`renderer.py`:**
   * Implement `render_timeline(timeline: Timeline, job_dir: str) -> str`.
   * Build a deterministic FFmpeg command (or two-step clip trim + concat) that reads from `source.mp4` using `in_sec` and `out_sec`:
     * Smart 9:16 crop centered on `clip.crop_x`: `crop=ih*9/16:ih:max(0\,min(iw-ih*9/16\,iw*CROP_X-ih*9/32)):0,scale=1080:1920`.
     * Overlay the audio slice from `timeline.audio.start` to `timeline.audio.end`.
     * **Template 1 (`pov_concert_cut`):** Burn `overlay_hook.text` using FFmpeg `drawtext` (white bold sans-serif, black border `borderw=3`, centered at `y=h*0.25`, wrapped to max 28 chars/line).
     * **Template 2 (`kinetic_lyrics`):** Generate an `.ass` subtitle file from `timeline.lyrics` with word-by-word reveal timing and burn via `ass=` filter.
     * **EU AI Act Badge:** If `ai_disclosure_badge=True`, draw subtle bottom-right text `"AI-Assisted Edit"` (`fontsize=20`, `fontcolor=white@0.6`).
   * Use `-preset veryfast -crf 23` so a 15-second 9:16 clip renders in `< 6 seconds`.
2. **`exporters.py`:**
   * Implement `export_fcpxml(timeline: Timeline, job_dir: str) -> str`:
     * Generate valid **FCPXML v1.10** (either via `opentimelineio` or a clean `xml.etree.ElementTree` builder) containing `<resources>` (asset refs to `source.mp4` and audio), `<sequence>` (1080x1920 vertical format), `<spine>` with exact frame-aligned `<asset-clip>` cuts, and `<title>` nodes for the POV hook/lyrics.
     * Verify the generated `.fcpxml` opens without errors in DaVinci Resolve or Premiere Pro.
   * Implement `export_json_bundle(timeline: Timeline, job_dir: str) -> str`:
     * Export canonical `timeline.json` cleanly formatted with schema version metadata so any downstream editor adapter (CapCut/Premiere/web) can consume it.

**Acceptance Criteria:** 15-second 9:16 MP4 renders in `< 6 seconds` with crisp audio sync and readable captions; `.fcpxml` imports cleanly into an NLE.

---

### Dev 5: Frontend Dashboard & Human-in-the-Loop UI
**Owned Files:** `frontend/**`

**Agent Instructions:**
1. **Upload & Config (`UploadPanel.tsx`):**
   * Drag-and-drop video upload + optional separate audio track.
   * Template selector (`POV Concert Cut` vs `Kinetic Lyric Reveal`) + optional vibe/focus input (e.g., *"focus on stage fire and crowd"*).
   * Live progress bar polling `GET /api/jobs/{job_id}/status` every 1.5s.
2. **Visual Telemetry (`TimelineHeatmap.tsx`):**
   * Render a horizontal timeline bar showing all detected shots colored by `composite_score`, with hover tooltips showing Gemini's tags (`stage_fire`, `crowd`, `artist_closeup`) and sharpness/energy scores.
   * Highlight which shots were selected for the final cut—this proves the AI's "editorial brain" to the jury.
3. **Preview & Prompt Re-Edit (`VideoPreview.tsx`, `PromptEditor.tsx`):**
   * 9:16 phone-frame HTML5 video player showing `output.mp4`.
   * Prompt input box (*"Make cuts faster, swap opening for artist entry, change hook text to..."*) calling `POST /api/jobs/{job_id}/reedit` and refreshing the video player.
   * Clickable clip list below the timeline showing each cut's timestamps and tags.
4. **Human Fallback Export (`ExportModal.tsx`):**
   * Three prominent export buttons:
     * **Download MP4 (Ready to Post)**
     * **Open in NLE — Export FCPXML** (Premiere Pro / DaVinci Resolve / Final Cut)
     * **Export Timeline JSON** (Universal EDL for custom/CapCut adapters)

**Acceptance Criteria:** Clean dark-mode studio UI; zero console errors; handles upload -> live progress -> preview -> prompt re-edit -> FCPXML/JSON download in one tab.

---

## 5. 24-Hour Execution Schedule

| Time Window | Milestone | Action |
| :--- | :--- | :--- |
| **Sat 10:00 – 11:30** | **Contract Lock** | Dev 3 commits `schemas.py` + mock JSON fixtures. All 5 devs initialize folders and verify FFmpeg + `GEMINI_API_KEY` locally. |
| **Sat 11:30 – 16:00** | **Parallel Build** | All 5 devs build their services independently against the mock JSON contracts. |
| **Sat 16:00 – 18:00** | **Integration #1 (MVP)** | Wire Dev 1 $\rightarrow$ Dev 2 $\rightarrow$ Dev 3 $\rightarrow$ Dev 4 $\rightarrow$ Dev 5. **Goal:** Working ugly end-to-end demo ready for the *Intermediate Evaluation Team* floor walk. |
| **Sat 18:00 – 02:00** | **Core Polish** | Tune Gemini contact-sheet prompts, refine 9:16 smart crop + kinetic lyrics, test Prompt Re-Edit loop, verify `.fcpxml` import in DaVinci/Premiere. |
| **Sun 02:00 – 07:00** | **Stability & Edge Cases** | Test with 3 different concert videos (dark lighting, handheld, multi-cam). Add fallback handling if Gemini rate-limits. |
| **Sun 07:00 – 08:30** | **Demo Prep** | Pre-load a 2-minute test concert clip on the demo laptop for `< 15s` live stage execution. Record a 90s backup video of the working app. |
| **Sun 08:30 – 09:45** | **Code Freeze & Submit** | Freeze `main`. Complete `README.md` with mandatory Art. 5.2 AI/library disclosures. Grant repo read access to Organizer accounts. Submit before **10:00**. |

---

## 6. Agent Execution Rules (Paste into Agent System Prompt)

1. **Strict Scope:** Only modify files assigned to your Dev role. Never alter `backend/schemas.py` without explicit human approval.
2. **Deterministic Fallbacks:** Wrap all Gemini API calls in `try/except` with 1 retry and a deterministic fallback (e.g., if Gemini Vision fails, fall back to OpenCV sharpness+motion ranking) so the pipeline never crashes during a live demo.
3. **Subprocess Safety:** Always pass FFmpeg arguments as a Python `list[str]` (never `shell=True`), log `stderr` on non-zero exit codes, and overwrite outputs with `-y`.
4. **No Heavy Blocking:** Never load full 4K videos into RAM with OpenCV; always run analysis on `proxy.mp4` and only reference `source.mp4` inside FFmpeg trim/render commands.