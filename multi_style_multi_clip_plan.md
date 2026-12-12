# HACKSTAGE 2026 — Phase 2 Expansion Plan
**Multi-Style Video Presets & Multi-Clip Generation (Full Live Show Support)**

> [!IMPORTANT]
> **Demo Safety Rule:** Keep `main` working for the **Saturday 18:00** intermediate floor-walk first. Implement these changes on a feature branch (or behind backward-compatible defaults in `schemas.py`) so single-clip `pov_concert_cut` and `kinetic_lyrics` never break.

---

## 1. Shared Data Contract Updates (`backend/schemas.py` & `frontend/src/api/types.ts`)

Owner: **Dev 3** (with team sign-off). All new fields use defaults so existing fixtures and tests remain valid.

```python
StylePreset = Literal[
    "pov_front_row",
    "trap_hype",
    "motivational",
    "melancholic",
    "kinetic_lyric_drop",
    "festival_drop",
    "retro_vhs",
    "raw_backstage",
    "noir_bw",
    "crowd_anthem",
]
```

### Key Contract Additions
1. **`AudioAnalysis` (Dev 1 → Dev 3):**
   - Keep `best_window: EnergyWindow` (primary peak, backward-compatible).
   - Add `top_windows: list[EnergyWindow] = Field(default_factory=list)` — Top `N` (e.g. `3–5`) non-overlapping 12–15s energy peaks spaced at least `45–60s` apart across the full show.
2. **`Timeline` (Dev 3 → Dev 4, Dev 5):**
   - Add `style_preset: StylePreset = "pov_front_row"`.
   - Add `label: str = ""` (e.g. `"Clip 1 — Trap Drop @ 14:20"`).
3. **Multi-Clip Job API (`main.py` + `types.ts`):**
   - `POST /api/jobs`: accept `style_presets: list[StylePreset]` (or comma-separated `presets`, default `["pov_front_row"]`) and `clip_count: int = Form(1)` (`1–5`).
   - Option A (Recommended — zero pipeline rewrite): A batch upload returns `{ "batch_id": "...", "job_ids": ["j1", "j2", "j3"] }`, where each `job_id` runs as a standard independent job sharing a symlinked `source.mp4` + `proxy.mp4` (or windowed proxy) in `workspace/`.
   - Option B (Single-job multi-output): `JobResult` adds `variants: list[JobResultItem] = []` alongside the primary `timeline` and `video_url`.

---

## 2. Per-Developer Goals & File Ownership

### Dev 1: Multi-Peak Audio Windowing & Long-Show Fast Ingest
**Owned Files:** `backend/services/ingest.py`, `backend/services/audio_analyzer.py`

1. **Audio-First Long-Show Optimization (`ingest.py`):**
   - Extract `audio.wav` first (even a 60-minute video extracts audio in `< 5s`).
   - Handle silent source videos gracefully (skip `0:a:0` extraction if no audio stream exists instead of failing at 5%).
   - Add optional `window_range: tuple[float, float] | None` to `create_proxies(...)` so for 1-hour shows, `proxy.mp4` only transcodes a `45–60s` slice around each selected energy peak instead of an entire 60-minute 1080p file.
2. **Top-N Peak Detection (`audio_analyzer.py`):**
   - Implement `find_top_windows(audio, sr, count=3, min_gap_sec=60.0) -> list[EnergyWindow]` using RMS energy + onset strength.
   - Support style-aware window scoring (e.g., bass/sub-bass energy peaks for `trap_hype` / `festival_drop`; vocal/mid-range sustained energy for `motivational` / `melancholic`).
   - Run `faster-whisper` only on windows whose assigned preset needs lyrics.

**Acceptance Criteria:** Extracts audio + top 3 non-overlapping windows from a 45-minute concert MP4 in `< 12 seconds`.

---

### Dev 2: Windowed Shot Segmentation & Style-Aware Scoring
**Owned Files:** `backend/services/visual_segmenter.py`, `backend/services/gemini_ranker.py`

1. **Windowed / Multi-Segment Scanning (`visual_segmenter.py`):**
   - Accept optional `start_sec` / `end_sec` (or scan the sliced `proxy.mp4`) so 1-hour shows never produce 1,000+ raw shots.
   - Keep `MAX_GEMINI_SHOTS = 64` per clip window, preserving fast keyframe seeking.
2. **Expanded Tagging & Mood Signals (`gemini_ranker.py`):**
   - Ensure Gemini's contact-sheet prompt reliably surfaces mood/energy attributes needed by presets (`stage_fire`, `crowd`, `silhouette`, `artist_entry`, `wide_stage`, `artist_closeup`).
   - Keep `<= 4` parallel Gemini calls per window with deterministic OpenCV fallback.

**Acceptance Criteria:** Segments and ranks shots for a 45–60s concert window in `< 8 seconds` regardless of total show length.

---

### Dev 3: Style-Aware Director, Multi-Job Orchestrator & `schemas.py`
**Owned Files:** `backend/schemas.py`, `backend/config.py`, `backend/main.py`, `backend/services/director.py`

1. **Contract Lock (`schemas.py`):**
   - Add `StylePreset` enum/literal and `style_preset` field on `Timeline` (default `"pov_front_row"`).
   - Add `top_windows` to `AudioAnalysis`.
2. **Preset Pacing & Shot Selection (`director.py`):**
   - Map each of the 10 presets to:
     - **Beat pace** (e.g., `1–2` beats / `0.4–0.8s` for `trap_hype` & `festival_drop`; `4–8` beats / `1.8–3.2s` for `motivational` & `melancholic`).
     - **Preferred `ShotTag` weights** (e.g., `stage_fire`/`crowd` for Trap; `artist_entry`/`wide_stage` for Motivational; `silhouette`/`stage_lights` for Melancholic).
     - **Prompt tone** for Gemini's `hook_text` (hype uppercase/lowercase, motivational quote, emotional line, or sing-along).
   - Update `mutate_timeline(...)` so `/reedit` can also switch presets via natural language (e.g. *"switch to melancholic style"*).
3. **Parallel Multi-Clip Batch Route (`main.py`):**
   - Add `POST /api/batches` (or extend `POST /api/jobs` with `clip_count` + `style_presets`).
   - Run audio analysis once, pick `clip_count` distinct windows, and fan out `ThreadPoolExecutor` / `BackgroundTasks` across the generated clips (each reusing existing `/status`, `/result`, `/reedit`, `/export/{format}` endpoints).

**Acceptance Criteria:** One upload with `clip_count=3` generates 3 distinct, beat-synced `timeline.json` edits (each with its own style & peak moment) in `< 15 seconds`.

---

### Dev 4: Multi-Style FFmpeg Rendering Engine & Preset Exports
**Owned Files:** `backend/services/renderer.py`, `backend/services/exporters.py`

1. **10-Preset Visual & Motion Engine (`renderer.py`):**
   - Build a `STYLE_PROFILES` table mapping `timeline.style_preset` to fast, single-pass FFmpeg filter chains (`< 3s` render target, avoiding slow `zoompan`):
     - **Motion:** Impact zoom-punch + decaying shake on cuts (`trap_hype`, `festival_drop`); smooth Ken Burns drift (`motivational`, `melancholic`); blurred 9:16 background fill for `wide_stage` shots (`motivational`, `crowd_anthem`).
     - **Transitions & Beat Hits:** `xfade` micro-whip/glitch (`trap_hype`, `festival_drop`); smooth dissolves / fade-to-black (`motivational`, `melancholic`, `noir_bw`); beat-synced exposure flash (`beats` from `audio_analysis.json`).
     - **Color Grading:** Crushed contrast + split-tone + grain (`trap_hype`, `retro_vhs`); warm desaturated gold (`motivational`); cool blue/purple (`melancholic`); monochrome (`noir_bw`).
     - **Typography (`.ass` / `drawtext`):** Pop-in uppercase words (`trap_hype`), centered fade-in quotes (`motivational`), soft lower lyrics (`melancholic`), karaoke highlight (`kinetic_lyric_drop`).
   - Keep the 4-level fallback (`full` → `no_text` → `plain` → `video_only`) and atomic `os.replace()` output swap intact.
2. **Exporter Support (`exporters.py`):**
   - Include `style_preset` in `export.json` metadata and `<note>` / project name in `export.fcpxml`.
   - *(Optional)* Add `export_batch_zip(...)` to download all generated clips + FCPXMLs in one archive.

**Acceptance Criteria:** Renders any of the 10 presets in `< 4 seconds` for a 15s clip with clean audio fade, crisp typography, and zero fallback regressions.

---

### Dev 5: Style Picker UI & Multi-Clip Gallery Dashboard
**Owned Files:** `frontend/**`

1. **Style Preset Selector (`UploadPanel.tsx`):**
   - Replace the 2-option toggle with a visual grid/pills of the **10 style presets** (showing short vibe tags like *"0.5s cuts · Zoom punch"* or *"Slow · Warm quote"*).
   - Allow **multi-select** when generating multiple clips, plus a **Clip Count slider (`1–5`)** for long concert uploads.
2. **Multi-Clip Switcher / Gallery (`App.tsx`, `VideoPreview.tsx`):**
   - When a batch returns `N` clips, show a **Clip Tabs / Carousel strip** (*"Clip 1 · Trap Drop"*, *"Clip 2 · Lyric Chorus"*, *"Clip 3 · Motivational"*).
   - Clicking a clip loads its `VideoPreview`, `TimelineHeatmap`, `PromptEditor` (for per-clip `/reedit`), and `ExportModal` buttons (`MP4`, `FCPXML`, `JSON`).
   - Poll status for all active child jobs and show per-clip progress bars.

**Acceptance Criteria:** User can drop a long video, pick 3 styles, watch all 3 clips render live, switch between them, re-edit any single clip via prompt, and export any of them without page reload.

---

## 3. Recommended Execution Order

```mermaid
flowchart LR
    A["1. Lock schemas.py & types.ts<br/>(Dev 3 + Dev 5)"] --> B["2. Build 10 Style Profiles<br/>(Dev 4 in renderer.py)"]
    A --> C["3. Top-N Peaks + Windowed Ingest<br/>(Dev 1 + Dev 2)"]
    A --> D["4. Preset Pacing & Batch Route<br/>(Dev 3 in director.py + main.py)"]
    B --> E["5. Multi-Clip Gallery & Style UI<br/>(Dev 5)"]
    C --> D
    D --> E
```

1. **First:** Lock `StylePreset` and `top_windows` in `schemas.py` / `types.ts`.
2. **Parallel Build:** Dev 4 builds the 10 style profiles in `renderer.py` (testable standalone via `dev4_preview.py`); Dev 1+2 add multi-window slicing; Dev 3 adds preset pacing + `/api/batches`; Dev 5 adds the style picker + clip tabs.
3. **Integration:** Test with one 5-minute multi-song clip first, then benchmark on a 45-minute full concert recording.
