"""Lyric clips API (used by the desktop app).

    POST /api/clips                          video + lyrics (text or file) -> job_id
    GET  /api/jobs/{id}/status               (main.py) progress while it runs
    GET  /api/jobs/{id}/clips                the finished clips, grouped by video type
    POST /api/jobs/{id}/clips/{clip}/style   change a clip's text font/size/colour/highlight (re-renders
                                             only the text over the clip's base_clean.mp4)
    GET  /api/jobs/{id}/clips/{clip}/export/{fcpxml|json}
                                             the clip as an editable timeline (FCPXML v1.10 for
                                             Final Cut / Resolve / Premiere, or the JSON bundle)
    GET  /api/fonts                          font families installed on this computer

Pipeline (two branches in parallel after a ~0.2 s audio extraction):

    audio.wav --+-- audio:  beats/energy -> song map (Demucs + MMS alignment)          --+
                +-- video:  proxy -> shots (+ Gemini tags) -> quality samples           |
                            -> footage map of the montage candidates (prefetch)         |
    join: footage map of the footage under the chosen song parts -> planner -> render  <+

Every clip is rendered into {job}/clips/{clip_id}/output.mp4 (+ base_clean.mp4 for fast
text-style changes, see renderer.restyle_timeline).
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import config
from schemas import JobStatus
from services import (audio_analyzer, exporters, gemini_ranker, ingest, moment_picker, renderer, song_map, system_fonts,
                      system_resources, text_overlay, timing, visual_segmenter)

log = logging.getLogger("clipper.clips")
router = APIRouter()

MAX_LYRICS_BYTES = 200_000
MAX_CLIPS = 6
_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")


class TextStyleOut(BaseModel):
    font_family: str
    size: int = Field(ge=24, le=240)
    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    # Colour the word being sung (off: every word in `color`). Defaults keep older
    # clips.json files and older clients valid.
    highlight_enabled: bool = False
    highlight_color: str = Field("#ffffff", pattern=r"^#[0-9a-fA-F]{6}$")
    # On-screen caption (Call to Action clips). None keeps the clip's current caption.
    caption: str | None = Field(None, max_length=300)


class ClipOut(BaseModel):
    clip_id: str
    type: str  # strategy id (video type)
    video_url: str
    start: float  # song seconds
    end: float
    duration: float
    style: str  # text preset
    text_style: TextStyleOut
    description: str
    lyrics: list[str]
    caption: str | None = None  # the on-screen caption (Call to Action clips); None: no caption
    version: int = 1  # bumped on every re-render (cache busting)


class TypeOut(BaseModel):
    id: str
    label: str


class ClipsOut(BaseModel):
    job_id: str
    types: list[TypeOut]
    clips: list[ClipOut]


_RENDER_LOCKS: dict[str, threading.Lock] = {}


def _write(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _status(job_id: str, stage: str, progress: int, error: str | None = None) -> None:
    st = JobStatus(stage=stage, progress=progress, error=error, error_stage=stage if error else None,
                   error_message=error)
    _write(config.job_dir(job_id) / "status.json", st.model_dump_json())


def _decode_lyrics(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1250"):  # cp1250: older Romanian .txt files
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise HTTPException(400, "Lyrics file must be plain text (UTF-8).")


def run_clips_pipeline(job_id: str) -> None:
    from services.kinetic_engine_job import make_clips, prefetch_footage  # heavy imports only when used

    d = config.job_dir(job_id)
    stage, progress = "ingest", 5
    wall0 = time.perf_counter()
    try:
        params = json.loads((d / "job.json").read_text(encoding="utf-8"))
        _status(job_id, stage, progress)
        timing.reset(d)
        src = str(d / "source.mp4")
        with timing.stage(d, "ingest"):
            ingest.extract_audio(src, str(d))

        def audio_branch():
            with timing.stage(d, "audio"):
                audio = audio_analyzer.analyze_audio(str(d / "audio.wav"), extract_lyrics=False)
            _write(d / "audio_analysis.json", audio.model_dump_json(indent=2))
            with timing.stage(d, "song_map"):
                song = song_map.build_song_map(str(d / "audio.wav"), params["lyrics"], audio.beats, str(d))
            return audio, song

        def video_branch():
            with timing.stage(d, "proxy"):
                ingest.make_proxy(src, str(d))
            _status(job_id, "vision", 30)
            with timing.stage(d, "vision"):
                raw_shots = visual_segmenter.segment_video(str(d / "proxy.mp4"), str(d))
                # VISION_PROVIDER=qwen: no Gemini tagging; Qwen's shot descriptions provide the tags.
                shots = gemini_ranker.rank_shots(raw_shots, str(d), "", use_gemini=config.VISION_PROVIDER != "qwen")
            _write(d / "shots.json", shots.model_dump_json(indent=2))
            with timing.stage(d, "quality"):
                quality = moment_picker.load_or_sample(str(d), list(shots.shots))
            with timing.stage(d, "footage_map"):
                prefetch_footage(d, shots, quality)
            return shots, quality

        stage, progress = "audio", 15
        _status(job_id, stage, progress)
        with ThreadPoolExecutor(max_workers=2) as pool:
            audio_job, video_job = pool.submit(audio_branch), pool.submit(video_branch)
            audio, song = audio_job.result()
            shots, quality = video_job.result()

        stage, progress = "director", 45
        _status(job_id, stage, progress)
        # footage_map (the rest) / planner timings are recorded inside make_clips
        clips = make_clips(job_id=job_id, job_dir=d, audio=audio, shots=shots, lyrics_text=params["lyrics"],
                           audio_source="source.mp4", has_master=False, count=params["count"],
                           song=song, quality=quality)

        from strategies import all_strategies

        stage, progress = "render", 70
        _status(job_id, stage, progress)
        done = 0
        progress_lock = threading.Lock()

        def render(clip) -> ClipOut:
            nonlocal done
            c_dir = d / "clips" / clip.clip_id
            c_dir.mkdir(parents=True, exist_ok=True)
            _write(c_dir / "timeline.json", clip.timeline.model_dump_json(indent=2))
            renderer.render_timeline(clip.timeline, str(c_dir))
            with progress_lock:
                done += 1
                _status(job_id, "render", 70 + round(28 * done / max(1, len(clips))))
            tl = clip.timeline
            return ClipOut(
                clip_id=clip.clip_id, type=clip.strategy, video_url=f"/static/{job_id}/clips/{clip.clip_id}/output.mp4",
                start=tl.audio.start, end=tl.audio.end, duration=round(tl.audio.end - tl.audio.start, 3),
                style=clip.style_preset, description=clip.plan.description,
                text_style=TextStyleOut(font_family=system_fonts.DEFAULT_FAMILY,
                                        size=text_overlay.lyric_size(clip.style_preset), color="#ffffff"),
                lyrics=[ln.text for ln in tl.lyrics],
                caption=tl.overlay_hook.text if tl.overlay_hook else None,
            )

        # 1 render at a time on <=16 GB machines (4K decoders), 2 from 24 GB.
        with timing.stage(d, "render"), ThreadPoolExecutor(max_workers=system_resources.render_workers()) as pool:
            out: list[ClipOut] = list(pool.map(render, clips))
        timing.set_wall(d, time.perf_counter() - wall0)
        log.info("Job %s stage timings:\n%s", job_id, timing.format_table(timing.load(d), timing.wall(d)))
        present = {c.type for c in out}
        types = [TypeOut(id=s.id, label=s.label) for s in all_strategies() if s.id in present]
        _write(d / "clips.json", ClipsOut(job_id=job_id, types=types, clips=out).model_dump_json(indent=2))
        _status(job_id, "done", 100)
    except Exception as exc:  # noqa: BLE001 - report every failure to the client
        log.exception("Clips pipeline failed at %s for job %s", stage, job_id)
        _status(job_id, "failed", progress, error=str(exc) or exc.__class__.__name__)


@router.post("/api/clips")
def create_clips(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(...),
    lyrics: str = Form(""),
    lyrics_file: UploadFile | None = File(None),
    count: int | None = Form(None),  # clips per video type; default config.CLIPS_PER_TYPE
) -> dict:
    if lyrics_file is not None and lyrics_file.filename:
        raw = lyrics_file.file.read(MAX_LYRICS_BYTES + 1)
        if len(raw) > MAX_LYRICS_BYTES:
            raise HTTPException(413, "Lyrics file is too large (max 200 KB).")
        lyrics = _decode_lyrics(raw)
    if not lyrics.strip():
        raise HTTPException(400, "Lyrics are required.")
    job_id = uuid.uuid4().hex[:12]
    d = config.job_dir(job_id)
    d.mkdir(parents=True)
    with (d / "source.mp4").open("wb") as f:
        shutil.copyfileobj(video.file, f)
    params = {"mode": "clips", "lyrics": lyrics, "count": max(1, min(MAX_CLIPS, count or config.CLIPS_PER_TYPE))}
    _write(d / "job.json", json.dumps(params, ensure_ascii=False, indent=2))
    _status(job_id, "ingest", 0)
    background_tasks.add_task(run_clips_pipeline, job_id)
    return {"job_id": job_id}


def _load_clips(job_id: str) -> tuple[Path, ClipsOut]:
    if not _ID_RE.fullmatch(job_id):
        raise HTTPException(404, "Unknown job")
    path = config.job_dir(job_id) / "clips.json"
    if not path.is_file():
        raise HTTPException(409, "Clips are not ready yet")
    return path, ClipsOut.model_validate_json(path.read_text(encoding="utf-8"))


@router.get("/api/jobs/{job_id}/clips", response_model=ClipsOut)
def get_clips(job_id: str) -> ClipsOut:
    return _load_clips(job_id)[1]


@router.get("/api/fonts")
def get_fonts() -> dict:
    return {"default": system_fonts.DEFAULT_FAMILY, "fonts": [family for family, _ in system_fonts.list_fonts()]}


@router.post("/api/jobs/{job_id}/clips/{clip_id}/style", response_model=ClipOut)
def set_clip_style(job_id: str, clip_id: str, body: TextStyleOut) -> ClipOut:
    font = system_fonts.font_path(body.font_family)
    if font is None:
        raise HTTPException(400, f"Font '{body.font_family}' is not installed")
    lock = _RENDER_LOCKS.setdefault(job_id, threading.Lock())
    with lock:
        path, data = _load_clips(job_id)
        clip = next((c for c in data.clips if c.clip_id == clip_id), None)
        if clip is None:
            raise HTTPException(404, "Unknown clip")
        c_dir = config.job_dir(job_id) / "clips" / clip_id
        _write(c_dir / "text_style.json", json.dumps({
            "font_path": font, "size": body.size, "color": body.color,
            "highlight_enabled": body.highlight_enabled, "highlight_color": body.highlight_color,
        }))
        from schemas import Timeline

        timeline = Timeline.model_validate_json((c_dir / "timeline.json").read_text(encoding="utf-8"))
        caption = (body.caption or "").strip()
        if body.caption is not None and timeline.overlay_hook is not None:
            if not caption:
                raise HTTPException(400, "Caption can't be empty")
            # Only the overlay changes: the fast re-style path still reuses base_clean.mp4.
            timeline.overlay_hook = timeline.overlay_hook.model_copy(update={"text": caption})
            _write(c_dir / "timeline.json", timeline.model_dump_json(indent=2))
        try:
            renderer.restyle_timeline(timeline, str(c_dir))
        except Exception as exc:  # noqa: BLE001
            log.exception("Re-render with new text style failed for %s/%s", job_id, clip_id)
            raise HTTPException(500, f"Render failed: {exc}") from exc
        clip.text_style = body.model_copy(update={"caption": None})
        if timeline.overlay_hook is not None:
            clip.caption = timeline.overlay_hook.text
        clip.version += 1
        _write(path, data.model_dump_json(indent=2))
        return clip


def export_clip(job_id: str, clip_id: str, fmt: str) -> Path:
    """Write the clip's export.fcpxml / export.json (from its current timeline and text style)
    into its folder and return the path."""
    if fmt not in ("fcpxml", "json") or not _ID_RE.fullmatch(clip_id):
        raise HTTPException(404, "Unknown export")
    _, data = _load_clips(job_id)
    if not any(c.clip_id == clip_id for c in data.clips):
        raise HTTPException(404, "Unknown clip")
    c_dir = config.job_dir(job_id) / "clips" / clip_id
    from schemas import Timeline

    timeline = Timeline.model_validate_json((c_dir / "timeline.json").read_text(encoding="utf-8"))
    with _RENDER_LOCKS.setdefault(job_id, threading.Lock()):
        if fmt == "fcpxml":
            return Path(exporters.export_fcpxml(timeline, str(c_dir)))
        return Path(exporters.export_json_bundle(timeline, str(c_dir)))


@router.get("/api/jobs/{job_id}/clips/{clip_id}/export/{fmt}")
def get_clip_export(job_id: str, clip_id: str, fmt: str) -> FileResponse:
    path = export_clip(job_id, clip_id, fmt)
    media = "application/xml" if fmt == "fcpxml" else "application/json"
    return FileResponse(path, media_type=media, filename=f"{clip_id}.{fmt}")
