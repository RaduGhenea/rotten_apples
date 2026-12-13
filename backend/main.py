"""FastAPI app, routes and 5-variant job orchestration.

Run from backend/:  uvicorn main:app --reload --port 8000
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
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import TypeAdapter

import config
from schemas import (
    AudioAnalysis,
    ExportFormat,
    JobCreated,
    JobResult,
    JobStage,
    JobStatus,
    ReeditRequest,
    ShotsResult,
    TemplateName,
    Timeline,
    VariantResult,
)
from services import (audio_analyzer, director, exporters, gemini_ranker, ingest, renderer, system_resources, timing,
                      visual_segmenter)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("clipper")

TERMINAL_STAGES = ("done", "failed", "error")
_VARIANTS_ADAPTER = TypeAdapter(list[VariantResult])
_JOB_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")


def _atomic_write(path: Path, text: str) -> None:
    """Write via temp sibling file + os.replace so concurrent readers never see partial JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _recover_interrupted_jobs() -> None:
    """Mark unfinished in-process jobs as error after a server restart so clients don't poll forever."""
    for status_file in config.WORKSPACE_DIR.glob("*/status.json"):
        try:
            status = JobStatus.model_validate_json(status_file.read_text())
        except Exception:
            continue
        if status.stage not in TERMINAL_STAGES:
            msg = "Interrupted by a server restart. Please upload again."
            _atomic_write(
                status_file,
                JobStatus(
                    stage="error",
                    progress=100,
                    error=msg,
                    error_stage=status.stage,
                    error_message=msg,
                    warnings=status.warnings,
                ).model_dump_json(),
            )
            log.warning("Marked interrupted job %s as error", status_file.parent.name)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _recover_interrupted_jobs()
    yield


app = FastAPI(title="HACKSTAGE Clipper", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=config.WORKSPACE_DIR), name="static")

from clips_api import router as clips_router  # noqa: E402 - lyric clips API (desktop app)

app.include_router(clips_router)


# --- job state helpers (state lives as JSON files in workspace/{job_id}/) -----


def _job_dir(job_id: str) -> Path:
    if not _JOB_ID_RE.fullmatch(job_id):
        raise HTTPException(404, f"Unknown job {job_id}")
    d = config.job_dir(job_id)
    if not d.is_dir():
        raise HTTPException(404, f"Unknown job {job_id}")
    return d


def _set_status(
    job_id: str,
    stage: JobStage,
    progress: int,
    error: str | None = None,
    *,
    error_stage: str | None = None,
    error_message: str | None = None,
    warnings: list[str] | None = None,
) -> None:
    status = JobStatus(
        stage=stage,
        progress=max(0, min(100, progress)),
        error=error,
        error_stage=error_stage,
        error_message=error_message,
        warnings=warnings or [],
    )
    _atomic_write(config.job_dir(job_id) / "status.json", status.model_dump_json())


def _write(path: Path, model) -> None:
    _atomic_write(path, model.model_dump_json(indent=2))


def _write_variants(d: Path, variants: list[VariantResult]) -> None:
    _atomic_write(d / "variants.json", _VARIANTS_ADAPTER.dump_json(variants, indent=2).decode("utf-8"))


def _read_variants(d: Path) -> list[VariantResult]:
    p = d / "variants.json"
    if not p.is_file():
        return []
    return _VARIANTS_ADAPTER.validate_json(p.read_bytes())


def _read_status(d: Path) -> JobStatus:
    return JobStatus.model_validate_json((d / "status.json").read_text())


_reedit_locks: dict[str, threading.Lock] = {}
_reedit_locks_guard = threading.Lock()


def _reedit_lock(job_id: str) -> threading.Lock:
    with _reedit_locks_guard:
        return _reedit_locks.setdefault(job_id, threading.Lock())


def _video_url(job_id: str, variant_id: str | None = None) -> str:
    if variant_id:
        return f"/static/{job_id}/variants/{variant_id}/output.mp4"
    return f"/static/{job_id}/output.mp4"


def _export_url(job_id: str, fmt: ExportFormat, variant_id: str) -> str:
    return f"/api/jobs/{job_id}/export/{fmt}?variant_id={variant_id}"


def _primary_index(variants: list[VariantResult], preferred_template: str) -> int:
    if preferred_template in ("kinetic_lyrics", "kinetic_lyric"):
        for idx, v in enumerate(variants):
            if v.variant_type == "kinetic_lyric":
                return idx
    elif preferred_template == "long_take_pov":
        for idx, v in enumerate(variants):
            if v.variant_type == "long_take_pov":
                return idx
    return 0


def _mirror_primary_to_root(d: Path, primary: VariantResult) -> None:
    """Mirror the primary variant's artifacts at root `workspace/{job_id}/` for backwards compatibility."""
    v_dir = d / "variants" / primary.variant_id
    _write(d / "timeline.json", primary.timeline)
    for fname in ("output.mp4", "export.fcpxml", "export.json"):
        src = v_dir / fname
        dst = d / fname
        if src.is_file():
            shutil.copy2(src, dst)


# --- pipeline -----------------------------------------------------------------


def _render_single_variant(job_id: str, d: Path, spec: director.VariantPlanSpec) -> VariantResult:
    v_dir = d / "variants" / spec.variant_id
    v_dir.mkdir(parents=True, exist_ok=True)
    _write(v_dir / "timeline.json", spec.timeline)
    renderer.render_timeline(spec.timeline, str(v_dir))
    exporters.export_fcpxml(spec.timeline, str(v_dir))
    exporters.export_json_bundle(spec.timeline, str(v_dir))
    return VariantResult(
        variant_id=spec.variant_id,
        variant_type=spec.variant_type,
        label=spec.label,
        style_preset=spec.style_preset,
        warning=spec.warning,
        timeline=spec.timeline,
        video_url=_video_url(job_id, spec.variant_id),
        fcpxml_url=_export_url(job_id, "fcpxml", spec.variant_id),
        json_url=_export_url(job_id, "json", spec.variant_id),
    )


def run_pipeline(job_id: str) -> None:
    d = config.job_dir(job_id)
    current_stage = "ingest"
    current_progress = 5
    warnings: list[str] = []

    try:
        params = json.loads((d / "job.json").read_text())

        current_stage, current_progress = "ingest", 5
        _set_status(job_id, "ingest", current_progress)
        timing.reset(d)
        wall0 = time.perf_counter()
        src = str(d / "source.mp4")
        with timing.stage(d, "ingest"):
            ingest.extract_audio(src, str(d), params.get("audio_path"))

        # Two independent branches after the ~0.2 s audio extraction: Whisper / beats on
        # audio.wav, and proxy -> shots -> Gemini tags on the video.
        def audio_branch():
            with timing.stage(d, "audio"):
                return audio_analyzer.analyze_audio(
                    str(d / "audio.wav"),
                    extract_lyrics=True,
                    # Optional pasted lyrics: Whisper only times them (see services/lyrics_align.py).
                    lyrics_text=params.get("lyrics") or None,
                )

        def video_branch():
            with timing.stage(d, "proxy"):
                ingest.make_proxy(src, str(d))
            with timing.stage(d, "vision"):
                raw_shots = visual_segmenter.segment_video(str(d / "proxy.mp4"), str(d))
                return gemini_ranker.rank_shots(raw_shots, str(d), params.get("artist_prompt", ""))

        current_stage, current_progress = "audio", 20
        _set_status(job_id, "audio", current_progress)
        with ThreadPoolExecutor(max_workers=2) as pool:
            audio_job, video_job = pool.submit(audio_branch), pool.submit(video_branch)
            audio = audio_job.result()
            warnings.extend(audio.warnings)
            _write(d / "audio_analysis.json", audio)
            current_stage, current_progress = "vision", 40
            _set_status(job_id, "vision", current_progress, warnings=warnings)
            shots = video_job.result()
        _write(d / "shots.json", shots)

        current_stage, current_progress = "director", 65
        _set_status(job_id, "director", current_progress, warnings=warnings)
        audio_path = params.get("audio_path")
        audio_source = Path(audio_path).name if audio_path else "source.mp4"
        specs = director.generate_variants(
            audio=audio,
            shots=shots,
            user_prompt=params.get("artist_prompt", ""),
            job_id=job_id,
            audio_source=audio_source,
            job_dir=str(d),
        )
        lyrics_text = params.get("lyrics") or ""
        if lyrics_text.strip():
            # Full lyrics given: the lyrics x footage engine makes the two kinetic variants.
            try:
                from services.kinetic_engine_job import kinetic_variants

                engine_specs = kinetic_variants(
                    job_id=job_id, job_dir=d, audio=audio, shots=shots, lyrics_text=lyrics_text,
                    audio_source=audio_source, has_master=bool(audio_path),
                    user_prompt=params.get("artist_prompt", ""),
                )
                by_id = {sp.variant_id: sp for sp in engine_specs}
                specs = [by_id.get(sp.variant_id, sp) for sp in specs]
            except Exception as exc:  # noqa: BLE001 - keep the director's kinetic variants
                log.exception("Lyrics engine failed for job %s; using director kinetic variants", job_id)
                warnings.append(f"Lyrics engine unavailable ({exc}); used the basic lyric edit.")
        for spec in specs:
            if spec.warning and spec.warning not in warnings:
                warnings.append(spec.warning)

        current_stage, current_progress = "render", 72
        _set_status(job_id, "render", current_progress, warnings=warnings)
        total_specs = max(1, len(specs))
        rendered = 0
        render_lock = threading.Lock()

        def render_one(sp: director.VariantPlanSpec) -> VariantResult:
            nonlocal rendered
            result = _render_single_variant(job_id, d, sp)
            with render_lock:
                rendered += 1
                _set_status(job_id, "render", 72 + round(25 * rendered / total_specs), warnings=warnings)
            return result

        # 1 render at a time on <=16 GB machines (4K decoders), 2 from 24 GB; order is kept.
        with timing.stage(d, "render"), ThreadPoolExecutor(max_workers=system_resources.render_workers()) as pool:
            variants: list[VariantResult] = list(pool.map(render_one, specs))
        current_progress = 97
        timing.set_wall(d, time.perf_counter() - wall0)
        log.info("Job %s stage timings:\n%s", job_id, timing.format_table(timing.load(d), timing.wall(d)))

        _write_variants(d, variants)
        primary = variants[_primary_index(variants, params.get("template", "pov_concert_cut"))]
        _mirror_primary_to_root(d, primary)

        _set_status(job_id, "done", 100, warnings=warnings)
    except Exception as exc:
        log.exception("Pipeline failed at stage '%s' for job %s", current_stage, job_id)
        err_msg = str(exc) or exc.__class__.__name__
        _set_status(
            job_id,
            "failed",
            current_progress,
            error=f"[{current_stage}] {err_msg}",
            error_stage=current_stage,
            error_message=err_msg,
            warnings=warnings,
        )


# --- routes -------------------------------------------------------------------


MAX_LYRICS_BYTES = 200_000


def _read_lyrics_file(upload: UploadFile) -> str:
    """Decode an uploaded lyrics file. UTF-8 first (with or without BOM), then the Windows
    Central European code page that older Romanian .txt files often use."""
    raw = upload.file.read(MAX_LYRICS_BYTES + 1)
    if len(raw) > MAX_LYRICS_BYTES:
        raise HTTPException(413, "Lyrics file is too large (max 200 KB).")
    for encoding in ("utf-8-sig", "cp1250"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise HTTPException(400, "Lyrics file must be plain text (UTF-8).")


@app.post("/api/jobs", response_model=JobCreated)
def create_job(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(...),
    audio: UploadFile | None = File(None),
    template: TemplateName = Form("pov_concert_cut"),
    artist_prompt: str = Form(""),
    lyrics: str = Form(""),  # optional pasted song lyrics, used to time the kinetic lyric reveal
    lyrics_file: UploadFile | None = File(None),  # or the same as a .txt/.lrc file (wins over `lyrics`)
) -> JobCreated:
    if lyrics_file is not None and lyrics_file.filename:
        lyrics = _read_lyrics_file(lyrics_file)
    job_id = uuid.uuid4().hex[:12]
    d = config.job_dir(job_id)
    d.mkdir(parents=True)

    with (d / "source.mp4").open("wb") as f:
        shutil.copyfileobj(video.file, f)

    audio_path = None
    if audio is not None and audio.filename:
        suffix = Path(audio.filename).suffix or ".wav"
        audio_path = str(d / f"master_audio{suffix}")
        with open(audio_path, "wb") as f:
            shutil.copyfileobj(audio.file, f)

    params = {"template": template, "artist_prompt": artist_prompt, "audio_path": audio_path, "lyrics": lyrics}
    _atomic_write(d / "job.json", json.dumps(params, indent=2))
    _set_status(job_id, "ingest", 0)

    background_tasks.add_task(run_pipeline, job_id)
    return JobCreated(job_id=job_id)


@app.get("/api/jobs/{job_id}/status", response_model=JobStatus)
def get_status(job_id: str) -> JobStatus:
    return _read_status(_job_dir(job_id))


@app.get("/api/jobs/{job_id}/result", response_model=JobResult)
def get_result(job_id: str) -> JobResult:
    d = _job_dir(job_id)
    status = _read_status(d)
    if status.stage != "done":
        raise HTTPException(409, f"Job not finished yet (stage={status.stage})")
    variants = _read_variants(d)
    timeline = Timeline.model_validate_json((d / "timeline.json").read_text())
    shots = ShotsResult.model_validate_json((d / "shots.json").read_text())
    video_url = variants[0].video_url if not (d / "output.mp4").is_file() and variants else _video_url(job_id)
    return JobResult(
        timeline=timeline,
        shots=shots,
        video_url=video_url,
        variants=variants,
        warnings=status.warnings,
    )


@app.post("/api/jobs/{job_id}/reedit", response_model=JobResult)
def reedit(job_id: str, body: ReeditRequest) -> JobResult:
    d = _job_dir(job_id)
    status = _read_status(d)
    if status.stage != "done":
        raise HTTPException(409, "Job not finished yet")
    lock = _reedit_lock(job_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(409, "A re-edit is already running for this job")
    try:
        shots = ShotsResult.model_validate_json((d / "shots.json").read_text())
        audio = AudioAnalysis.model_validate_json((d / "audio_analysis.json").read_text())
        variants = _read_variants(d)

        target_idx: int | None = None
        if variants:
            if body.variant_id:
                target_idx = next(
                    (i for i, v in enumerate(variants) if v.variant_id == body.variant_id),
                    None,
                )
                if target_idx is None:
                    raise HTTPException(404, f"Unknown variant_id '{body.variant_id}'")
            else:
                target_idx = 0

        if target_idx is not None:
            target_variant = variants[target_idx]
            v_dir = d / "variants" / target_variant.variant_id
            v_dir.mkdir(parents=True, exist_ok=True)
            new_timeline = director.mutate_timeline(
                target_variant.timeline, shots, body.prompt, audio=audio, job_dir=str(d)
            )
            try:
                renderer.render_timeline(new_timeline, str(v_dir))
                exporters.export_fcpxml(new_timeline, str(v_dir))
                exporters.export_json_bundle(new_timeline, str(v_dir))
            except Exception as exc:
                log.exception("Re-render failed for job %s variant %s", job_id, target_variant.variant_id)
                raise HTTPException(500, f"Render failed: {exc}") from exc

            _write(v_dir / "timeline.json", new_timeline)
            updated_variant = target_variant.model_copy(
                update={"timeline": new_timeline, "warning": new_timeline.warning}
            )
            variants[target_idx] = updated_variant
            _write_variants(d, variants)
            _mirror_primary_to_root(d, updated_variant)
            return JobResult(
                timeline=new_timeline,
                shots=shots,
                video_url=updated_variant.video_url,
                variants=variants,
                warnings=status.warnings,
            )

        timeline = Timeline.model_validate_json((d / "timeline.json").read_text())
        new_timeline = director.mutate_timeline(timeline, shots, body.prompt, audio=audio, job_dir=str(d))
        try:
            renderer.render_timeline(new_timeline, str(d))
        except Exception as exc:
            log.exception("Re-render failed for job %s", job_id)
            raise HTTPException(500, f"Render failed: {exc}") from exc
        _write(d / "timeline.json", new_timeline)
        return JobResult(
            timeline=new_timeline,
            shots=shots,
            video_url=_video_url(job_id),
            variants=[],
            warnings=status.warnings,
        )
    finally:
        lock.release()


@app.get("/api/jobs/{job_id}/export/{fmt}")
def export(
    job_id: str,
    fmt: ExportFormat,
    variant_id: str | None = Query(default=None),
) -> FileResponse:
    d = _job_dir(job_id)
    if _read_status(d).stage != "done":
        raise HTTPException(409, "Job not finished yet")

    target_dir = d
    file_prefix = job_id

    if variant_id:
        if not _JOB_ID_RE.fullmatch(variant_id):
            raise HTTPException(404, f"Unknown variant '{variant_id}' for job {job_id}")
        v_dir = d / "variants" / variant_id
        if not v_dir.is_dir() or not (v_dir / "timeline.json").is_file():
            raise HTTPException(404, f"Unknown variant '{variant_id}' for job {job_id}")
        target_dir = v_dir
        file_prefix = f"{job_id}_{variant_id}"

    timeline = Timeline.model_validate_json((target_dir / "timeline.json").read_text())
    if fmt == "fcpxml":
        fcpxml_file = target_dir / "export.fcpxml"
        path = str(fcpxml_file) if fcpxml_file.is_file() else exporters.export_fcpxml(timeline, str(target_dir))
    elif fmt == "json":
        json_file = target_dir / "export.json"
        path = str(json_file) if json_file.is_file() else exporters.export_json_bundle(timeline, str(target_dir))
    else:
        path = str(target_dir / "output.mp4")

    if not Path(path).exists():
        raise HTTPException(404, f"{fmt} export not available yet")
    return FileResponse(path, filename=f"{file_prefix}{Path(path).suffix}")


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "gemini_key_set": bool(config.GEMINI_API_KEY)}
