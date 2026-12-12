"""FastAPI app, routes and job orchestration. Owner: Dev 3.

Run from backend/:  uvicorn main:app --reload --port 8000
"""

import json
import logging
import os
import re
import shutil
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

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
)
from services import audio_analyzer, director, exporters, gemini_ranker, ingest, renderer, visual_segmenter

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("clipper")

TERMINAL_STAGES = ("done", "error")


def _recover_interrupted_jobs() -> None:
    """Pipelines run in this process; after a restart (or --reload) unfinished jobs would poll forever."""
    for status_file in config.WORKSPACE_DIR.glob("*/status.json"):
        try:
            status = JobStatus.model_validate_json(status_file.read_text())
        except Exception:
            continue
        if status.stage not in TERMINAL_STAGES:
            _atomic_write(
                status_file,
                JobStatus(stage="error", progress=100, error="Interrupted by a server restart. Please upload again.")
                .model_dump_json(),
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


# --- job state helpers (state lives as JSON files in workspace/{job_id}/) -----


_JOB_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")


def _job_dir(job_id: str) -> Path:
    if not _JOB_ID_RE.fullmatch(job_id):  # blocks "..", which would point outside the workspace
        raise HTTPException(404, f"Unknown job {job_id}")
    d = config.job_dir(job_id)
    if not d.is_dir():
        raise HTTPException(404, f"Unknown job {job_id}")
    return d


def _atomic_write(path: Path, text: str) -> None:
    """Write via temp file + rename, so concurrent readers (status polling, /result,
    /export) never see a half-written or empty JSON file."""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _set_status(job_id: str, stage: JobStage, progress: int, error: str | None = None) -> None:
    status = JobStatus(stage=stage, progress=progress, error=error)
    _atomic_write(config.job_dir(job_id) / "status.json", status.model_dump_json())


def _write(path: Path, model) -> None:
    _atomic_write(path, model.model_dump_json(indent=2))


def _read_status(d: Path) -> JobStatus:
    return JobStatus.model_validate_json((d / "status.json").read_text())


# One re-edit at a time per job (mutate + render rewrite the same files).
_reedit_locks: dict[str, threading.Lock] = {}
_reedit_locks_guard = threading.Lock()


def _reedit_lock(job_id: str) -> threading.Lock:
    with _reedit_locks_guard:
        return _reedit_locks.setdefault(job_id, threading.Lock())


def _video_url(job_id: str) -> str:
    return f"/static/{job_id}/output.mp4"


# --- pipeline -----------------------------------------------------------------


def run_pipeline(job_id: str) -> None:
    d = config.job_dir(job_id)
    params = json.loads((d / "job.json").read_text())
    try:
        _set_status(job_id, "ingest", 5)
        ingest.create_proxies(str(d / "source.mp4"), str(d), params.get("audio_path"))

        _set_status(job_id, "audio", 20)
        audio = audio_analyzer.analyze_audio(
            str(d / "audio.wav"),
            extract_lyrics=params["template"] == "kinetic_lyrics",
            lyrics_text=params.get("lyrics") or None,
        )
        _write(d / "audio_analysis.json", audio)

        _set_status(job_id, "vision", 40)
        raw_shots = visual_segmenter.segment_video(str(d / "proxy.mp4"), str(d))
        shots = gemini_ranker.rank_shots(raw_shots, str(d), params.get("artist_prompt", ""))
        _write(d / "shots.json", shots)

        _set_status(job_id, "director", 65)
        audio_path = params.get("audio_path")
        timeline = director.generate_timeline(
            audio,
            shots,
            params["template"],
            params.get("artist_prompt", ""),
            job_id=job_id,
            audio_source=Path(audio_path).name if audio_path else "source.mp4",
            job_dir=str(d),
        )
        _write(d / "timeline.json", timeline)

        _set_status(job_id, "render", 80)
        renderer.render_timeline(timeline, str(d))

        _set_status(job_id, "done", 100)
    except Exception as exc:  # keep the server alive for the demo
        log.exception("Pipeline failed for job %s", job_id)
        _set_status(job_id, "error", 100, str(exc))


# --- routes -------------------------------------------------------------------


@app.post("/api/jobs", response_model=JobCreated)
def create_job(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(...),
    audio: UploadFile | None = File(None),
    template: TemplateName = Form("pov_concert_cut"),
    artist_prompt: str = Form(""),
    lyrics: str = Form(""),  # optional pasted song lyrics, used to time the kinetic lyric reveal
) -> JobCreated:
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
    if _read_status(d).stage != "done":
        raise HTTPException(409, "Job not finished yet")
    return JobResult(
        timeline=Timeline.model_validate_json((d / "timeline.json").read_text()),
        shots=ShotsResult.model_validate_json((d / "shots.json").read_text()),
        video_url=_video_url(job_id),
    )


@app.post("/api/jobs/{job_id}/reedit", response_model=JobResult)
def reedit(job_id: str, body: ReeditRequest) -> JobResult:
    d = _job_dir(job_id)
    if _read_status(d).stage != "done":
        raise HTTPException(409, "Job not finished yet")
    lock = _reedit_lock(job_id)
    if not lock.acquire(blocking=False):
        raise HTTPException(409, "A re-edit is already running for this job")
    try:
        timeline = Timeline.model_validate_json((d / "timeline.json").read_text())
        shots = ShotsResult.model_validate_json((d / "shots.json").read_text())
        audio = AudioAnalysis.model_validate_json((d / "audio_analysis.json").read_text())

        new_timeline = director.mutate_timeline(timeline, shots, body.prompt, audio=audio, job_dir=str(d))
        # Render first: if it fails, the previous timeline.json stays consistent with output.mp4.
        try:
            renderer.render_timeline(new_timeline, str(d))
        except Exception as exc:
            log.exception("Re-render failed for job %s", job_id)
            raise HTTPException(500, f"Render failed: {exc}") from exc
        _write(d / "timeline.json", new_timeline)
        return JobResult(timeline=new_timeline, shots=shots, video_url=_video_url(job_id))
    finally:
        lock.release()


@app.get("/api/jobs/{job_id}/export/{fmt}")
def export(job_id: str, fmt: ExportFormat) -> FileResponse:
    d = _job_dir(job_id)
    if _read_status(d).stage != "done":
        raise HTTPException(409, "Job not finished yet")
    timeline = Timeline.model_validate_json((d / "timeline.json").read_text())
    if fmt == "fcpxml":
        path = exporters.export_fcpxml(timeline, str(d))
    elif fmt == "json":
        path = exporters.export_json_bundle(timeline, str(d))
    else:
        path = str(d / "output.mp4")
    if not Path(path).exists():
        raise HTTPException(404, f"{fmt} export not available yet")
    return FileResponse(path, filename=f"{job_id}{Path(path).suffix}")


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "gemini_key_set": bool(config.GEMINI_API_KEY)}

