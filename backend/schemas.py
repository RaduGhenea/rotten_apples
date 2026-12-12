"""Canonical data contracts shared by every module.

[SHARED - LOCKED] Owner: Dev 3. Do NOT change these models without human approval
and a heads-up to the whole team: every service and the frontend
(frontend/src/api/types.ts) mirror these exact shapes.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SCHEMA_VERSION = "1.0.0"

TemplateName = Literal["pov_concert_cut", "kinetic_lyrics"]

ShotTag = Literal[
    "stage_fire",
    "stage_lights",
    "crowd",
    "artist_closeup",
    "artist_entry",
    "wide_stage",
    "silhouette",
    "unusable",
]

JobStage = Literal["ingest", "audio", "vision", "director", "render", "done", "error"]

ExportFormat = Literal["fcpxml", "json", "mp4"]


# --- Ingest (Dev 1) -----------------------------------------------------------


class VideoMeta(BaseModel):
    width: int
    height: int
    fps: float
    duration: float


# --- audio_analysis.json (Dev 1) ----------------------------------------------


class EnergyWindow(BaseModel):
    start: float
    end: float
    energy_score: float = Field(ge=0.0, le=1.0)


class Word(BaseModel):
    word: str
    start: float
    end: float


class AudioAnalysis(BaseModel):
    duration: float
    bpm: float
    beats: list[float]
    best_window: EnergyWindow
    words: list[Word] = Field(default_factory=list)


# --- shots.json (Dev 2) -------------------------------------------------------


class RawShot(BaseModel):
    """Output of visual_segmenter, before Gemini tagging."""

    shot_id: str
    start: float
    end: float
    sharpness: float
    motion: float
    keyframe_path: str


class Shot(RawShot):
    tags: list[ShotTag] = Field(default_factory=list)
    visual_energy: float = Field(default=5.0, ge=0.0, le=10.0)
    subject_x_center: float = Field(default=0.5, ge=0.0, le=1.0)
    composite_score: float = 0.0


class ShotsResult(BaseModel):
    video_width: int
    video_height: int
    fps: float
    shots: list[Shot]


# --- timeline.json (Dev 3 -> Dev 4, Dev 5) ------------------------------------


class TimelineAudio(BaseModel):
    source_file: str
    start: float
    end: float


class OverlayHook(BaseModel):
    text: str
    start: float
    end: float
    y_pos: float = Field(default=0.25, ge=0.0, le=1.0)


class LyricLine(BaseModel):
    text: str
    start: float
    end: float


class Clip(BaseModel):
    clip_id: str
    shot_id: str
    source_file: str
    in_sec: float
    out_sec: float
    timeline_start: float
    timeline_end: float
    crop_x: float = Field(default=0.5, ge=0.0, le=1.0)
    tags: list[ShotTag] = Field(default_factory=list)


class Timeline(BaseModel):
    job_id: str
    template: TemplateName
    aspect_ratio: Literal["9:16"] = "9:16"
    ai_disclosure_badge: bool = True
    audio: TimelineAudio
    overlay_hook: OverlayHook | None = None
    lyrics: list[LyricLine] = Field(default_factory=list)
    clips: list[Clip]


# --- API payloads (Dev 3 <-> Dev 5) -------------------------------------------


class JobCreated(BaseModel):
    job_id: str


class JobStatus(BaseModel):
    stage: JobStage
    progress: int = Field(ge=0, le=100)
    error: str | None = None


class ReeditRequest(BaseModel):
    prompt: str


class JobResult(BaseModel):
    timeline: Timeline
    shots: ShotsResult
    video_url: str
