"""Canonical data contracts shared by every module.

Mirrored in frontend/src/api/types.ts. Keep backwards compatibility with single-timeline
fields (`JobResult.timeline`, `JobResult.video_url`) while exposing all 5 generated variants
(`JobResult.variants`) and structured pipeline error telemetry (`error_stage`, `error_message`).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SCHEMA_VERSION = "1.1.0"

VariantType = Literal["beat_cut", "kinetic_lyric", "long_take_pov"]

TemplateName = Literal[
    "pov_concert_cut",
    "kinetic_lyrics",
    "beat_cut",
    "kinetic_lyric",
    "long_take_pov",
]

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

JobStage = Literal["ingest", "audio", "vision", "director", "render", "done", "failed", "error"]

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
    """start/end in source time: absolute seconds in the song, even if Whisper ran on a slice."""

    word: str
    start: float
    end: float


class AudioAnalysis(BaseModel):
    duration: float
    bpm: float
    beats: list[float]
    best_window: EnergyWindow
    words: list[Word] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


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
#
# TIME BASES (important for sync):
#   - Source time (absolute seconds in a media file): TimelineAudio.start/end,
#     Clip.in_sec/out_sec, and AudioAnalysis.beats/words/best_window.
#   - Timeline time (seconds in the rendered output, 0 = TimelineAudio.start):
#     Clip.timeline_start/timeline_end, OverlayHook.start/end, LyricLine.start/end.
#
# Rendering (Dev 4): slice the master audio from TimelineAudio.start for the exact summed clip
# duration, and burn the hook / kinetic .ass lyrics on the concatenated video stream.


class TimelineAudio(BaseModel):
    """Audio slice in source time. Its start is timeline time 0."""

    source_file: str  # file in the job dir: "source.mp4" or "master_audio.<ext>"
    start: float
    end: float


class OverlayHook(BaseModel):
    """Caption overlay. start/end in timeline time."""

    text: str
    start: float
    end: float
    y_pos: float = Field(default=0.25, ge=0.0, le=1.0)


class LyricLine(BaseModel):
    """One lyric line. start/end in timeline time (already shifted by TimelineAudio.start)."""

    text: str
    start: float
    end: float


class Clip(BaseModel):
    """One cut. in_sec/out_sec in source time; timeline_start/end in timeline time.
    out_sec - in_sec == timeline_end - timeline_start."""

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
    style_preset: str = "default"
    warning: str | None = None
    audio: TimelineAudio
    overlay_hook: OverlayHook | None = None
    lyrics: list[LyricLine] = Field(default_factory=list)
    clips: list[Clip]
    # Timeline seconds where the renderer layers the cut sound effect (hype_beat build-up cuts
    # and the drop onto the close-up). Empty = no sound effects (every other template).
    sfx_timestamps: list[float] = Field(default_factory=list)


# --- API payloads (Dev 3 <-> Dev 5) -------------------------------------------


class JobCreated(BaseModel):
    job_id: str


class JobStatus(BaseModel):
    stage: JobStage
    progress: int = Field(ge=0, le=100)
    error: str | None = None
    error_stage: str | None = None
    error_message: str | None = None
    warnings: list[str] = Field(default_factory=list)


class ReeditRequest(BaseModel):
    prompt: str
    variant_id: str | None = None


class VariantResult(BaseModel):
    variant_id: str
    variant_type: VariantType
    label: str
    style_preset: str = "default"
    warning: str | None = None
    timeline: Timeline
    video_url: str
    fcpxml_url: str
    json_url: str


class JobResult(BaseModel):
    timeline: Timeline
    shots: ShotsResult
    video_url: str
    variants: list[VariantResult] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
