"""Run the lyrics x footage engine for a job.

Glue between the pipeline and the engine: build the song map, score every song segment for
every video type (strategy) in one pass, describe the footage, then plan each type's clips,
each on a different part of the song.
"""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

from schemas import AudioAnalysis, ShotsResult, Timeline
from services import av_sync, engine, footage_map, moment_picker, song_map
from services.director import VariantPlanSpec
from services.engine import EnginePlan, Span
from strategies import all_strategies, get as get_strategy
from strategies.base import Strategy

log = logging.getLogger("clipper.kinetic_engine")

SPANS_TO_DESCRIBE = 4
MONTAGE_TO_DESCRIBE = 30

VARIANTS = (
    ("v3_kinetic_lyric", "Kinetic Lyrics #1 — Cyan Word Pop", "cyan_pop"),
    ("v4_kinetic_lyric", "Kinetic Lyrics #2 — Gold Center Cut", "gold_center"),
)


def _video_duration(path: Path) -> float:
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    try:
        return float(proc.stdout.strip())
    except ValueError:
        return 0.0


def _shots_worth_describing(ranked: dict[str, list[Span]], shots: ShotsResult, quality: dict, offset: float,
                            n_spans: int) -> set[str]:
    """Footage under each strategy's best spans (sync slots) + the best clean shots (montage)."""
    ids: set[str] = set()
    for span in (sp for spans in ranked.values() for sp in spans[:n_spans]):
        v0, v1 = span.start - engine.LEAD + offset, span.end + engine.TAIL + offset
        ids |= {s.shot_id for s in shots.shots if s.end > v0 and s.start < v1}
    clean = [s for s in shots.shots if "unusable" not in s.tags
             and moment_picker.has_clean_window(s, quality.get(s.shot_id, []), engine.MIN_SLOT)]
    clean.sort(key=lambda s: s.composite_score, reverse=True)
    ids |= {s.shot_id for s in clean[:MONTAGE_TO_DESCRIBE]}
    return ids


@dataclass
class EngineClip:
    clip_id: str
    strategy: str  # strategy id (video type)
    style_preset: str
    timeline: Timeline
    plan: EnginePlan


def score_song(song, strategies: tuple[Strategy, ...], job_dir: Path) -> dict[str, list[Span]]:
    """One scoring pass over the song's segments for every strategy (saved to segments.json),
    then each strategy's ranking."""
    segments = engine.candidate_segments(song)
    engine.score_segments(segments, strategies)
    (job_dir / "segments.json").write_text(json.dumps([
        {"start": s.start, "end": s.end, "lines": [ln.text for ln in s.lines], "features": s.features,
         "scores": s.scores} for s in segments
    ], ensure_ascii=False, indent=1), encoding="utf-8")
    return {st.id: engine.rank_segments(segments, st.id) for st in strategies}


def make_clips(*, job_id: str, job_dir: Path, audio: AudioAnalysis, shots: ShotsResult, lyrics_text: str,
               audio_source: str, has_master: bool, count: int, user_prompt: str = "",
               strategies: tuple[Strategy, ...] | None = None, ids: list[str] | None = None,
               presets: list[str] | None = None) -> list[EngineClip]:
    """Up to `count` clips per strategy, each on a different part of the song (fewer if the
    song has fewer usable segments). A strategy's presets alternate unless given."""
    strategies = strategies or all_strategies()
    song = song_map.build_song_map(str(job_dir / "audio.wav"), lyrics_text, audio.beats, str(job_dir))
    if not song.lines:
        raise ValueError("The lyrics could not be matched to the singing in this video.")
    ranked = score_song(song, strategies, job_dir)
    quality = moment_picker.load_or_sample(str(job_dir), list(shots.shots))
    offset = av_sync.song_to_video_offset(str(job_dir), has_master)
    video_dur = _video_duration(job_dir / "source.mp4")
    footage = footage_map.build_footage_map(
        str(job_dir), list(shots.shots),
        _shots_worth_describing(ranked, shots, quality, offset, max(SPANS_TO_DESCRIBE, count + 1)),
    )
    log.info("Song map: %d aligned lines; footage map: %d shots (%s)", len(song.lines), len(footage),
             ", ".join(f"{src}: {sum(f.source == src for f in footage.values())}" for src in ("qwen", "gemini", "tags")))

    clips: list[EngineClip] = []
    for strategy in strategies:
        used: list[tuple[float, float]] = []
        for i in range(count):
            clip_id = ids[i] if ids else f"{strategy.id}_{i + 1:02d}"
            preset = presets[i] if presets else strategy.presets[i % len(strategy.presets)]
            try:
                timeline, plan = engine.plan_clip(
                    strategy=strategy, ranked=ranked[strategy.id], song=song, shots_result=shots,
                    footage=footage, quality=quality, offset=offset, video_dur=video_dur, job_id=job_id,
                    audio_source=audio_source, user_prompt=user_prompt, style_preset=preset, avoid=used,
                    job_dir=str(job_dir), name=clip_id,
                )
            except ValueError:
                if i:  # no more distinct segments for this strategy: fewer clips
                    break
                log.warning("No usable segment for %s", strategy.id)
                break
            used.append((timeline.audio.start, timeline.audio.end))
            clips.append(EngineClip(clip_id, strategy.id, preset, timeline, plan))
    if not clips:
        raise ValueError("No part of the song was long enough to make a clip.")
    return clips


def kinetic_variants(*, job_id: str, job_dir: Path, audio: AudioAnalysis, shots: ShotsResult,
                     lyrics_text: str, audio_source: str, has_master: bool,
                     user_prompt: str = "") -> list[VariantPlanSpec]:
    """The two kinetic variants of the 5-variant pipeline, made by the engine."""
    clips = make_clips(job_id=job_id, job_dir=job_dir, audio=audio, shots=shots, lyrics_text=lyrics_text,
                       audio_source=audio_source, has_master=has_master, count=len(VARIANTS),
                       user_prompt=user_prompt, strategies=(get_strategy("kinetic_lyrics"),),
                       ids=[v[0] for v in VARIANTS], presets=[v[2] for v in VARIANTS])
    labels = {v[0]: v[1] for v in VARIANTS}
    return [VariantPlanSpec(variant_id=c.clip_id, variant_type="kinetic_lyric", label=labels[c.clip_id],
                            style_preset=c.style_preset, timeline=c.timeline) for c in clips]
