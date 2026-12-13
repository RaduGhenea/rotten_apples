"""Run the lyrics x footage engine for a job.

Glue between the pipeline and the engine: build the song map, score every song segment for
every video type (strategy) in one pass, describe the footage, then plan each type's clips,
each on a different part of the song.
"""

from __future__ import annotations

import json
import logging
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from schemas import AudioAnalysis, ShotsResult, Timeline
from services import av_sync, engine, face_center, footage_map, moment_picker, score_report, song_map, timing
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
        # anchors (hype_beat) may hold the footage after the chorus for up to 3 s
        tail = 3.0 if span.kind == "anchor" else engine.TAIL
        v0, v1 = span.start - engine.LEAD + offset, span.end + tail + offset
        ids |= {s.shot_id for s in shots.shots if s.end > v0 and s.start < v1}
    return ids | montage_to_describe(shots, quality)


def montage_to_describe(shots: ShotsResult, quality: dict) -> set[str]:
    """The best clean shots (montage candidates): known as soon as the video is analysed, so
    they can be described while the song is still being aligned (prefetch_footage)."""
    clean = [s for s in shots.shots if "unusable" not in s.tags
             and moment_picker.has_clean_window(s, quality.get(s.shot_id, []), engine.MIN_SLOT)]
    clean.sort(key=lambda s: s.composite_score, reverse=True)
    return {s.shot_id for s in clean[:MONTAGE_TO_DESCRIBE]}


def prefetch_footage(job_dir: Path, shots: ShotsResult, quality: dict) -> bool:
    """Describe the montage candidates now (cached in footage_map.json); make_clips later only
    describes the footage under the chosen song parts that isn't described yet. The same
    shots get described either way, just earlier.

    Only with Gemini (network-bound): a local Qwen next to Demucs + MMS on the same GPU and
    memory measured 2-4x slower for all three (365 s vs 232 s for the whole job, with swap)."""
    chain = footage_map.provider_chain()
    if not chain or chain[0] != "gemini":
        return False
    footage_map.build_footage_map(str(job_dir), list(shots.shots), montage_to_describe(shots, quality))
    return True


def _tags_from_footage(shots: ShotsResult, footage: dict, job_dir: Path) -> ShotsResult:
    """Shots never tagged by Gemini (VISION_PROVIDER=qwen skips tagging) get tags and energy
    from their vision description, and their ranking score is recomputed with the same formula."""
    from services.gemini_ranker import composite_score

    changed = False
    updated = []
    for shot in shots.shots:
        info = footage.get(shot.shot_id)
        if not shot.tags and info is not None and info.source != "tags":
            shot = shot.model_copy(update={
                "tags": footage_map.tags_for(info),
                "visual_energy": float(info.energy),
                "composite_score": composite_score(float(info.energy), shot.sharpness, shot.motion),
            })
            changed = True
        updated.append(shot)
    if not changed:
        return shots
    result = shots.model_copy(update={"shots": updated})
    (job_dir / "shots.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return result


@dataclass
class EngineClip:
    clip_id: str
    strategy: str  # strategy id (video type)
    style_preset: str
    timeline: Timeline
    plan: EnginePlan


def _key(span) -> tuple[float, float]:
    return (round(span.start, 3), round(span.end, 3))


def _write_segments(job_dir: Path, segments: list[Span], ranked: dict[str, list[Span]],
                    used_by: dict[tuple[float, float], list[str]]) -> list[dict]:
    """segments.json: every segment the ranking ran on, its features, its score from every
    strategy, its rank in each strategy's shortlist (None = not shortlisted) and the clips
    that used it. See services/score_report.py / debug_scores.py."""
    ranks = {st: {_key(sp): k + 1 for k, sp in enumerate(spans)} for st, spans in ranked.items()}
    rows = [{
        "id": i, "kind": s.kind, "start": s.start, "end": s.end, "lines": [ln.text for ln in s.lines],
        "features": s.features,
        "scores": s.scores, "rank": {st: ranks[st].get(_key(s)) for st in ranked},
        "used_by": used_by.get(_key(s), []),
    } for i, s in enumerate(segments)]
    (job_dir / "segments.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return rows


def score_song(song, strategies: tuple[Strategy, ...], job_dir: Path) -> tuple[list[Span], dict[str, list[Span]]]:
    """One scoring pass over the song's segments for every strategy, then each strategy's
    ranking (shortlist offered to its planner)."""
    segments = engine.all_segments(song)
    engine.score_segments(segments, strategies)
    ranked = {st.id: engine.rank_segments(segments, st.id) for st in strategies}
    _write_segments(job_dir, segments, ranked, {})
    return segments, ranked


def make_clips(*, job_id: str, job_dir: Path, audio: AudioAnalysis, shots: ShotsResult, lyrics_text: str,
               audio_source: str, has_master: bool, count: int, user_prompt: str = "",
               strategies: tuple[Strategy, ...] | None = None, ids: list[str] | None = None,
               presets: list[str] | None = None, song=None, quality: dict | None = None) -> list[EngineClip]:
    """Up to `count` clips per strategy, each on a different part of the song (fewer if the
    song has fewer usable segments). A strategy's presets alternate unless given.
    `song` / `quality`: the song map and shot quality samples when the caller built them
    already (clips_api builds them on two parallel branches)."""
    strategies = strategies or all_strategies()
    if song is None or quality is None:
        with timing.stage(job_dir, "song_map"):
            # The video is sampled for shot quality while the song is aligned (independent work).
            with ThreadPoolExecutor(max_workers=1) as pool:
                quality_job = (pool.submit(moment_picker.load_or_sample, str(job_dir), list(shots.shots))
                               if quality is None else None)
                if song is None:
                    song = song_map.build_song_map(str(job_dir / "audio.wav"), lyrics_text, audio.beats,
                                                   str(job_dir))
                if quality_job is not None:
                    quality = quality_job.result()
    if not song.lines:
        raise ValueError("The lyrics could not be matched to the singing in this video.")
    segments, ranked = score_song(song, strategies, job_dir)
    with timing.stage(job_dir, "footage_map"):
        offset = av_sync.song_to_video_offset(str(job_dir), has_master)
        video_dur = _video_duration(job_dir / "source.mp4")
        footage = footage_map.build_footage_map(
            str(job_dir), list(shots.shots),
            _shots_worth_describing(ranked, shots, quality, offset, max(SPANS_TO_DESCRIBE, count + 1)),
        )
        shots = _tags_from_footage(shots, footage, job_dir)
    log.info("Song map: %d aligned lines; footage map: %d shots (%s)", len(song.lines), len(footage),
             ", ".join(f"{src}: {sum(f.source == src for f in footage.values())}" for src in ("qwen", "gemini", "tags")))

    def plan_strategy(strategy: Strategy) -> list[EngineClip]:
        """A strategy's clips, one after the other (each avoids the song parts already used)."""
        out: list[EngineClip] = []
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
                if not i:
                    log.warning("No usable segment for %s", strategy.id)
                break  # no more distinct segments for this strategy: fewer clips
            used.append((timeline.audio.start, timeline.audio.end))
            out.append(EngineClip(clip_id, strategy.id, preset, timeline, plan))
        return out

    # Strategies are independent (own ranking, own song parts): planned in parallel. With a
    # local Qwen planner the model lock serialises the generations themselves.
    with timing.stage(job_dir, "planner"):
        with ThreadPoolExecutor(max_workers=max(1, len(strategies))) as pool:
            per_strategy = list(pool.map(plan_strategy, strategies))
    clips = [c for group in per_strategy for c in group]
    # 9:16 crops centred on the performer's face in each close / three-quarter cut's own window
    for c in clips:
        c.timeline = face_center.center_timeline(c.timeline, job_dir / "proxy.mp4", footage)
    used_by: dict[tuple[float, float], list[str]] = {}
    for c in clips:
        chosen = next((sp for sp in ranked[c.strategy] if sp.span_id == c.plan.span_id), None)
        if chosen is not None:
            used_by.setdefault(_key(chosen), []).append(c.clip_id)
    rows = _write_segments(job_dir, segments, ranked, used_by)
    log.info("Scoring pass (%d segments):\n%s", len(rows), score_report.format_table(rows))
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
