"""Gemini EDL generator, 5-variant batch builder & prompt re-edit mutator.

Generates either a single canonical `Timeline` (`generate_timeline`, kept backwards-compatible)
or the full 5-variant batch (`generate_variants`):
  1. `v1_beat_cut`      — Beat-Cut POV #1 (fast crowd/pyro hype cuts + crowd POV hook)
  2. `v2_beat_cut`      — Beat-Cut POV #2 (distinct shot order/pacing + artist-spotlight POV hook)
  3. `v3_kinetic_lyric` — Kinetic Lyric Reveal #1 (Whisper word-synced cyan pop captions)
  4. `v4_kinetic_lyric` — Kinetic Lyric Reveal #2 (distinct shots + centered gold karaoke layout)
  5. `v5_long_take_pov` — Single Long-Take POV (strictly 1 continuous uncut 7.0–8.0s shot + quote)

Every Gemini call has 1 retry and a deterministic fallback so the pipeline never crashes.
"""

from __future__ import annotations

import json
import logging
import re
import statistics
from collections import Counter
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

import config
from services import moment_picker
from schemas import (
    AudioAnalysis,
    Clip,
    LyricLine,
    OverlayHook,
    Shot,
    ShotsResult,
    TemplateName,
    Timeline,
    TimelineAudio,
    VariantType,
)

log = logging.getLogger("clipper.director")

MIN_SLOT = 0.8
MAX_SLOT = 1.8
VARIANT_MAX_SLOT = 2.4
MAX_CANDIDATES = 25
QUALITY_POOL = 40  # shots sampled for moment quality before picking the top MAX_CANDIDATES
WIDE_PENALTY = 0.8  # wide stage shots look tiny once cropped to 9:16
WIDE_SHARE = 0.25  # at most ~1 in 4 cuts may be a wide stage shot
MAX_TIMELINE_SEC = 15.0
LONG_TAKE_MIN_SEC = 7.0
LONG_TAKE_MAX_SEC = 8.0
LONG_TAKE_TARGET_SEC = 7.5
HOOK_DURATION = 4.5
GENERATE_TIMEOUT_MS = 12_000
MUTATE_TIMEOUT_MS = 10_000
_REUSE_STEP = 0.381966

FALLBACK_HOOKS = [
    "this song would go platinum in the 2000s",
    "pov: you were in the front row when the drop hit",
    "this live vocal hits harder than the studio version",
    "the moment the whole venue lost control",
]

FALLBACK_LONG_QUOTES = [
    "pov: ten seconds of live music that fixed your whole week",
    "some nights you wish you could replay from the crowd forever",
]

FALLBACK_KINETIC_PHRASES = [
    "feel the bass drop tonight",
    "hands up under stage lights",
    "lost inside the sound",
    "front row electric energy",
    "sing it back louder now",
    "this night stays forever",
]

Pace = Literal["faster", "slower", "same"]


@dataclass
class VariantPlanSpec:
    variant_id: str
    variant_type: VariantType
    label: str
    style_preset: str
    timeline: Timeline
    warning: str | None = None


# --- Gemini response models (internal, not part of the shared contract) ------


class DirectorPick(BaseModel):
    shot_ids: list[str]
    hook_text: str


class BatchCreativeCopy(BaseModel):
    beat_hook_crowd: str
    beat_hook_artist: str
    long_take_quote: str
    beat_v1_shots: list[str]
    beat_v2_shots: list[str]
    kinetic_v1_shots: list[str]
    kinetic_v2_shots: list[str]
    long_take_shot_id: str


class EditPlan(BaseModel):
    pace: Pace
    shot_ids: list[str]
    hook_action: Literal["keep", "replace", "remove"]
    hook_text: str


# --- beat grid ----------------------------------------------------------------


@dataclass
class Grid:
    audio_start: float  # absolute seconds in the audio file
    audio_end: float
    beats_per_cut: int
    slots: list[tuple[float, float]]  # timeline-relative [start, end)


def _beat_period(audio: AudioAnalysis, beats: list[float]) -> float:
    if len(beats) >= 2:
        return statistics.median(b - a for a, b in zip(beats, beats[1:]))
    return 60.0 / audio.bpm if audio.bpm > 0 else 0.5


def _window_beats(audio: AudioAnalysis) -> list[float]:
    w = audio.best_window
    return sorted({round(b, 3) for b in audio.beats if w.start <= b <= w.end})


BEAT_MULTIPLES = (1, 2, 4, 8)
PACE_MIN_SLOT = 0.4
PACE_MAX_SLOT = 2.5


def _default_beats_per_cut(period: float, lo: float = MIN_SLOT, hi: float = MAX_SLOT) -> int:
    """Smallest beat multiple inside lo..hi (fast, punchy cuts), else the closest."""
    in_range = [n for n in BEAT_MULTIPLES if lo <= n * period <= hi]
    if in_range:
        return in_range[0]
    return min(BEAT_MULTIPLES, key=lambda n: max(lo - n * period, n * period - hi))


def _shift_pace(k: int, period: float, pace: Pace) -> int:
    options = [n for n in BEAT_MULTIPLES if PACE_MIN_SLOT <= n * period <= PACE_MAX_SLOT] or [k]
    if pace == "faster":
        smaller = [n for n in options if n < k]
        return max(smaller) if smaller else min(options)
    if pace == "slower":
        larger = [n for n in options if n > k]
        return min(larger) if larger else max(options)
    return k


def _clamp_audio_window(start: float, total_dur: float, track_dur: float) -> tuple[float, float]:
    """Ensure `audio_start + total_dur <= track_dur` so rendered outputs never hit trailing silence."""
    if track_dur <= 0:
        return round(max(0.0, start), 3), round(max(0.0, start) + total_dur, 3)
    clamped_dur = min(total_dur, track_dur)
    clamped_start = max(0.0, min(start, track_dur - clamped_dur))
    return round(clamped_start, 3), round(clamped_start + clamped_dur, 3)


def build_grid(audio: AudioAnalysis, beats_per_cut: int | None = None) -> Grid:
    beats = _window_beats(audio)
    period = _beat_period(audio, beats)
    k = beats_per_cut or _default_beats_per_cut(period)

    if len(beats) < k + 1:
        # Beat tracking unavailable/sparse: uniform grid over the highlight window.
        start = audio.best_window.start
        step = min(max(k * period, MIN_SLOT), MAX_SLOT)
        win_cap = min(audio.best_window.end, start + MAX_TIMELINE_SEC)
        if audio.duration > 0:
            win_cap = min(win_cap, audio.duration)
        bounds = [start]
        while bounds[-1] + step <= win_cap + 1e-6:
            bounds.append(bounds[-1] + step)
    else:
        start = beats[0]
        cap = min(start + MAX_TIMELINE_SEC, audio.duration if audio.duration > 0 else start + MAX_TIMELINE_SEC)
        bounds = [b for b in beats[::k] if b <= cap + 1e-6]

    if len(bounds) < 2:
        fallback_step = min(MIN_SLOT, audio.duration) if audio.duration > 0 else MIN_SLOT
        s0, e0 = _clamp_audio_window(audio.best_window.start, max(0.2, fallback_step), audio.duration)
        bounds = [s0, e0]

    total = round(bounds[-1] - bounds[0], 3)
    a_start, a_end = _clamp_audio_window(bounds[0], total, audio.duration)
    shift = bounds[0] - a_start
    slots = [
        (round(a - bounds[0], 3), round(b - bounds[0], 3))
        for a, b in zip(bounds, bounds[1:])
        if round(b - a, 3) > 0
    ]
    _ = shift
    return Grid(audio_start=a_start, audio_end=a_end, beats_per_cut=k, slots=slots)


def _infer_beats_per_cut(timeline: Timeline, audio: AudioAnalysis) -> int:
    period = _beat_period(audio, _window_beats(audio))
    durations = [c.timeline_end - c.timeline_start for c in timeline.clips]
    if not durations or period <= 0:
        return _default_beats_per_cut(period)
    k = statistics.median(durations) / period
    return min(BEAT_MULTIPLES, key=lambda n: abs(n - k))


# --- candidates & timeline building -------------------------------------------


def _rank_key(s: Shot, preferred_tags: set[str] | None = None) -> tuple[bool, float]:
    # Gemini-tagged shots first (untagged ones were never looked at), wide shots penalised
    # (tiny once cropped to 9:16), and a bonus for the variant's preferred tags.
    penalty = WIDE_PENALTY if "wide_stage" in s.tags else 1.0
    bonus = 0.12 if (preferred_tags and (preferred_tags & set(s.tags))) else 0.0
    return (bool(s.tags), s.composite_score * penalty + bonus)


def _candidates(
    shots: ShotsResult,
    min_len: float,
    preferred_tags: set[str] | None = None,
    quality: dict[str, list] | None = None,
    limit: int = MAX_CANDIDATES,
) -> list[Shot]:
    usable = [s for s in shots.shots if "unusable" not in s.tags]
    ranked = sorted(usable or list(shots.shots), key=lambda s: _rank_key(s, preferred_tags), reverse=True)
    long_enough = [s for s in ranked if s.end - s.start >= min_len]
    pool = long_enough or ranked
    if quality:
        bright = [s for s in pool if moment_picker.has_clean_window(s, quality.get(s.shot_id, []), min_len)]
        if len(bright) >= 3:  # never filter down to (almost) nothing
            pool = bright
    return pool[:limit]


def _quality_candidates(
    shots: ShotsResult, min_len: float, job_dir: str | None, preferred_tags: set[str] | None = None
) -> tuple[list[Shot], dict[str, list]]:
    """Sample moment quality for the best shots, then drop shots that are dark throughout."""
    pool = _candidates(shots, min_len, preferred_tags, limit=QUALITY_POOL)
    try:
        quality = moment_picker.load_or_sample(job_dir, pool)
    except Exception as exc:  # analysis must never break the edit
        log.warning("Moment sampling failed, using shot middles: %s", exc)
        quality = {}
    return _candidates(shots, min_len, preferred_tags, quality), quality


def _diversify(seq: list[str], candidates: list[Shot], wide_share: float = WIDE_SHARE) -> list[str]:
    """Keep the picked order but avoid repetitive runs: no identical or same-look shots back to
    back, no wide shot after a wide shot, and at most `wide_share` wide stage shots overall."""
    by_id = {s.shot_id: s for s in candidates}
    wide_cap = max(1, int(len(seq) * wide_share))

    def is_wide(sid: str) -> bool:
        return "wide_stage" in by_id[sid].tags

    out: list[str] = []
    wide_used = 0
    for sid in seq:
        prev = out[-1] if out else None

        def ok(c: str) -> bool:
            if c == prev:
                return False
            if is_wide(c) and (wide_used >= wide_cap or (prev is not None and is_wide(prev))):
                return False
            same_look = prev is not None and by_id[c].tags and set(by_id[c].tags) == set(by_id[prev].tags)
            return not same_look

        if not ok(sid):
            used = Counter(out)
            # Least-used acceptable shot; sorted() is stable, so ties keep the score order.
            alternatives = sorted((c.shot_id for c in candidates if ok(c.shot_id)), key=lambda c: used[c])
            if alternatives:
                sid = alternatives[0]
            elif sid == prev:
                sid = next((c.shot_id for c in candidates if c.shot_id != prev), sid)
        out.append(sid)
        wide_used += is_wide(sid)
    return out


def _fit_sequence(
    picks: list[str],
    candidates: list[Shot],
    n: int,
    avoid_opening: set[str] | None = None,
) -> list[str]:
    """Valid ids only, exactly n long, no two identical consecutive shots."""
    if not candidates:
        raise ValueError("No usable shots were found in the video. Try a longer or brighter clip.")
    valid = {s.shot_id for s in candidates}
    seq = [p for p in picks if p in valid]
    if not seq:
        seq = [s.shot_id for s in candidates]

    if avoid_opening and len(candidates) > 1 and seq[0] in avoid_opening:
        alt = next((s.shot_id for s in candidates if s.shot_id not in avoid_opening), None)
        if alt:
            seq = [alt] + [sid for sid in seq if sid != alt]

    base = list(seq)
    while len(seq) < n:
        seq.extend(base)
    seq = seq[:n]

    order = [s.shot_id for s in candidates]
    for i in range(1, n):
        if seq[i] == seq[i - 1]:
            nxt = seq[i + 1] if i + 1 < n else None
            seq[i] = next((sid for sid in order if sid not in (seq[i - 1], nxt)), seq[i])
    return seq


def _lyrics(audio: AudioAnalysis, grid: Grid) -> list[LyricLine]:
    """Convert absolute Whisper word timestamps into timeline-relative 2–4 word lyric lines."""
    words = [w for w in audio.words if w.end > grid.audio_start and w.start < grid.audio_end]
    lines: list[list] = []
    for w in words:
        if lines and len(lines[-1]) < 4 and w.start - lines[-1][-1].end <= 0.45:
            lines[-1].append(w)
        else:
            lines.append([w])
    out: list[LyricLine] = []
    total = round(grid.audio_end - grid.audio_start, 3)
    for line in lines:
        text = " ".join(w.word.strip() for w in line).strip()
        start = round(max(0.0, line[0].start - grid.audio_start), 3)
        end = round(min(total, min(grid.audio_end, line[-1].end) - grid.audio_start), 3)
        if text and end > start + 0.04:
            out.append(LyricLine(text=text, start=start, end=end))
    return out


def _beat_fallback_lyrics(grid: Grid, user_prompt: str = "", variant_offset: int = 0) -> list[LyricLine]:
    """Beat-synced kinetic phrases used when Whisper returns empty (instrumental or unavailable)."""
    phrases = list(FALLBACK_KINETIC_PHRASES)
    clean_prompt = re.sub(r"[^a-zA-Z0-9 '\-]+", " ", user_prompt).strip()
    if len(clean_prompt.split()) >= 3:
        words = clean_prompt.lower().split()
        custom = [" ".join(words[i : i + 4]) for i in range(0, min(len(words), 12), 4)]
        phrases = [c for c in custom if len(c.split()) >= 2] + phrases

    if variant_offset:
        phrases = phrases[variant_offset % len(phrases) :] + phrases[: variant_offset % len(phrases)]

    # Group consecutive short slots into ~1.6-2.6s readable lyric phrases
    windows: list[tuple[float, float]] = []
    cur_s: float | None = None
    cur_e = 0.0
    for s, e in grid.slots:
        if cur_s is None:
            cur_s, cur_e = s, e
        elif (e - cur_s) <= 2.6:
            cur_e = e
        else:
            windows.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    if cur_s is not None:
        windows.append((cur_s, cur_e))

    lines: list[LyricLine] = []
    for idx, (s, e) in enumerate(windows):
        if e - s < 0.25:
            continue
        phrase = phrases[idx % len(phrases)]
        lines.append(LyricLine(text=phrase, start=round(s, 3), end=round(max(s + 0.2, e - 0.04), 3)))
    return lines


def _hook(text: str, total: float, y_pos: float = 0.25, full_span: bool = False) -> OverlayHook | None:
    text = text.strip()
    if not text:
        return None
    if full_span:
        start = round(min(0.15, total * 0.05), 3)
        end = round(max(start + 0.3, total - 0.2), 3)
        return OverlayHook(text=text, start=start, end=end, y_pos=y_pos)
    return OverlayHook(text=text, start=0.0, end=round(min(HOOK_DURATION, total), 3), y_pos=y_pos)


def _is_kinetic_template(template: TemplateName) -> bool:
    return template in ("kinetic_lyrics", "kinetic_lyric")


def _build_timeline(
    *,
    job_id: str,
    template: TemplateName,
    audio: AudioAnalysis,
    audio_source: str,
    grid: Grid,
    shot_ids: list[str],
    shots: ShotsResult,
    hook: OverlayHook | None,
    ai_disclosure_badge: bool = True,
    style_preset: str = "default",
    warning: str | None = None,
    fallback_kinetic_on_empty: bool = False,
    user_prompt: str = "",
    variant_offset: int = 0,
    quality: dict[str, list] | None = None,
) -> Timeline:
    by_id = {s.shot_id: s for s in shots.shots}
    quality = quality or {}
    clips: list[Clip] = []
    # Track usage count per shot within a montage so repeated shots take distinct sub-slices if long enough
    used_counts: dict[str, int] = {}
    for i, ((t0, t1), sid) in enumerate(zip(grid.slots, shot_ids), start=1):
        shot = by_id[sid]
        length = round(t1 - t0, 3)
        occ = used_counts.get(sid, 0)
        used_counts[sid] = occ + 1
        windows = moment_picker.ranked_windows(shot, quality.get(sid, []), length)
        if occ < len(windows):
            in_sec = windows[occ]  # best (then next-best, non-overlapping) moment of the shot
        else:  # no quality data: middle of the shot, other moments on reuse
            slack = max(0.0, (shot.end - shot.start) - length)
            in_sec = shot.start + slack * ((0.5 + occ * _REUSE_STEP) % 1.0)
        in_sec = max(0.0, min(in_sec, shot.end - length))

        clips.append(
            Clip(
                clip_id=f"c_{i:02d}",
                shot_id=sid,
                source_file="source.mp4",
                in_sec=round(in_sec, 3),
                out_sec=round(in_sec + length, 3),
                timeline_start=t0,
                timeline_end=t1,
                crop_x=shot.subject_x_center,
                tags=shot.tags,
            )
        )

    lyrics: list[LyricLine] = []
    tl_warning = warning
    if _is_kinetic_template(template):
        lyrics = _lyrics(audio, grid)
        if not lyrics and fallback_kinetic_on_empty:
            lyrics = _beat_fallback_lyrics(grid, user_prompt=user_prompt, variant_offset=variant_offset)
            note = "Whisper returned no vocal words on this highlight slice; used beat-synced kinetic phrases."
            tl_warning = f"{tl_warning} {note}".strip() if tl_warning else note

    return Timeline(
        job_id=job_id,
        template=template,
        ai_disclosure_badge=ai_disclosure_badge,
        style_preset=style_preset,
        warning=tl_warning,
        audio=TimelineAudio(source_file=audio_source, start=grid.audio_start, end=grid.audio_end),
        overlay_hook=hook,
        lyrics=lyrics,
        clips=clips,
    )


def _build_long_take_timeline(
    *,
    job_id: str,
    audio: AudioAnalysis,
    audio_source: str,
    shots: ShotsResult,
    preferred_shot_id: str | None = None,
    quote_text: str = "",
    ai_disclosure_badge: bool = True,
) -> tuple[Timeline, str | None]:
    """Build strictly ONE continuous uncut shot between 7.0s and 8.0s (or longest available with warning)."""
    usable = [s for s in shots.shots if "unusable" not in s.tags] or list(shots.shots)
    if not usable:
        raise ValueError("No shots available to build long_take_pov timeline")

    long_shots = [s for s in usable if (s.end - s.start) >= LONG_TAKE_MIN_SEC - 1e-3]
    warning: str | None = None

    if long_shots:
        long_shots.sort(key=lambda s: s.composite_score, reverse=True)
        chosen = next((s for s in long_shots if s.shot_id == preferred_shot_id), long_shots[0])
        avail_shot_dur = chosen.end - chosen.start
        max_dur = min(LONG_TAKE_MAX_SEC, avail_shot_dur, audio.duration if audio.duration > 0 else LONG_TAKE_MAX_SEC)
        min_dur = min(LONG_TAKE_MIN_SEC, max_dur)
        target_dur = min(max(LONG_TAKE_TARGET_SEC, min_dur), max_dur)
    else:
        # Never stitch hard cuts: pick the single longest available continuous take and record a warning.
        chosen = max(usable, key=lambda s: (round(s.end - s.start, 3), s.composite_score))
        avail_shot_dur = max(0.5, chosen.end - chosen.start)
        target_dur = min(LONG_TAKE_MAX_SEC, avail_shot_dur)
        if audio.duration > 0:
            target_dur = min(target_dur, audio.duration)
        warning = (
            f"No native shot >= {LONG_TAKE_MIN_SEC:.1f}s found in footage; "
            f"used longest single continuous shot {chosen.shot_id} ({target_dur:.2f}s)."
        )

    # Align audio start to first beat in highlight window when possible, and snap duration inside [7.0, 8.0]
    w_beats = _window_beats(audio)
    raw_audio_start = w_beats[0] if w_beats else audio.best_window.start
    if long_shots and len(w_beats) >= 2:
        beat_durs = [
            round(b - w_beats[0], 3)
            for b in w_beats[1:]
            if LONG_TAKE_MIN_SEC <= (b - w_beats[0]) <= min(LONG_TAKE_MAX_SEC, avail_shot_dur)
        ]
        if beat_durs:
            target_dur = min(beat_durs, key=lambda d: abs(d - LONG_TAKE_TARGET_SEC))

    target_dur = round(max(0.5, target_dur), 3)
    a_start, a_end = _clamp_audio_window(raw_audio_start, target_dur, audio.duration)
    final_dur = round(a_end - a_start, 3)

    slack = max(0.0, (chosen.end - chosen.start) - final_dur)
    in_sec = round(max(0.0, chosen.start + slack / 2.0), 3)
    out_sec = round(in_sec + final_dur, 3)

    if not quote_text.strip():
        # Derive a lyric snippet quote if Whisper captured lyrics, else relatable concert POV quote
        win_words = [w.word.strip() for w in audio.words if a_start <= w.start <= a_end and w.word.strip()]
        if len(win_words) >= 4:
            snippet = " ".join(win_words[:7]).lower()
            quote_text = f'pov: hearing "{snippet}" live at midnight'
        else:
            quote_text = FALLBACK_LONG_QUOTES[0]

    clip = Clip(
        clip_id="c_01",
        shot_id=chosen.shot_id,
        source_file="source.mp4",
        in_sec=in_sec,
        out_sec=out_sec,
        timeline_start=0.0,
        timeline_end=final_dur,
        crop_x=chosen.subject_x_center,
        tags=chosen.tags,
    )
    tl = Timeline(
        job_id=job_id,
        template="long_take_pov",
        ai_disclosure_badge=ai_disclosure_badge,
        style_preset="long_pov",
        warning=warning,
        audio=TimelineAudio(source_file=audio_source, start=a_start, end=a_end),
        overlay_hook=_hook(quote_text, final_dur, y_pos=0.28, full_span=True),
        lyrics=[],
        clips=[clip],
    )
    return tl, warning


# --- Gemini -------------------------------------------------------------------


def _thinking_off(types):
    if config.GEMINI_MODEL.startswith("gemini-2.5"):
        return types.ThinkingConfig(thinking_budget=0)
    return types.ThinkingConfig(thinking_level="minimal")


def _ask_gemini(prompt: str, schema: type[BaseModel], timeout_ms: int) -> BaseModel:
    """One retry, then raise; callers fall back to deterministic logic."""
    if not config.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY not set")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=config.GEMINI_API_KEY, http_options=types.HttpOptions(timeout=timeout_ms))
    cfg = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=schema,
        temperature=0.7,
        thinking_config=_thinking_off(types),
    )
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            resp = client.models.generate_content(model=config.GEMINI_MODEL, contents=prompt, config=cfg)
            if isinstance(resp.parsed, schema):
                return resp.parsed
            return schema.model_validate_json(resp.text or "")
        except Exception as exc:
            last_exc = exc
            log.warning("Gemini attempt %d failed: %s", attempt + 1, exc)
            if "GenerateRequestsPerDay" in str(exc):
                break
    raise RuntimeError(f"Gemini failed: {last_exc}")


def _shots_brief(candidates: list[Shot]) -> str:
    return json.dumps(
        [
            {
                "shot_id": s.shot_id,
                "duration": round(s.end - s.start, 2),
                "tags": s.tags,
                "visual_energy": s.visual_energy,
                "score": round(s.composite_score, 2),
            }
            for s in candidates
        ]
    )


def _generate_prompt(candidates: list[Shot], grid: Grid, template: TemplateName, user_prompt: str) -> str:
    is_kinetic = _is_kinetic_template(template)
    return f"""You are the editor of a vertical TikTok/Reels concert clip cut to the beat.

Template: {template} ({"lyrics revealed word by word" if is_kinetic else "hook caption over a POV concert montage"}).
Artist / user direction: {user_prompt or "none"}

Available shots (higher score = sharper and more energetic):
{_shots_brief(candidates)}

There are {len(grid.slots)} beat slots of about {grid.slots[0][1] - grid.slots[0][0]:.2f}s each.

Return:
- shot_ids: exactly {len(grid.slots)} shot_ids from the list above, in playback order.
  Open with a strong, recognisable shot; put the highest-energy shots (stage_fire, crowd)
  where the energy peaks; never use the same shot twice in a row; follow the user direction.
  The 16:9 footage is cropped to 9:16 vertical: wide_stage shots become tiny, so use them
  at most once in every 4 slots and prefer artist_closeup, artist_entry, crowd and silhouette.
  Alternate between different kinds of shots instead of repeating the same look.
- hook_text: one native TikTok hook caption, lowercase, max 60 characters, no hashtags, no emojis.
"""


def _batch_prompt(
    candidates: list[Shot],
    long_candidates: list[Shot],
    n_fast: int,
    n_alt: int,
    lyric_preview: str,
    user_prompt: str,
) -> str:
    return f"""You are cutting 5 distinct vertical 9:16 TikTok/Reels concert variants from one live performance.

Artist / editor direction: {user_prompt or "high-energy authentic concert moment"}
Detected chorus lyrics: {lyric_preview or "(instrumental / crowd energy)"}

Available montage shots:
{_shots_brief(candidates)}

Available long-take candidates (prefer duration >= 7.0s):
{_shots_brief(long_candidates)}

Return distinct creative choices so every variant feels unique:
- beat_hook_crowd: TikTok POV hook focused on crowd/venue hype, lowercase, max 58 chars, no emojis/hashtags.
- beat_hook_artist: TikTok POV hook focused on the artist/performance, lowercase, max 58 chars, distinct from beat_hook_crowd.
- long_take_quote: emotional/relatable concert POV quote for a single 7-8s uncut shot, lowercase, max 68 chars.
- beat_v1_shots: {n_fast} shot_ids prioritizing crowd, stage_fire, wide_stage, high energy (no consecutive duplicates).
- beat_v2_shots: {n_alt} shot_ids prioritizing artist_closeup, artist_entry, stage_lights, opening on a DIFFERENT shot than beat_v1_shots.
- kinetic_v1_shots: {n_fast} shot_ids prioritizing artist_closeup, silhouette, stage_lights for lyric reveal #1.
- kinetic_v2_shots: {n_alt} shot_ids with a visibly different shot order/selection for lyric reveal #2.
- long_take_shot_id: 1 best shot_id from the long-take candidates above.
"""


def _mutate_prompt(
    current: Timeline, candidates: list[Shot], slot_counts: dict[str, int], edit_prompt: str
) -> str:
    current_edit = [{"slot": i, "shot_id": c.shot_id, "tags": c.tags} for i, c in enumerate(current.clips)]
    hook = current.overlay_hook.text if current.overlay_hook else ""
    return f"""You are re-editing a vertical concert clip cut to the beat. Apply the user's request.

User request: {edit_prompt}

Current edit (playback order): {json.dumps(current_edit)}
Current hook caption: {json.dumps(hook)}

Available shots: {_shots_brief(candidates)}

Return:
- pace: "faster" (shorter cuts), "slower" (longer cuts) or "same". Only change if the user asks.
  Number of slots per pace: {json.dumps(slot_counts)}.
- shot_ids: the full new edit in playback order, exactly as many shot_ids as slots for the chosen pace.
  Keep the current shots where the user did not ask for a change; never repeat a shot twice in a row.
- hook_action: "keep", "replace" or "remove" for the hook caption.
- hook_text: the new caption if hook_action is "replace" (lowercase, max 60 chars), otherwise "".
"""


# --- public API ---------------------------------------------------------------


def generate_timeline(
    audio: AudioAnalysis,
    shots: ShotsResult,
    template: TemplateName,
    user_prompt: str = "",
    job_id: str = "mock",
    audio_source: str = "source.mp4",
    job_dir: str | None = None,
) -> Timeline:
    """Generate a single canonical Timeline (kept 100% backwards-compatible)."""
    if template == "long_take_pov":
        tl, _warn = _build_long_take_timeline(
            job_id=job_id,
            audio=audio,
            audio_source=audio_source,
            shots=shots,
        )
        return tl

    grid = build_grid(audio)
    candidates, quality = _quality_candidates(shots, max(b - a for a, b in grid.slots), job_dir)
    if not candidates:
        raise ValueError("No usable shots were found in the video. Try a longer or brighter clip.")

    try:
        pick = _ask_gemini(
            _generate_prompt(candidates, grid, template, user_prompt),
            DirectorPick,
            GENERATE_TIMEOUT_MS,
        )
        assert isinstance(pick, DirectorPick)
        picks, hook_text = pick.shot_ids, pick.hook_text
    except Exception as exc:
        log.warning("Director falling back to score order: %s", exc)
        picks, hook_text = [s.shot_id for s in candidates], FALLBACK_HOOKS[0]

    total = grid.slots[-1][1]
    # Lyric videos show lyrics only, like the reference clip.
    hook = None if _is_kinetic_template(template) else _hook(hook_text, total)
    return _build_timeline(
        job_id=job_id,
        template=template,
        audio=audio,
        audio_source=audio_source,
        grid=grid,
        shot_ids=_diversify(_fit_sequence(picks, candidates, len(grid.slots)), candidates),
        shots=shots,
        hook=hook,
        fallback_kinetic_on_empty=(template == "kinetic_lyric"),
        user_prompt=user_prompt,
        quality=quality,
    )


def _rotate_distinct(ids: list[str], step: int) -> list[str]:
    if len(ids) <= 1:
        return list(ids)
    shift = step % len(ids) or 1
    return ids[shift:] + ids[:shift]


def generate_variants(
    audio: AudioAnalysis,
    shots: ShotsResult,
    user_prompt: str = "",
    job_id: str = "mock",
    audio_source: str = "source.mp4",
    job_dir: str | None = None,
) -> list[VariantPlanSpec]:
    """Generate all 5 required variants in one coordinated pass:
      2x `beat_cut`, 2x `kinetic_lyric`, 1x `long_take_pov`.
    """
    beats = _window_beats(audio)
    period = _beat_period(audio, beats)
    k_fast = _default_beats_per_cut(period, lo=MIN_SLOT, hi=MAX_SLOT)
    # Pick a distinct second beat multiple inside 0.8..2.4s when possible so V2/V4 feel rhythmically distinct
    alt_options = [n for n in BEAT_MULTIPLES if MIN_SLOT <= n * period <= VARIANT_MAX_SLOT and n != k_fast]
    k_alt = alt_options[0] if alt_options else k_fast

    grid_fast = build_grid(audio, beats_per_cut=k_fast)
    grid_alt = build_grid(audio, beats_per_cut=k_alt)

    min_fast = max(b - a for a, b in grid_fast.slots)
    min_alt = max(b - a for a, b in grid_alt.slots)

    # Moment quality is sampled once per shot and cached in shot_quality.json, so the four
    # pools below share the work.
    cand_crowd, q_crowd = _quality_candidates(
        shots, min_fast, job_dir, preferred_tags={"crowd", "stage_fire", "wide_stage", "stage_lights"}
    )
    cand_artist, q_artist = _quality_candidates(
        shots, min_alt, job_dir, preferred_tags={"artist_closeup", "artist_entry", "stage_lights", "silhouette"}
    )
    cand_kinetic_1, q_k1 = _quality_candidates(
        shots, min_fast, job_dir, preferred_tags={"artist_closeup", "silhouette", "stage_lights"}
    )
    cand_kinetic_2, q_k2 = _quality_candidates(
        shots, min_alt, job_dir, preferred_tags={"stage_lights", "wide_stage", "artist_closeup"}
    )

    usable = [s for s in shots.shots if "unusable" not in s.tags] or list(shots.shots)
    long_cands = sorted(
        [s for s in usable if (s.end - s.start) >= LONG_TAKE_MIN_SEC - 1e-3] or usable,
        key=lambda s: (s.end - s.start >= LONG_TAKE_MIN_SEC - 1e-3, s.composite_score, s.end - s.start),
        reverse=True,
    )[:10]

    lyric_words = [
        w.word.strip()
        for w in audio.words
        if grid_fast.audio_start <= w.end and w.start <= grid_fast.audio_end and w.word.strip()
    ]
    lyric_preview = " ".join(lyric_words[:24])

    # Single fast Gemini call for all 5 variants' creative copy & shot picks, with deterministic fallback
    all_cands_by_id: dict[str, Shot] = {}
    for group in (cand_crowd, cand_artist, cand_kinetic_1, cand_kinetic_2):
        for s in group:
            all_cands_by_id.setdefault(s.shot_id, s)

    try:
        batch = _ask_gemini(
            _batch_prompt(
                list(all_cands_by_id.values())[:MAX_CANDIDATES],
                long_cands,
                len(grid_fast.slots),
                len(grid_alt.slots),
                lyric_preview,
                user_prompt,
            ),
            BatchCreativeCopy,
            GENERATE_TIMEOUT_MS,
        )
        assert isinstance(batch, BatchCreativeCopy)
        hook_v1 = batch.beat_hook_crowd.strip() or FALLBACK_HOOKS[1]
        hook_v2 = batch.beat_hook_artist.strip() or FALLBACK_HOOKS[2]
        if hook_v2.lower() == hook_v1.lower():
            hook_v2 = FALLBACK_HOOKS[2] if hook_v1.lower() != FALLBACK_HOOKS[2].lower() else FALLBACK_HOOKS[0]
        long_quote = batch.long_take_quote.strip()
        picks_b1 = batch.beat_v1_shots
        picks_b2 = batch.beat_v2_shots
        picks_k1 = batch.kinetic_v1_shots
        picks_k2 = batch.kinetic_v2_shots
        long_pick_id: str | None = batch.long_take_shot_id
    except Exception as exc:
        log.warning("Batch director falling back to deterministic multi-variant planner: %s", exc)
        hook_v1 = FALLBACK_HOOKS[1]
        hook_v2 = FALLBACK_HOOKS[2]
        long_quote = ""
        picks_b1 = [s.shot_id for s in cand_crowd]
        picks_b2 = _rotate_distinct([s.shot_id for s in cand_artist], 1)
        picks_k1 = _rotate_distinct([s.shot_id for s in cand_kinetic_1], 2)
        picks_k2 = _rotate_distinct(list(reversed([s.shot_id for s in cand_kinetic_2])), 1)
        long_pick_id = long_cands[0].shot_id if long_cands else None

    seq_b1 = _fit_sequence(picks_b1, cand_crowd, len(grid_fast.slots))
    seq_b2 = _fit_sequence(picks_b2, cand_artist, len(grid_alt.slots), avoid_opening={seq_b1[0]} if seq_b1 else None)
    if seq_b2 == seq_b1 and len(cand_artist) > 1:
        seq_b2 = _fit_sequence(_rotate_distinct(seq_b1, 1), cand_artist, len(grid_alt.slots))

    seq_k1 = _fit_sequence(picks_k1, cand_kinetic_1, len(grid_fast.slots))
    seq_k2 = _fit_sequence(
        picks_k2, cand_kinetic_2, len(grid_alt.slots), avoid_opening={seq_k1[0]} if seq_k1 else None
    )
    if seq_k2 == seq_k1 and len(cand_kinetic_2) > 1:
        seq_k2 = _fit_sequence(_rotate_distinct(seq_k1, 1), cand_kinetic_2, len(grid_alt.slots))

    # Variety: no same-look runs, wide stage shots capped (tiny in 9:16).
    seq_b1 = _diversify(seq_b1, cand_crowd)
    seq_b2 = _diversify(seq_b2, cand_artist)
    seq_k1 = _diversify(seq_k1, cand_kinetic_1)
    seq_k2 = _diversify(seq_k2, cand_kinetic_2)

    tl_b1 = _build_timeline(
        job_id=job_id,
        template="beat_cut",
        audio=audio,
        audio_source=audio_source,
        grid=grid_fast,
        shot_ids=seq_b1,
        shots=shots,
        hook=_hook(hook_v1, grid_fast.slots[-1][1], y_pos=0.22),
        style_preset="beat_hype",
        quality=q_crowd,
    )
    tl_b2 = _build_timeline(
        job_id=job_id,
        template="beat_cut",
        audio=audio,
        audio_source=audio_source,
        grid=grid_alt,
        shot_ids=seq_b2,
        shots=shots,
        hook=_hook(hook_v2, grid_alt.slots[-1][1], y_pos=0.26),
        style_preset="beat_artist",
        quality=q_artist,
    )
    tl_k1 = _build_timeline(
        job_id=job_id,
        template="kinetic_lyric",
        audio=audio,
        audio_source=audio_source,
        grid=grid_fast,
        shot_ids=seq_k1,
        shots=shots,
        hook=None,
        style_preset="cyan_pop",
        fallback_kinetic_on_empty=True,
        user_prompt=user_prompt,
        variant_offset=0,
        quality=q_k1,
    )
    tl_k2 = _build_timeline(
        job_id=job_id,
        template="kinetic_lyric",
        audio=audio,
        audio_source=audio_source,
        grid=grid_alt,
        shot_ids=seq_k2,
        shots=shots,
        hook=None,
        style_preset="gold_center",
        fallback_kinetic_on_empty=True,
        user_prompt=user_prompt,
        variant_offset=2,
        quality=q_k2,
    )
    tl_long, long_warn = _build_long_take_timeline(
        job_id=job_id,
        audio=audio,
        audio_source=audio_source,
        shots=shots,
        preferred_shot_id=long_pick_id,
        quote_text=long_quote,
    )

    return [
        VariantPlanSpec(
            variant_id="v1_beat_cut",
            variant_type="beat_cut",
            label="Beat-Cut POV #1 — Crowd Hype",
            style_preset="beat_hype",
            timeline=tl_b1,
            warning=tl_b1.warning,
        ),
        VariantPlanSpec(
            variant_id="v2_beat_cut",
            variant_type="beat_cut",
            label="Beat-Cut POV #2 — Artist Spotlight",
            style_preset="beat_artist",
            timeline=tl_b2,
            warning=tl_b2.warning,
        ),
        VariantPlanSpec(
            variant_id="v3_kinetic_lyric",
            variant_type="kinetic_lyric",
            label="Kinetic Lyrics #1 — Cyan Word Pop",
            style_preset="cyan_pop",
            timeline=tl_k1,
            warning=tl_k1.warning,
        ),
        VariantPlanSpec(
            variant_id="v4_kinetic_lyric",
            variant_type="kinetic_lyric",
            label="Kinetic Lyrics #2 — Gold Center Cut",
            style_preset="gold_center",
            timeline=tl_k2,
            warning=tl_k2.warning,
        ),
        VariantPlanSpec(
            variant_id="v5_long_take_pov",
            variant_type="long_take_pov",
            label="7–8s Long-Take POV",
            style_preset="long_pov",
            timeline=tl_long,
            warning=long_warn,
        ),
    ]


TAG_KEYWORDS: dict[str, str] = {
    "crowd": "crowd",
    "audience": "crowd",
    "fire": "stage_fire",
    "pyro": "stage_fire",
    "light": "stage_lights",
    "close": "artist_closeup",
    "face": "artist_closeup",
    "entry": "artist_entry",
    "entrance": "artist_entry",
    "wide": "wide_stage",
    "silhouette": "silhouette",
}


def _heuristic_plan(current: Timeline, candidates: list[Shot], edit_prompt: str) -> EditPlan:
    """Deterministic keyword-based fallback when Gemini is unavailable."""
    p = edit_prompt.lower()
    pace: Pace = "faster" if re.search(r"fast|quick|speed", p) else "slower" if re.search(r"slow|longer", p) else "same"

    wanted = {tag for kw, tag in TAG_KEYWORDS.items() if kw in p}
    current_ids = [c.shot_id for c in current.clips]
    if wanted:
        tagged = [s.shot_id for s in candidates if wanted & set(s.tags)]
        others = [s.shot_id for s in candidates if s.shot_id not in tagged]
        seq: list[str] = []
        while tagged and len(seq) < 2 * len(current_ids):
            seq += tagged[:2] + others[:1]
            tagged, others = tagged[2:] + tagged[:2], others[1:] + others[:1]
        shot_ids = seq or current_ids
    else:
        shot_ids = current_ids

    m = re.search(r"(?:caption|hook|text|quote)(?:\s+to\b|\s*:)\s*[\"']?(.+?)[\"']?\s*$", edit_prompt, re.I)
    if m:
        return EditPlan(pace=pace, shot_ids=shot_ids, hook_action="replace", hook_text=m.group(1))
    if re.search(r"(remove|no|drop|delete)\s+(the\s+)?(caption|hook|text|quote)", p):
        return EditPlan(pace=pace, shot_ids=shot_ids, hook_action="remove", hook_text="")
    return EditPlan(pace=pace, shot_ids=shot_ids, hook_action="keep", hook_text="")


def _mutate_long_take(
    current_timeline: Timeline,
    shots: ShotsResult,
    edit_prompt: str,
    audio: AudioAnalysis,
) -> Timeline:
    """Re-edit a 7–8s single-take POV variant while keeping strictly ONE continuous uncut shot."""
    usable = [s for s in shots.shots if "unusable" not in s.tags] or list(shots.shots)
    long_pool = [s for s in usable if (s.end - s.start) >= LONG_TAKE_MIN_SEC - 1e-3] or usable
    plan = _heuristic_plan(current_timeline, long_pool, edit_prompt)

    current_sid = current_timeline.clips[0].shot_id if current_timeline.clips else None
    wanted = {tag for kw, tag in TAG_KEYWORDS.items() if kw in edit_prompt.lower()}
    if wanted:
        matching = [s for s in long_pool if wanted & set(s.tags)]
        chosen_sid = matching[0].shot_id if matching else current_sid
    elif re.search(r"swap|different|another|next|change shot", edit_prompt.lower()):
        alts = [s.shot_id for s in long_pool if s.shot_id != current_sid]
        chosen_sid = alts[0] if alts else current_sid
    else:
        chosen_sid = current_sid

    if plan.hook_action == "remove":
        quote = ""
    elif plan.hook_action == "replace" and plan.hook_text.strip():
        quote = plan.hook_text.strip()
    elif current_timeline.overlay_hook:
        quote = current_timeline.overlay_hook.text
    else:
        quote = FALLBACK_LONG_QUOTES[0]

    tl, _warn = _build_long_take_timeline(
        job_id=current_timeline.job_id,
        audio=audio,
        audio_source=current_timeline.audio.source_file,
        shots=shots,
        preferred_shot_id=chosen_sid,
        quote_text=quote if plan.hook_action != "remove" else " ",
        ai_disclosure_badge=current_timeline.ai_disclosure_badge,
    )
    if plan.hook_action == "remove":
        tl.overlay_hook = None
    return tl


def mutate_timeline(
    current_timeline: Timeline,
    shots: ShotsResult,
    edit_prompt: str,
    audio: AudioAnalysis | None = None,
    job_dir: str | None = None,
) -> Timeline:
    if audio is None:
        log.warning("mutate_timeline called without audio analysis; returning timeline unchanged")
        return current_timeline.model_copy(deep=True)

    if current_timeline.template == "long_take_pov":
        return _mutate_long_take(current_timeline, shots, edit_prompt, audio)

    period = _beat_period(audio, _window_beats(audio))
    k = _infer_beats_per_cut(current_timeline, audio)
    grids = {pace: build_grid(audio, _shift_pace(k, period, pace)) for pace in ("same", "faster", "slower")}
    # Min shot length from the current pace: the slowest pace would shrink the pool needlessly;
    # shots too short for a slower pace are handled by the clamp in _build_timeline.
    candidates, quality = _quality_candidates(shots, max(b - a for a, b in grids["same"].slots), job_dir)
    # Shots already in the edit stay eligible even if they fell out of the top 25.
    in_edit = {c.shot_id for c in current_timeline.clips}
    candidates += [s for s in shots.shots if s.shot_id in in_edit and s not in candidates]

    try:
        prompt = _mutate_prompt(
            current_timeline, candidates, {p: len(g.slots) for p, g in grids.items()}, edit_prompt
        )
        plan = _ask_gemini(prompt, EditPlan, MUTATE_TIMEOUT_MS)
        assert isinstance(plan, EditPlan)
    except Exception as exc:
        log.warning("Re-edit falling back to keyword heuristics: %s", exc)
        plan = _heuristic_plan(current_timeline, candidates, edit_prompt)

    grid = grids[plan.pace]
    total = grid.slots[-1][1]
    if plan.hook_action == "remove":
        hook = None
    elif plan.hook_action == "replace" and plan.hook_text.strip():
        hook = _hook(plan.hook_text, total)
    elif current_timeline.overlay_hook:
        hook = _hook(current_timeline.overlay_hook.text, total, y_pos=current_timeline.overlay_hook.y_pos)
    else:
        hook = None
    if _is_kinetic_template(current_timeline.template):
        hook = None  # lyric videos show lyrics only

    return _build_timeline(
        job_id=current_timeline.job_id,
        template=current_timeline.template,
        audio=audio,
        audio_source=current_timeline.audio.source_file,
        grid=grid,
        # An explicit request for wide shots lifts the 1-in-4 cap.
        shot_ids=_diversify(
            _fit_sequence(plan.shot_ids, candidates, len(grid.slots)),
            candidates,
            wide_share=0.5 if "wide" in edit_prompt.lower() else WIDE_SHARE,
        ),
        shots=shots,
        hook=hook,
        ai_disclosure_badge=current_timeline.ai_disclosure_badge,
        style_preset=current_timeline.style_preset,
        fallback_kinetic_on_empty=_is_kinetic_template(current_timeline.template),
        user_prompt=edit_prompt,
        quality=quality,
    )
