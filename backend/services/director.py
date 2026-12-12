"""Gemini EDL generator + prompt re-edit mutator. Owner: Dev 3.

Gemini only *picks* (a shot_id per beat slot, the hook text, the pace on re-edit);
Python builds the Timeline, so cut timings are always valid and on the beat.
Every Gemini call has 1 retry and a deterministic fallback.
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
)

log = logging.getLogger("clipper.director")

MIN_SLOT = 0.8
MAX_SLOT = 1.8
MAX_CANDIDATES = 25
QUALITY_POOL = 40  # shots sampled for moment quality before picking the top MAX_CANDIDATES
WIDE_PENALTY = 0.8  # wide stage shots look tiny once cropped to 9:16
WIDE_SHARE = 0.25  # at most ~1 in 4 cuts may be a wide stage shot
MAX_TIMELINE_SEC = 15.0
HOOK_DURATION = 4.5
# Gemini rejects deadlines under 10 s; real latency is ~0.5-2 s.
GENERATE_TIMEOUT_MS = 10_000
MUTATE_TIMEOUT_MS = 10_000
# Golden-ratio step: spreads repeated uses of one shot over different moments of it.
_REUSE_STEP = 0.381966

FALLBACK_HOOKS = [
    "this song would go platinum in the 2000s",
    "pov: you were in the front row for this",
    "the drop that broke the venue",
]

Pace = Literal["faster", "slower", "same"]


# --- Gemini response models (internal, not part of the shared contract) ------


class DirectorPick(BaseModel):
    shot_ids: list[str]
    hook_text: str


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
    # Sorted and de-duplicated: repeated beat times would create zero-length cuts.
    return sorted({round(b, 3) for b in audio.beats if w.start <= b <= w.end})


BEAT_MULTIPLES = (1, 2, 4, 8)
# An explicit "faster"/"slower" request may leave the default 0.8-1.8 s range.
PACE_MIN_SLOT = 0.4
PACE_MAX_SLOT = 2.5


def _default_beats_per_cut(period: float) -> int:
    """Smallest beat multiple inside MIN_SLOT..MAX_SLOT (fast, punchy cuts), else the closest."""
    in_range = [n for n in BEAT_MULTIPLES if MIN_SLOT <= n * period <= MAX_SLOT]
    if in_range:
        return in_range[0]
    return min(BEAT_MULTIPLES, key=lambda n: max(MIN_SLOT - n * period, n * period - MAX_SLOT))


def _shift_pace(k: int, period: float, pace: Pace) -> int:
    options = [n for n in BEAT_MULTIPLES if PACE_MIN_SLOT <= n * period <= PACE_MAX_SLOT] or [k]
    if pace == "faster":
        smaller = [n for n in options if n < k]
        return max(smaller) if smaller else min(options)
    if pace == "slower":
        larger = [n for n in options if n > k]
        return min(larger) if larger else max(options)
    return k


def build_grid(audio: AudioAnalysis, beats_per_cut: int | None = None) -> Grid:
    beats = _window_beats(audio)
    period = _beat_period(audio, beats)
    k = beats_per_cut or _default_beats_per_cut(period)

    if len(beats) < k + 1:
        # Beat tracking failed: uniform grid over the window.
        start = audio.best_window.start
        step = min(max(k * period, MIN_SLOT), MAX_SLOT)
        bounds = [start]
        while bounds[-1] + step <= min(audio.best_window.end, start + MAX_TIMELINE_SEC):
            bounds.append(bounds[-1] + step)
    else:
        start = beats[0]
        bounds = [b for b in beats[::k] if b - start <= MAX_TIMELINE_SEC]

    if len(bounds) < 2:
        bounds = [audio.best_window.start, audio.best_window.start + MIN_SLOT]

    slots = [(round(a - bounds[0], 3), round(b - bounds[0], 3)) for a, b in zip(bounds, bounds[1:])]
    return Grid(audio_start=round(bounds[0], 3), audio_end=round(bounds[-1], 3), beats_per_cut=k, slots=slots)


def _infer_beats_per_cut(timeline: Timeline, audio: AudioAnalysis) -> int:
    period = _beat_period(audio, _window_beats(audio))
    durations = [c.timeline_end - c.timeline_start for c in timeline.clips]
    if not durations or period <= 0:
        return _default_beats_per_cut(period)
    k = statistics.median(durations) / period
    return min(BEAT_MULTIPLES, key=lambda n: abs(n - k))


# --- candidates & timeline building -------------------------------------------


def _rank_key(s: Shot) -> tuple[bool, float]:
    # Gemini-tagged shots first (untagged ones were never looked at), wide shots penalised.
    penalty = WIDE_PENALTY if "wide_stage" in s.tags else 1.0
    return (bool(s.tags), s.composite_score * penalty)


def _candidates(
    shots: ShotsResult, min_len: float, quality: dict[str, list] | None = None, limit: int = MAX_CANDIDATES
) -> list[Shot]:
    usable = [s for s in shots.shots if "unusable" not in s.tags]
    ranked = sorted(usable or shots.shots, key=_rank_key, reverse=True)
    long_enough = [s for s in ranked if s.end - s.start >= min_len]
    pool = long_enough or ranked
    if quality:
        bright = [s for s in pool if moment_picker.has_clean_window(s, quality.get(s.shot_id, []), min_len)]
        if len(bright) >= 3:  # never filter down to (almost) nothing
            pool = bright
    return pool[:limit]


def _quality_candidates(
    shots: ShotsResult, min_len: float, job_dir: str | None
) -> tuple[list[Shot], dict[str, list]]:
    """Sample moment quality for the best shots, then drop shots that are dark throughout."""
    pool = _candidates(shots, min_len, limit=QUALITY_POOL)
    try:
        quality = moment_picker.load_or_sample(job_dir, pool)
    except Exception as exc:  # analysis must never break the edit
        log.warning("Moment sampling failed, using shot middles: %s", exc)
        quality = {}
    return _candidates(shots, min_len, quality), quality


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


def _fit_sequence(picks: list[str], candidates: list[Shot], n: int) -> list[str]:
    """Valid ids only, exactly n long, no two identical consecutive shots."""
    if not candidates:
        # Cycling an empty list below would never reach n.
        raise ValueError("No usable shots were found in the video. Try a longer or brighter clip.")
    valid = {s.shot_id for s in candidates}
    seq = [p for p in picks if p in valid]
    if not seq:
        seq = [s.shot_id for s in candidates]
    # Extend by cycling the picks (keeps the requested mix), then truncate.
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
    # Overlap, not containment: snapping audio_start to the first beat can cut into a word.
    words = [w for w in audio.words if w.end > grid.audio_start and w.start < grid.audio_end]
    lines: list[list] = []
    for w in words:
        if lines and len(lines[-1]) < 4 and w.start - lines[-1][-1].end <= 0.4:
            lines[-1].append(w)
        else:
            lines.append([w])
    return [
        LyricLine(
            text=" ".join(w.word.strip() for w in line),
            start=round(max(0.0, line[0].start - grid.audio_start), 3),
            end=round(min(grid.audio_end, line[-1].end) - grid.audio_start, 3),
        )
        for line in lines
    ]


def _hook(text: str, total: float) -> OverlayHook | None:
    text = text.strip()
    if not text:
        return None
    return OverlayHook(text=text, start=0.0, end=round(min(HOOK_DURATION, total), 3), y_pos=0.25)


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
    quality: dict[str, list] | None = None,
) -> Timeline:
    by_id = {s.shot_id: s for s in shots.shots}
    quality = quality or {}
    uses: dict[str, int] = {}
    clips: list[Clip] = []
    for i, ((t0, t1), sid) in enumerate(zip(grid.slots, shot_ids), start=1):
        shot = by_id[sid]
        length = t1 - t0
        # First use: middle of the shot. Reuses of a long take: other moments of it.
        n = uses.get(sid, 0)
        uses[sid] = n + 1
        windows = moment_picker.ranked_windows(shot, quality.get(sid, []), length)
        if n < len(windows):
            in_sec = windows[n]  # best (then next-best, non-overlapping) moment of the shot
        else:
            slack = max(0.0, (shot.end - shot.start) - length)
            in_sec = shot.start + slack * ((0.5 + n * _REUSE_STEP) % 1.0)
        # A shot shorter than its slot: end the cut at the shot's end instead of running
        # past it (past the last shot means past the end of the video, which desyncs audio).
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
    return Timeline(
        job_id=job_id,
        template=template,
        ai_disclosure_badge=ai_disclosure_badge,
        audio=TimelineAudio(source_file=audio_source, start=grid.audio_start, end=grid.audio_end),
        overlay_hook=hook,
        lyrics=_lyrics(audio, grid) if template == "kinetic_lyrics" else [],
        clips=clips,
    )


# --- Gemini -------------------------------------------------------------------


def _thinking_off(types):
    # 2.5 models take a token budget; 3.x models only accept a thinking level.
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
    raise RuntimeError(f"Gemini failed: {last_exc}")


def _shots_brief(candidates: list[Shot]) -> str:
    return json.dumps(
        [
            {
                "shot_id": s.shot_id,
                "tags": s.tags,
                "visual_energy": s.visual_energy,
                "score": round(s.composite_score, 2),
            }
            for s in candidates
        ]
    )


def _generate_prompt(candidates: list[Shot], grid: Grid, template: TemplateName, user_prompt: str) -> str:
    return f"""You are the editor of a vertical TikTok/Reels concert clip cut to the beat.

Template: {template} ({"hook caption over a POV concert montage" if template == "pov_concert_cut" else "lyrics revealed word by word"}).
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
    grid = build_grid(audio)
    candidates, quality = _quality_candidates(shots, max(b - a for a, b in grid.slots), job_dir)
    if not candidates:
        raise ValueError("No usable shots were found in the video. Try a longer or brighter clip.")

    try:
        pick = _ask_gemini(_generate_prompt(candidates, grid, template, user_prompt), DirectorPick, GENERATE_TIMEOUT_MS)
        assert isinstance(pick, DirectorPick)
        picks, hook_text = pick.shot_ids, pick.hook_text
    except Exception as exc:
        log.warning("Director falling back to score order: %s", exc)
        picks, hook_text = [s.shot_id for s in candidates], FALLBACK_HOOKS[0]

    total = grid.slots[-1][1]
    return _build_timeline(
        job_id=job_id,
        template=template,
        audio=audio,
        audio_source=audio_source,
        grid=grid,
        shot_ids=_diversify(_fit_sequence(picks, candidates, len(grid.slots)), candidates),
        shots=shots,
        # The lyric template shows lyrics only, like the reference clip.
        hook=_hook(hook_text, total) if template == "pov_concert_cut" else None,
        quality=quality,
    )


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
        # Interleave: two wanted shots for every other shot.
        seq: list[str] = []
        while tagged and len(seq) < 2 * len(current_ids):
            seq += tagged[:2] + others[:1]
            tagged, others = tagged[2:] + tagged[:2], others[1:] + others[:1]
        shot_ids = seq or current_ids
    else:
        shot_ids = current_ids

    m = re.search(r"(?:caption|hook|text)(?:\s+to\b|\s*:)\s*[\"']?(.+?)[\"']?\s*$", edit_prompt, re.I)
    if m:
        return EditPlan(pace=pace, shot_ids=shot_ids, hook_action="replace", hook_text=m.group(1))
    if re.search(r"(remove|no|drop|delete)\s+(the\s+)?(caption|hook|text)", p):
        return EditPlan(pace=pace, shot_ids=shot_ids, hook_action="remove", hook_text="")
    return EditPlan(pace=pace, shot_ids=shot_ids, hook_action="keep", hook_text="")


def mutate_timeline(
    current_timeline: Timeline,
    shots: ShotsResult,
    edit_prompt: str,
    audio: AudioAnalysis | None = None,
    job_dir: str | None = None,
) -> Timeline:
    if audio is None:
        # Without audio analysis we cannot rebuild the beat grid; keep the edit as is.
        log.warning("mutate_timeline called without audio analysis; returning timeline unchanged")
        return current_timeline.model_copy(deep=True)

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
        prompt = _mutate_prompt(current_timeline, candidates, {p: len(g.slots) for p, g in grids.items()}, edit_prompt)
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
        hook = _hook(current_timeline.overlay_hook.text, total)
    else:
        hook = None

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
        quality=quality,
    )
