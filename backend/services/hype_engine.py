"""hype_beat timeline: a 3-part concert edit built around one chorus hook.

    Phase 1  build-up   t_cs - T_intro .. t_cs   6-8 cuts of ~0.20 s, strictly alternating
                                                  Wide -> Three-Quarter -> ..., artist in every
                                                  shot, bright enough, no text
    Phase 2  close-up   t_cs .. t_ce             the artist in close-up for the WHOLE chorus
                                                  stanza (in sync when the live footage at that
                                                  moment is a clean close-up; else 1+ distinct
                                                  close shots chained, cut on a lyric-line
                                                  boundary, else a beat, else between two words;
                                                  never inside a word),
                                                  chorus words appear one by one
    Phase 3  payoff     t_ce .. t_ce + 3.0 s     a three-quarter (cowboy) shot of the artist,
                                                  held (2.0 s if no clean 3.0 s window), no text

t_cs / t_ce: where the chosen chorus stanza starts / ends in the song (engine.chorus_anchor:
whole lines, up to a section boundary or a pause > 1.5 s). All three phases play over ONE
continuous slice of the song (Timeline.audio). Every build-up cut point, and the drop onto the
close-up, is listed in Timeline.sfx_timestamps (the renderer layers the cut sound there).

Fully rule-based (no LLM): the structure is fixed and the choices come from the footage map
(shot_size, artist_visible) and the shot quality samples (moment_picker).

Lip-sync: build-up cuts are 0.2 s, too short to read lips, so singing shots may be used out
of sync there. For the close-up and the hold, footage of that very moment is preferred, then
shots where nobody is visibly singing; a singing shot out of sync is the last resort and is
reported in the plan's `fixes`.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from schemas import Clip, LyricLine, Shot, Timeline, TimelineAudio
from services import moment_picker
from services.engine import Anchor, EnginePlan, Slot, Span, _covering, _mmss, _sync_clips, chorus_anchor
from services.footage_map import ShotInfo
from services.renderer import PUNCH_SUFFIX

log = logging.getLogger("clipper.hype")

FPS = 30
INTRO_CUT = 0.20
CUT_MIN, CUT_MAX = 0.18, 0.24
INTRO_MAX = 1.6  # 4 pairs when they fit, else 3
OUTRO, OUTRO_SHORT = 3.0, 2.0
PUNCH_IN = 1.18
MIN_PIECE = 1.0  # shortest shot inside the close-up phase (s)
WORD_EDGE = 0.02  # a cut point this close to a word's edge counts as between words
PATTERN = ("wide", "three_quarter")


def intro_cut_length(beats: list[float], t: float) -> float:
    """~0.20 s, snapped to a beat subdivision (1, 1/2, 1/4 beat) when one is within
    CUT_MIN..CUT_MAX, then to whole frames."""
    cut = INTRO_CUT
    near = [b for b in beats if t - 8.0 <= b <= t + 2.0]
    if len(near) >= 3:
        period = float(np.median(np.diff(near)))
        best = min((period / k for k in (1, 2, 4)), key=lambda c: abs(c - INTRO_CUT))
        if CUT_MIN <= best <= CUT_MAX:
            cut = best
    frames = min(max(round(cut * FPS), int(np.ceil(CUT_MIN * FPS))), int(CUT_MAX * FPS))
    return frames / FPS


def intro_cut_count(cut: float, room: float) -> int:
    """6 or 8 cuts (3-4 Wide/Three-Quarter pairs) fitting INTRO_MAX and the song before t_cs."""
    for pairs in (4, 3):
        n = 2 * pairs
        if n * cut <= INTRO_MAX + 1e-6 and n * cut <= room + 1e-6:
            return n
    return 0


@dataclass
class _Cand:
    shot: Shot
    info: ShotInfo
    score: float


def _luma_ok(samples: list, v0: float, v1: float) -> bool:
    lum = [s.luma for s in samples if v0 <= s.t < v1]
    return not lum or min(lum) >= moment_picker.DARK_LUMA


def _candidates(shots: list[Shot], footage: dict[str, ShotInfo], quality: dict[str, list], length: float,
                size: str | None, artist: bool = True) -> list[_Cand]:
    out = []
    for s in shots:
        info = footage.get(s.shot_id)
        if info is None or "unusable" in s.tags or s.end - s.start < length - 1e-6:
            continue
        if (size and info.shot_size != size) or (artist and not info.artist_visible):
            continue
        if not moment_picker.has_clean_window(s, quality.get(s.shot_id, []), length):
            continue
        out.append(_Cand(s, info, s.composite_score + 0.03 * info.energy))
    out.sort(key=lambda c: c.score, reverse=True)
    return out


def _window(shot: Shot, samples: list, length: float, n: int) -> float:
    """Start of the n-th best clean window of `length` in the shot (fewer: the best one)."""
    windows = [w for w in moment_picker.ranked_windows(shot, samples, length) if _luma_ok(samples, w, w + length)]
    if windows:
        return windows[n % len(windows)]
    start = shot.start + max(0.0, shot.end - shot.start - length) / 2
    return max(shot.start, min(start, shot.end - length))


def _sync_ok(shots: list[Shot], footage: dict[str, ShotInfo], quality: dict[str, list], v0: float, v1: float,
             video_dur: float, size: str) -> list[str] | None:
    """Ids of the shots covering video v0..v1 when ALL are clean `size` shots of the artist."""
    if v0 < 0 or v1 > video_dur:
        return None
    cover = sorted(_covering(shots, v0, v1), key=lambda s: s.start)
    if not cover:
        return None
    reach = v0  # the shots must cover the whole range without a hole
    for s in cover:
        if s.start > reach + 1e-3:
            return None
        reach = max(reach, s.end)
    if reach < v1 - 1e-3:
        return None
    for s in cover:
        info = footage.get(s.shot_id)
        if (info is None or info.source == "tags" and not s.tags or "unusable" in s.tags
                or info.shot_size != size or not info.artist_visible
                or not _luma_ok(quality.get(s.shot_id, []), max(v0, s.start), min(v1, s.end))):
            return None
    return [s.shot_id for s in cover]


def _pick(cands: list[_Cand], used: dict[str, int], avoid_id: str | None = None,
          prefer_silent: bool = False, strict: bool = False) -> _Cand | None:
    """Best candidate: unused first (then least used), not `avoid_id` (if possible; never
    when `strict`), optionally nobody visibly singing first."""
    pool = [c for c in cands if c.shot.shot_id != avoid_id]
    if not pool and not strict:
        pool = cands
    if not pool:
        return None
    return min(pool, key=lambda c: (used.get(c.shot.shot_id, 0), c.info.lip_sync if prefer_silent else False,
                                    -c.score))


@dataclass
class _Cut:
    shot: Shot
    in_sec: float
    out_sec: float
    phase: str
    sync: bool
    zoom: float = 1.0


def build_hype_clip(*, anchor: Anchor, song, shots: list[Shot], footage: dict[str, ShotInfo],
                    quality: dict[str, list], offset: float, video_dur: float) -> tuple[list[_Cut], float, float, list[str]]:
    """The three phases for one chorus anchor: (cuts, audio start, audio end, fixes)."""
    fixes: list[str] = []
    used: dict[str, int] = {}
    t_cs, t_ce = anchor.start, anchor.end
    cuts: list[_Cut] = []

    # Phase 1: alternating Wide / Three-Quarter build-up.
    cut = intro_cut_length(song.beats, t_cs)
    n = intro_cut_count(cut, t_cs)
    if n == 0:
        raise ValueError("chorus starts too early for the build-up")
    t0 = t_cs - n * cut
    pools = {size: _candidates(shots, footage, quality, cut, size) for size in PATTERN}
    any_artist = _candidates(shots, footage, quality, cut, None)
    any_clean = _candidates(shots, footage, quality, cut, None, artist=False)
    prev = None
    for k in range(n):
        want = PATTERN[k % 2]
        pool = pools[want]
        if not pool:
            other = pools[PATTERN[(k + 1) % 2]]
            pool = other or any_artist or any_clean
            if k < 2:
                fixes.append(f"build-up: no clean {want} shot with the artist -> "
                             f"{'other framing' if other else 'any artist shot' if any_artist else 'any shot'}")
        c = _pick(pool, used, avoid_id=prev)
        if c is None:
            raise ValueError("no usable footage for the build-up")
        sid = c.shot.shot_id
        start = _window(c.shot, quality.get(sid, []), cut, used.get(sid, 0))
        used[sid] = used.get(sid, 0) + 1
        cuts.append(_Cut(c.shot, start, start + cut, "build_up", False))
        prev = sid
    by_id = {s.shot_id: s for s in shots}

    # Phase 2: close-up for the whole stanza; in sync when the live footage is a clean close-up.
    length2 = t_ce - t_cs
    sync_ids = _sync_ok(shots, footage, quality, t_cs + offset, t_ce + offset, video_dur, "close")
    if sync_ids:
        sl = Slot(0, t_cs, t_ce, sync_shots=sync_ids)
        for shot, a, b, _ in _sync_clips(sl, by_id, offset, t0):
            cuts.append(_Cut(shot, a, b, "close_up", True))
            used[shot.shot_id] = used.get(shot.shot_id, 0) + 1
    else:
        points = cut_points(anchor, song.beats)
        sync_at = lambda a, b: _sync_ok(shots, footage, quality, t_cs + a + offset, t_cs + b + offset,  # noqa: E731
                                        video_dur, "close")
        for piece in _close_up(shots, footage, quality, length2, used, prev, fixes, points, sync_at):
            sid = piece.shot.shot_id
            used[sid] = used.get(sid, 0) + 1
            if piece.sync is not None:  # footage of this very moment
                v0 = t_cs + piece.sync + offset
                cuts.append(_Cut(piece.shot, v0, v0 + piece.length, "close_up", True))
                continue
            start = _window(piece.shot, quality.get(sid, []), piece.length, used[sid] - 1)
            cuts.append(_Cut(piece.shot, start, start + piece.length, "close_up", False, piece.zoom))
    prev = cuts[-1].shot.shot_id

    # Phase 3: three-quarter (cowboy) hold, 3.0 s (2.0 s if no clean 3.0 s window).
    payoff: _Cut | None = None
    for length3 in (OUTRO, OUTRO_SHORT):
        if t_ce + length3 > song.duration + 1e-6:
            continue
        sync_ids = _sync_ok(shots, footage, quality, t_ce + offset, t_ce + length3 + offset, video_dur,
                            "three_quarter")
        if sync_ids and len(sync_ids) == 1:  # one continuous hold, no cut inside it
            shot = by_id[sync_ids[0]]
            payoff = _Cut(shot, t_ce + offset, t_ce + length3 + offset, "payoff", True)
            break
        # strict: the hold never repeats the close-up's shot (that would read as a jump cut)
        c = _pick(_candidates(shots, footage, quality, length3, "three_quarter"), used, avoid_id=prev,
                  prefer_silent=True, strict=True)
        if c is not None:
            sid = c.shot.shot_id
            start = _window(c.shot, quality.get(sid, []), length3, used.get(sid, 0))
            payoff = _Cut(c.shot, start, start + length3, "payoff", False)
            if c.info.lip_sync:
                fixes.append(f"payoff: {sid} shows singing out of sync (no clean silent three-quarter shot)")
            break
    if payoff is None:
        length3 = min(OUTRO_SHORT, max(0.0, song.duration - t_ce))
        c = _pick(_candidates(shots, footage, quality, length3, None), used, avoid_id=prev, prefer_silent=True,
                  strict=True)
        if c is None or length3 < 1.0:
            raise ValueError("no artist shot for the payoff hold")
        fixes.append(f"payoff: no clean three-quarter shot -> {c.info.shot_size} {c.shot.shot_id}")
        start = _window(c.shot, quality.get(c.shot.shot_id, []), length3, used.get(c.shot.shot_id, 0))
        payoff = _Cut(c.shot, start, start + length3, "payoff", False)
    cuts.append(payoff)
    audio_end = t_ce + (payoff.out_sec - payoff.in_sec)
    return cuts, t0, audio_end, fixes


@dataclass
class _Piece:
    shot: Shot
    length: float
    zoom: float = 1.0
    sync: float | None = None  # phase-relative start when this piece is the live footage of the moment


def _inside_word(t: float, words) -> bool:
    return any(w.start + WORD_EDGE < t < w.end - WORD_EDGE for w in words)


def cut_points(anchor: Anchor, beats: list[float]) -> tuple[list[float], ...]:
    """Where the close-up may cut to another shot, relative to t_cs, frame-snapped, best kind
    first: (lyric-line boundaries, beats between words, word boundaries). Never inside a
    sung word (dense rap lines may only offer the boundaries between two words)."""
    words = [w for ln in anchor.lines for w in ln.words]
    t_cs, t_ce = anchor.start, anchor.end

    def ok(t: float) -> float | None:
        rel = round((t - t_cs) * FPS) / FPS
        if MIN_PIECE - 1e-6 <= rel <= t_ce - t_cs - MIN_PIECE + 1e-6 and not _inside_word(t_cs + rel, words):
            return rel
        return None

    lines = []
    for a, b in zip(anchor.lines, anchor.lines[1:]):
        a_end = max(a.end, a.words[-1].end) if a.words else a.end
        b_start = b.words[0].start if b.words else b.start
        for t in (b_start, (a_end + b_start) / 2, a_end):  # the new line's first word, else the gap
            rel = ok(t)
            if rel is not None:
                lines.append(rel)
                break
    beat_pts = {r for r in (ok(b) for b in beats if t_cs < b < t_ce) if r is not None} - set(lines)
    word_pts = {r for r in (ok(w.end) for w in words) if r is not None} - set(lines) - beat_pts
    return sorted(set(lines)), sorted(beat_pts), sorted(word_pts)


def _chain(shots: list[Shot], footage: dict[str, ShotInfo], quality: dict[str, list], length: float,
           used: dict[str, int], prev: str | None, points: tuple[list[float], ...], size: str | None,
           zoom: float, sync_at=None) -> list[_Piece] | None:
    """Fill 0..length with shots of `size`: each piece as long as possible (the whole phase,
    else up to the furthest line boundary, else the furthest beat, else the furthest word
    boundary), consecutive pieces from different shots, the live footage of the moment first
    when it qualifies (sync_at)."""
    local = dict(used)
    pieces: list[_Piece] = []
    cur, prev_id = 0.0, prev
    while length - cur > 1e-6:
        ends = [length]
        for kind in points:  # line boundaries, then beats, then word boundaries
            ends += [p for p in reversed(kind) if p > cur + MIN_PIECE - 1e-6 and length - p >= MIN_PIECE - 1e-6]
        piece = None
        for end in ends:
            seg = round((end - cur) * FPS) / FPS if end < length else length - cur
            ids = sync_at(cur, end) if sync_at else None
            if ids and len(ids) == 1 and ids[0] != prev_id:
                piece = _Piece(next(s for s in shots if s.shot_id == ids[0]), seg, 1.0, cur)
                break
            c = _pick(_candidates(shots, footage, quality, seg, size), local, avoid_id=prev_id,
                      prefer_silent=True, strict=True)
            if c is not None:
                piece = _Piece(c.shot, seg, zoom)
                break
        if piece is None:
            return None
        pieces.append(piece)
        local[piece.shot.shot_id] = local.get(piece.shot.shot_id, 0) + 1
        prev_id = piece.shot.shot_id
        cur += piece.length
    return pieces


def _close_up(shots: list[Shot], footage: dict[str, ShotInfo], quality: dict[str, list], length: float,
              used: dict[str, int], prev: str | None, fixes: list[str],
              points: tuple[list[float], ...] = (), sync_at=None) -> list[_Piece]:
    """Close-up phase: close shots of the artist (one, or several chained on line boundaries /
    beats); else three-quarter shots punched in PUNCH_IN x; else artist shots of any size."""
    pieces = _chain(shots, footage, quality, length, used, prev, points, "close", 1.0, sync_at)
    if pieces and len(pieces) > 1:
        fixes.append(f"close-up: no single close shot of {length:.1f}s -> {len(pieces)} close shots chained")
    if not pieces:
        pieces = _chain(shots, footage, quality, length, used, prev, points, "three_quarter", PUNCH_IN)
        if pieces:
            fixes.append(f"close-up: no close shot -> three-quarter {'+'.join(p.shot.shot_id for p in pieces)} "
                         f"punched in {PUNCH_IN}x")
    if not pieces:
        pieces = _chain(shots, footage, quality, length, used, prev, points, None, 1.0)
        if not pieces:
            raise ValueError("no artist shot long enough for the close-up")
        fixes.append("close-up: no close or three-quarter shot -> "
                     + ", ".join(f"{footage[p.shot.shot_id].shot_size} {p.shot.shot_id}" for p in pieces))
    for p in pieces:
        if p.sync is None and footage[p.shot.shot_id].lip_sync:
            fixes.append(f"close-up: {p.shot.shot_id} shows singing out of sync (no clean silent close-up)")
    return pieces


def _window_overlaps(a0: float, a1: float, avoid: list[tuple[float, float]]) -> bool:
    return any(min(a1, b) - max(a0, a) > 0.25 * (a1 - a0) for a, b in avoid)


def plan_hype_clip(*, ranked: list[Span], song, shots_result, footage: dict[str, ShotInfo], quality: dict[str, list],
                   offset: float, video_dur: float, job_id: str, audio_source: str, style_preset: str,
                   template: str, avoid: list[tuple[float, float]], job_dir: str | None, name: str,
                   **_ignored) -> tuple[Timeline, EnginePlan]:
    """Best-ranked chorus anchor that yields a full 3-phase edit (and doesn't reuse a song
    part from `avoid`)."""
    shots = list(shots_result.shots)
    spans = [sp for sp in ranked if sp.features.get("anchor_chorus") is not None]
    if any(sp.features["anchor_chorus"] > 0 for sp in spans):
        spans = [sp for sp in spans if sp.features["anchor_chorus"] > 0]
    errors = []
    for span in spans:
        lines = sorted(song.lines, key=lambda ln: ln.start)
        first = next((i for i, ln in enumerate(lines) if abs(ln.start - span.start) < 1e-6), None)
        anchor = chorus_anchor(lines[first:]) if first is not None else None
        if anchor is None:
            continue
        try:
            cuts, t0, t1, fixes = build_hype_clip(anchor=anchor, song=song, shots=shots, footage=footage,
                                                  quality=quality, offset=offset, video_dur=video_dur)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if _window_overlaps(t0, t1, avoid):
            continue
        return _finish(anchor=anchor, span=span, cuts=cuts, t0=t0, t1=t1, fixes=fixes, footage=footage,
                       job_id=job_id, audio_source=audio_source, style_preset=style_preset, template=template,
                       job_dir=job_dir, name=name)
    raise ValueError("No chorus moment could be turned into a hype edit" + (f" ({errors[0]})" if errors else ""))


def _finish(*, anchor: Anchor, span: Span, cuts: list[_Cut], t0: float, t1: float, fixes: list[str],
            footage: dict[str, ShotInfo], job_id: str, audio_source: str, style_preset: str, template: str,
            job_dir: str | None, name: str) -> tuple[Timeline, EnginePlan]:
    clips: list[Clip] = []
    cut_rows: list[dict] = []
    cursor = 0.0
    for k, c in enumerate(cuts, start=1):
        dur = c.out_sec - c.in_sec
        zoom_tag = f"{PUNCH_SUFFIX}{round(c.zoom * 100)}" if c.zoom > 1.0 else ""
        clip_id = f"c_{k:02d}{zoom_tag}"
        clips.append(Clip(
            clip_id=clip_id, shot_id=c.shot.shot_id, source_file="source.mp4", in_sec=round(c.in_sec, 3),
            out_sec=round(c.out_sec, 3), timeline_start=round(cursor, 3), timeline_end=round(cursor + dur, 3),
            crop_x=c.shot.subject_x_center, tags=c.shot.tags,
        ))
        info = footage.get(c.shot.shot_id)
        cut_rows.append({
            "clip_id": clip_id, "phase": c.phase, "shot_id": c.shot.shot_id,
            "shot_size": info.shot_size if info else "", "artist_visible": bool(info and info.artist_visible),
            "start": round(cursor, 3), "duration": round(dur, 3), "has_lyrics": c.phase == "close_up",
            "sync": c.sync, "zoom": c.zoom,
        })
        cursor += dur
    lyrics = [LyricLine(text=ln.text, start=round(ln.start - t0, 3), end=round(ln.end - t0, 3))
              for ln in anchor.lines]
    # The cut sound: on every build-up cut point and on the drop onto the close-up.
    sfx = [r["start"] for r in cut_rows if r["phase"] == "build_up"]
    sfx += [r["start"] for r in cut_rows if r["phase"] == "close_up"][:1]
    timeline = Timeline(
        job_id=job_id, template=template, style_preset=style_preset,
        audio=TimelineAudio(source_file=audio_source, start=round(t0, 3), end=round(t1, 3)),
        overlay_hook=None, lyrics=lyrics, clips=clips, sfx_timestamps=sfx,
    )
    section = "Chorus" if anchor.chorus > 0 else "Hook"
    plan = EnginePlan(
        span_id=span.span_id, span_reason=f"chorus anchor at {_mmss(anchor.start)} (score {span.score:.2f})",
        span_source="rules", picks=[f"{r['phase']}:{r['shot_id']}" for r in cut_rows],
        shots_reason="build-up wide/three-quarter alternation, chorus close-up, three-quarter hold",
        shots_source="rules", fixes=fixes, slots=cut_rows,
        description=f"{section}, {_mmss(t0)}–{_mmss(t1)}",
    )
    if job_dir:
        (Path(job_dir) / f"engine_{name}.json").write_text(
            json.dumps(asdict(plan), ensure_ascii=False, indent=1), encoding="utf-8")
    return timeline, plan
