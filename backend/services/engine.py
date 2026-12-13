"""Lyrics x footage edit engine (kinetic lyrics first).

    SONG MAP (song_map.py)        what is sung when: lines, words, sections, beats, energy
    FOOTAGE MAP (footage_map.py)  what every shot shows: description, singing?, size, mood
                     \\               /
                      PLANNER (LLM, text only) + recipe + user prompt
                        1. which lyric span (complete lines, 7-15 s)
                        2. for every beat slot: "sync" (the footage of that very moment)
                           or a montage shot from elsewhere in the video
                      BUILDER (Python, deterministic)
                        validates the plan and builds the Timeline

Lip-sync rule: a shot where someone is visibly singing may only be used *in sync*
(video_time = song_time + offset). Montage shots are crowd / stage / band moments.

Every LLM step has a deterministic fallback; the plan and the reasons are saved as
{job_dir}/engine_<variant>.json for inspection.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from pydantic import BaseModel, Field

from schemas import Clip, LyricLine, Shot, ShotsResult, Timeline, TimelineAudio
from services import moment_picker
from services.footage_map import ShotInfo
from services.song_map import SongLine, SongMap

log = logging.getLogger("clipper.engine")

SPAN_MIN, SPAN_MAX = 7.0, 15.0
MAX_LINE_GAP = 3.0  # a longer pause between lines ends a span
LEAD, TAIL = 0.5, 0.9  # video starts a bit before the first word, ends after the last
MIN_SLOT, MAX_SLOT = 0.8, 1.8
MONTAGE_POOL = 30
MAX_SPANS = 8
SPAN_TIMEOUT_MS = 10_000
SHOTS_TIMEOUT_MS = 12_000

# --- segments & scoring --------------------------------------------------------------
#
# The song is cut into candidate segments once (runs of complete lyric lines, 7-15 s) with
# strategy-independent features. Every strategy (backend/strategies/) then scores every
# segment in one pass; each strategy ranks the segments by its own score.


@dataclass
class Span:
    span_id: int
    lines: list[SongLine]
    start: float
    end: float
    score: float  # score of the strategy this span was ranked for
    sections: list[str]
    features: dict = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)  # strategy id -> score
    # "span": a 7-15 s run of lines (kinetic lyrics); "anchor": the 1-2 lines a short edit
    # puts on screen (hype_beat). A strategy scores the kinds in its `segment_kinds`.
    kind: str = "span"


# Chorus anchor: the lyric stanza a short-form edit puts on screen (hype_beat's close-up
# phase): every consecutive line of the chorus / hook unit starting at a line, until a section
# boundary or a real musical pause. Lines are always kept whole (never cut mid-line or
# mid-word). HOLD = how long the last word stays before the cut.
ANCHOR_MIN = 2.2
ANCHOR_MAX = 12.0  # ceiling for a 2-4 line stanza incl. the hold; a single longer line still counts
ANCHOR_MAX_LINES = 4
ANCHOR_HOLD = 0.8  # = text_overlay.BLOCK_HOLD: the lyric block clears exactly at the anchor end
ANCHOR_LINE_GAP = 1.5  # a longer pause between two lines ends the stanza


def is_chorus_line(line: SongLine) -> bool:
    """[Chorus]/[Refren] header, or an unlabelled hook found by song_map.mark_repeats."""
    return line.section == "chorus" or bool(getattr(line, "repeats", False))


@dataclass
class Anchor:
    lines: list[SongLine]  # the stanza's lines, all complete
    start: float  # first word starts (t_chorus_start)
    end: float  # last word end + hold, at least ANCHOR_MIN after start (t_chorus_end)
    words_end: float  # last word ends
    chorus: float  # share of anchor lines that are chorus lines


def _line_end(line: SongLine) -> float:
    return max(line.end, line.words[-1].end) if line.words else line.end


def same_stanza(prev: SongLine, nxt: SongLine) -> bool:
    """`nxt` continues `prev`'s stanza: same section and chorus-ness, no pause > ANCHOR_LINE_GAP."""
    return (bool(nxt.words) and nxt.start - _line_end(prev) <= ANCHOR_LINE_GAP
            and nxt.section == prev.section and is_chorus_line(nxt) == is_chorus_line(prev))


def chorus_anchor(lines: list[SongLine]) -> Anchor | None:
    """The stanza starting at the first of `lines`: following lines while they continue it
    (same_stanza), up to ANCHOR_MAX_LINES lines / ANCHOR_MAX seconds with the hold."""
    if not lines or not lines[0].words:
        return None
    start = lines[0].words[0].start
    kept = [lines[0]]
    for ln in lines[1:]:
        if (len(kept) >= ANCHOR_MAX_LINES or not same_stanza(kept[-1], ln)
                or _line_end(ln) + ANCHOR_HOLD - start > ANCHOR_MAX):
            break
        kept.append(ln)
    words_end = max(_line_end(ln) for ln in kept)
    end = max(words_end + ANCHOR_HOLD, start + ANCHOR_MIN)
    chorus = sum(is_chorus_line(ln) for ln in kept) / len(kept)
    return Anchor(kept, start, end, words_end, chorus)


def candidate_segments(song: SongMap) -> list[Span]:
    """Every run of complete lyric lines lasting SPAN_MIN..SPAN_MAX, with its features."""
    lines = sorted(song.lines, key=lambda ln: ln.start)
    segments: list[Span] = []
    for i in range(len(lines)):
        j = i
        while (j + 1 < len(lines) and lines[j + 1].start - lines[j].end <= MAX_LINE_GAP
               and lines[j + 1].end - lines[i].start <= SPAN_MAX):
            j += 1
        group = lines[i : j + 1]
        dur = group[-1].end - group[0].start
        if dur < SPAN_MIN:
            continue
        features = {
            "duration": round(dur, 3),
            "chorus_share": sum(ln.section == "chorus" for ln in group) / len(group),
            "confidence": sum(ln.confidence for ln in group) / len(group),
            "energy": song.energy_between(group[0].start, group[-1].end),
            "starts_section": float(i == 0 or lines[i - 1].section != group[0].section),
        }
        segments.append(Span(0, group, group[0].start, group[-1].end, 0.0,
                             sorted({ln.section for ln in group}), features))
    return segments


def anchor_segments(song: SongMap) -> list[Span]:
    """"Anchor" segments: the song cut into stanzas (chorus_anchor from the first line, then
    from the line after it, ...), so every anchor starts where a stanza starts. No minimum
    length, so a chorus followed by a pause counts too."""
    lines = sorted(song.lines, key=lambda ln: ln.start)
    out: list[Span] = []
    i = 0
    while i < len(lines):
        anchor = chorus_anchor(lines[i:])
        if anchor is None:
            i += 1
            continue
        group = anchor.lines
        conf = sum(ln.confidence for ln in group) / len(group)
        energy = song.energy_between(anchor.start, anchor.end)
        features = {
            "duration": round(anchor.end - anchor.start, 3),
            "chorus_share": sum(ln.section == "chorus" for ln in group) / len(group),
            "confidence": conf,
            "energy": energy,
            "starts_section": float(i == 0 or lines[i - 1].section != group[0].section),
            "anchor_chorus": round(anchor.chorus, 3),
            "anchor_energy": round(energy, 3),
            "anchor_confidence": round(conf, 3),
        }
        out.append(Span(0, group, anchor.start, anchor.end, 0.0, sorted({ln.section for ln in group}), features,
                        kind="anchor"))
        i += len(group)
    return out


def all_segments(song: SongMap) -> list[Span]:
    """Every candidate segment of every kind (the scoring pass runs on these)."""
    return candidate_segments(song) + anchor_segments(song)


def score_segments(segments: list[Span], strategies) -> None:
    """The shared scoring pass: every strategy scores every segment of the kinds it uses."""
    for seg in segments:
        seg.scores = {st.id: round(float(st.score(seg)), 3) for st in strategies
                      if seg.kind in getattr(st, "segment_kinds", ("span",))}


def rank_segments(segments: list[Span], strategy_id: str, limit: int = MAX_SPANS) -> list[Span]:
    """A strategy's best segments: by its score, dropping ones that mostly overlap a better one."""
    ranked = sorted((replace(s, score=s.scores[strategy_id]) for s in segments if strategy_id in s.scores),
                    key=lambda s: s.score, reverse=True)
    picked: list[Span] = []
    for sp in ranked:
        if all(min(sp.end, p.end) - max(sp.start, p.start) < 0.5 * (sp.end - sp.start) for p in picked):
            picked.append(sp)
        if len(picked) == limit:
            break
    for k, sp in enumerate(picked):
        sp.span_id = k
    return picked


def candidate_spans(song: SongMap, strategy=None) -> list[Span]:
    """Segments ranked for one strategy (default: kinetic lyrics)."""
    if strategy is None:
        from strategies import get

        strategy = get("kinetic_lyrics")
    segments = candidate_segments(song)
    score_segments(segments, [strategy])
    return rank_segments(segments, strategy.id)


# --- beat slots ---------------------------------------------------------------------


@dataclass
class Slot:
    index: int
    start: float  # song time
    end: float
    lyric: str = ""
    sync_shots: list[str] = field(default_factory=list)
    sync_ok: bool = False
    sync_desc: str = ""
    sync_singing: bool = False


def beat_slots(span: Span, beats: list[float], duration: float) -> list[tuple[float, float]]:
    a = span.start - LEAD
    b = span.end + TAIL
    before = [t for t in beats if t <= a]
    after = [t for t in beats if t >= b]
    a = before[-1] if before and a - before[-1] < 0.6 else max(0.0, a)
    b = after[0] if after and after[0] - b < 0.6 else b
    b = min(b, duration)
    inside = [t for t in beats if a < t < b]
    if len(inside) >= 2:
        period = sorted(y - x for x, y in zip(inside, inside[1:]))[len(inside) // 2]
        k = next((m for m in (1, 2, 4, 8) if period * m >= MIN_SLOT), 8)
        if period * k > MAX_SLOT and k > 1 and period * (k // 2) >= MIN_SLOT * 0.75:
            k //= 2
        cuts = inside[k - 1 :: k]
    else:
        n = max(1, round((b - a) / 1.2))
        cuts = [a + (b - a) * i / n for i in range(1, n)]
    bounds = [a] + [c for c in cuts if a + 0.4 < c < b - 0.4] + [b]
    return [(round(x, 3), round(y, 3)) for x, y in zip(bounds, bounds[1:])]


def _covering(shots: list[Shot], v0: float, v1: float) -> list[Shot]:
    return [s for s in shots if s.end > v0 + 1e-3 and s.start < v1 - 1e-3]


def build_slots(span: Span, song: SongMap, shots: list[Shot], footage: dict[str, ShotInfo],
                quality: dict[str, list], offset: float, video_dur: float) -> list[Slot]:
    words = [w for ln in span.lines for w in ln.words]
    out = []
    for i, (a, b) in enumerate(beat_slots(span, song.beats, song.duration)):
        sl = Slot(i, a, b)
        sl.lyric = " ".join(w.text for w in words if w.end > a and w.start < b)
        v0, v1 = a + offset, b + offset
        cover = sorted(_covering(shots, v0, v1), key=lambda s: s.start) if 0 <= v0 and v1 <= video_dur else []
        sl.sync_shots = [s.shot_id for s in cover]
        if cover:
            mid = (v0 + v1) / 2
            main = min(cover, key=lambda s: 0 if s.start <= mid < s.end else 1)
            info = footage.get(main.shot_id)
            sl.sync_desc = info.description if info else ", ".join(main.tags)
            sl.sync_singing = bool(info and info.lip_sync)
            lum = [smp.luma for s in cover for smp in quality.get(s.shot_id, []) if v0 <= smp.t < v1]
            sl.sync_ok = not lum or min(lum) >= moment_picker.DARK_LUMA
        out.append(sl)
    return out


# --- planner (LLM) --------------------------------------------------------------------


class SpanPick(BaseModel):
    span_id: int
    reason: str = ""


class ShotPlan(BaseModel):
    picks: list[str] = Field(description='one entry per slot: "sync" or a montage shot_id')
    reason: str = ""
    description: str = ""


def planner_chain() -> list[str]:
    """Planner providers to try, in order (config.PLANNER_PROVIDER): the preferred one first,
    the other as fallback; Qwen only when it can run here, Gemini only with an API key."""
    import config
    from services import footage_map

    qwen = ["qwen"] if footage_map.qwen_can_run()[0] else []
    gemini = ["gemini"] if config.GEMINI_API_KEY else []
    return gemini + qwen if config.PLANNER_PROVIDER == "gemini" else qwen + gemini


def _json_object(text: str) -> str:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in the answer")
    return text[start : end + 1]


def _ask_qwen(prompt: str, schema: type[BaseModel]) -> BaseModel:
    """The same planning prompt answered by the local Qwen model (JSON checked against the
    schema, one retry)."""
    from services import footage_map

    full = (prompt + "\n\nAnswer with one JSON object only, no other text, matching this JSON schema:\n"
            + json.dumps(schema.model_json_schema()))
    last: Exception | None = None
    for _ in range(2):
        try:
            return schema.model_validate_json(_json_object(footage_map.qwen_generate(full, max_tokens=700)))
        except Exception as exc:  # noqa: BLE001
            last = exc
    raise RuntimeError(f"Qwen planner failed: {last}")


def _ask(prompt: str, schema: type[BaseModel], timeout_ms: int) -> tuple[BaseModel, str]:
    """Ask the planner providers in order; returns (answer, provider). Raises if all fail."""
    errors = []
    for provider in planner_chain():
        try:
            if provider == "qwen":
                return _ask_qwen(prompt, schema), "qwen"
            from services.director import _ask_gemini  # shared Gemini client, retries + thinking off

            return _ask_gemini(prompt, schema, timeout_ms), "gemini"
        except Exception as exc:  # noqa: BLE001
            log.warning("Planner %s failed: %s", provider, exc)
            errors.append(f"{provider}: {exc}")
    raise RuntimeError("; ".join(errors) or "no planner available (no Qwen, no GEMINI_API_KEY)")


def _span_prompt(spans: list[Span], recipe: str, user_prompt: str) -> str:
    rows = []
    for sp in spans:
        text = " / ".join(ln.text for ln in sp.lines)
        rows.append(f"- span {sp.span_id}: {sp.end - sp.start:.1f}s, sections={','.join(sp.sections)}, "
                    f"lyrics: \"{text}\"")
    return (f"You are a music-video editor.\n{recipe}\n\nUser direction: {user_prompt or '(none)'}\n\n"
            f"Choose which part of the song to use. Candidate spans:\n" + "\n".join(rows)
            + "\n\nReturn span_id and a one-sentence reason.")


def _shots_prompt(slots: list[Slot], montage: list[ShotInfo], recipe: str, user_prompt: str) -> str:
    slot_rows = []
    for sl in slots:
        sync = ("not available" if not sl.sync_shots else
                ("too dark" if not sl.sync_ok else
                 f"{sl.sync_desc}{' (singer singing)' if sl.sync_singing else ''}"))
        slot_rows.append(f"- slot {sl.index} ({sl.end - sl.start:.1f}s) lyric: \"{sl.lyric or '-'}\" | sync footage: {sync}")
    shot_rows = [f"- {m.shot_id}: {m.description} | {m.shot_size}, {m.subject}, mood: {m.mood}, "
                 f"light: {m.lighting}, energy {m.energy}" for m in montage]
    return (f"You are a music-video editor.\n{recipe}\n\nUser direction: {user_prompt or '(none)'}\n\n"
            "For every slot choose either \"sync\" (show the footage recorded at that exact moment of the "
            "song; it is the only way to show someone singing) or the id of a montage shot below "
            "(shots from other moments; nobody is visibly singing in them).\n\n"
            f"Slots ({len(slots)}):\n" + "\n".join(slot_rows)
            + "\n\nMontage shots:\n" + "\n".join(shot_rows)
            + f"\n\nReturn picks: exactly {len(slots)} entries in slot order, a one-sentence reason, and "
            "description: one sentence (max 18 words) about THIS moment: what the lines are about and what "
            "the viewer sees (who sings, crowd, lights). Plain words. Never mention video, clip, lyrics, "
            "vertical or kinetic; never start with 'An energetic'; no ids.")


# --- builder -------------------------------------------------------------------------


def _montage_pool(shots: list[Shot], footage: dict[str, ShotInfo], quality: dict[str, list],
                  min_len: float) -> list[ShotInfo]:
    pool = []
    for s in shots:
        info = footage.get(s.shot_id)
        if info is None or info.lip_sync or "unusable" in s.tags or s.end - s.start < min_len:
            continue
        if info.source == "tags" and not s.tags:  # never looked at: could be a singing close-up
            continue
        if not moment_picker.has_clean_window(s, quality.get(s.shot_id, []), min_len):
            continue
        pool.append((s.composite_score + 0.03 * info.energy, info))
    pool.sort(key=lambda x: x[0], reverse=True)
    return [info for _, info in pool[:MONTAGE_POOL]]


def _fallback_picks(slots: list[Slot], montage: list[ShotInfo]) -> list[str]:
    """Sync on slots where a lyric line is being sung by a visible singer (and the first
    slot), montage elsewhere, rotating through the pool by subject for variety."""
    picks, k = [], 0
    for sl in slots:
        if sl.sync_ok and (sl.index == 0 or sl.sync_singing):
            picks.append("sync")
        elif montage:
            picks.append(montage[k % len(montage)].shot_id)
            k += 1
        else:
            picks.append("sync")
    return picks


def _validate(picks: list[str], slots: list[Slot], montage: list[ShotInfo]) -> tuple[list[str], list[str]]:
    """Enforce: right length, known ids, lip-sync rule, no dark sync, no back-to-back repeats."""
    pool_ids = [m.shot_id for m in montage]
    fixes: list[str] = []
    picks = (list(picks) + ["sync"] * len(slots))[: len(slots)]
    out: list[str] = []
    used: dict[str, int] = {}
    for sl, p in zip(slots, picks):
        p = p.strip()
        if p != "sync" and p not in pool_ids:
            fixes.append(f"slot {sl.index}: '{p}' is not a montage shot (singing or unknown) -> sync")
            p = "sync"
        if p == "sync" and not sl.sync_ok:
            alt = next((m for m in pool_ids if (not out or m != out[-1]) and used.get(m, 0) < 2), None)
            if alt:
                fixes.append(f"slot {sl.index}: sync footage unusable -> {alt}")
                p = alt
        if p != "sync" and out and p == out[-1]:
            alt = next((m for m in pool_ids if m != p and used.get(m, 0) < 2), None)
            if alt:
                fixes.append(f"slot {sl.index}: {p} twice in a row -> {alt}")
                p = alt
        used[p] = used.get(p, 0) + 1
        out.append(p)
    return out, fixes


def _sync_clips(sl: Slot, shots_by_id: dict[str, Shot], offset: float, t0: float) -> list[tuple]:
    """The footage of this exact moment, split where the original video cuts."""
    v0, v1 = sl.start + offset, sl.end + offset
    pieces = []
    for sid in sorted(sl.sync_shots, key=lambda i: shots_by_id[i].start):  # play order, not ranking
        s = shots_by_id[sid]
        a, b = max(v0, s.start), min(v1, s.end)
        if b - a > 1e-3:
            pieces.append([s, a, b])
    merged: list[list] = []
    for p in pieces:  # slivers under 0.25 s join their neighbour (keeps the neighbour's crop)
        if merged and p[2] - p[1] < 0.25:
            merged[-1][2] = p[2]
        elif merged and merged[-1][2] - merged[-1][1] < 0.25:
            merged[-1] = [p[0], merged[-1][1], p[2]]
        else:
            merged.append(p)
    return [(s, a, b, a - offset - t0) for s, a, b in merged]


def build_timeline(*, job_id: str, template: str, style_preset: str, slots: list[Slot], picks: list[str],
                   span: Span, shots: list[Shot], quality: dict[str, list], offset: float,
                   audio_source: str) -> Timeline:
    shots_by_id = {s.shot_id: s for s in shots}
    t0 = slots[0].start
    clips: list[Clip] = []
    uses: dict[str, int] = {}

    def add(shot: Shot, in_sec: float, out_sec: float, tl_start: float):
        clips.append(Clip(
            clip_id=f"c_{len(clips) + 1:02d}", shot_id=shot.shot_id, source_file="source.mp4",
            in_sec=round(in_sec, 3), out_sec=round(out_sec, 3), timeline_start=round(tl_start, 3),
            timeline_end=round(tl_start + out_sec - in_sec, 3), crop_x=shot.subject_x_center, tags=shot.tags,
        ))

    for sl, p in zip(slots, picks):
        length = sl.end - sl.start
        if p == "sync":
            pieces = _sync_clips(sl, shots_by_id, offset, t0)
            if pieces:
                for shot, a, b, tl in pieces:
                    add(shot, a, b, tl)
                continue
            # no footage at this moment (offset outside the video): best-scored long-enough shot
            p = max((s for s in shots if s.end - s.start >= length), key=lambda s: s.composite_score,
                    default=max(shots, key=lambda s: s.end - s.start)).shot_id
        shot = shots_by_id[p]
        n = uses.get(p, 0)
        uses[p] = n + 1
        windows = moment_picker.ranked_windows(shot, quality.get(p, []), length)
        in_sec = windows[n] if n < len(windows) else shot.start + max(0.0, shot.end - shot.start - length) / 2
        in_sec = max(shot.start, min(in_sec, shot.end - length))
        add(shot, in_sec, in_sec + length, sl.start - t0)

    lyrics = []
    for ln in span.lines:
        lyrics.append(LyricLine(text=ln.text, start=round(ln.start - t0, 3), end=round(ln.end - t0, 3)))
    return Timeline(
        job_id=job_id, template=template, style_preset=style_preset,
        audio=TimelineAudio(source_file=audio_source, start=round(t0, 3), end=round(slots[-1].end, 3)),
        overlay_hook=None, lyrics=lyrics, clips=clips,
    )


# --- public -------------------------------------------------------------------------


def _mmss(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def _fallback_description(span: Span) -> str:
    names = {"chorus": "Chorus", "pre_chorus": "Pre-chorus", "verse": "Verse", "bridge": "Bridge",
             "intro": "Intro", "outro": "Outro"}
    sections = " + ".join(dict.fromkeys(names.get(ln.section, "Lyrics") for ln in span.lines))
    return f"{sections}, {_mmss(span.start)}–{_mmss(span.end)}"


@dataclass
class EnginePlan:
    span_id: int
    span_reason: str
    span_source: str  # "qwen", "gemini" or "fallback"
    picks: list[str]
    shots_reason: str
    shots_source: str
    fixes: list[str]
    slots: list[dict]
    description: str = ""


def plan_clip(*, strategy, ranked: list[Span], song: SongMap, shots_result: ShotsResult,
              footage: dict[str, ShotInfo], quality: dict[str, list], offset: float, video_dur: float,
              job_id: str, audio_source: str, user_prompt: str = "", style_preset: str = "cyan_pop",
              avoid: list[tuple[float, float]] | None = None, job_dir: str | None = None,
              name: str = "clip") -> tuple[Timeline, EnginePlan]:
    """Plan one clip for `strategy` from its ranked segments (rank_segments)."""
    # Strategy-level timeline hook: a strategy with its own edit structure (e.g. hype_beat)
    # plans the clip itself; None keeps the beat-grid planner below.
    custom = strategy.plan_clip(
        ranked=ranked, song=song, shots_result=shots_result, footage=footage, quality=quality, offset=offset,
        video_dur=video_dur, job_id=job_id, audio_source=audio_source, user_prompt=user_prompt,
        style_preset=style_preset, avoid=avoid or [], job_dir=job_dir, name=name)
    if custom is not None:
        return custom
    recipe = strategy.recipe
    # `avoid`: song ranges already used by other clips; skip spans overlapping them by >25%.
    spans = [sp for sp in ranked
             if all(min(sp.end, b) - max(sp.start, a) < 0.25 * (sp.end - sp.start) for a, b in (avoid or []))]
    if not spans:
        raise ValueError("No lyric span long enough was found in the aligned lyrics.")
    shots = list(shots_result.shots)

    try:
        pick, span_src = _ask(_span_prompt(spans, recipe, user_prompt), SpanPick, SPAN_TIMEOUT_MS)
        span = next(sp for sp in spans if sp.span_id == pick.span_id)
        span_reason = pick.reason
    except Exception as exc:  # noqa: BLE001
        log.warning("Span planner fell back to the best-scored span: %s", exc)
        span, span_reason, span_src = spans[0], "highest score (chorus share, energy, confidence)", "fallback"

    slots = build_slots(span, song, shots, footage, quality, offset, video_dur)
    montage = _montage_pool(shots, footage, quality, max(sl.end - sl.start for sl in slots))
    try:
        plan, shots_src = _ask(_shots_prompt(slots, montage, recipe, user_prompt), ShotPlan, SHOTS_TIMEOUT_MS)
        raw_picks, shots_reason = plan.picks, plan.reason
        description = plan.description.strip() or _fallback_description(span)
    except Exception as exc:  # noqa: BLE001
        log.warning("Shot planner fell back to the rule-based plan: %s", exc)
        raw_picks, shots_reason, shots_src = _fallback_picks(slots, montage), "rule-based", "fallback"
        description = _fallback_description(span)
    picks, fixes = _validate(raw_picks, slots, montage)

    timeline = build_timeline(job_id=job_id, template=strategy.template, style_preset=style_preset, slots=slots,
                              picks=picks, span=span, shots=shots, quality=quality, offset=offset,
                              audio_source=audio_source)
    result = EnginePlan(span.span_id, span_reason, span_src, picks, shots_reason, shots_src, fixes,
                        [asdict(s) for s in slots], description)
    if job_dir:
        (Path(job_dir) / f"engine_{name}.json").write_text(
            json.dumps(asdict(result), ensure_ascii=False, indent=1), encoding="utf-8")
    return timeline, result
