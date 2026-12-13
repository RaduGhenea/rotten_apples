"""Call to Action: a 7-8 s montage over the song's biggest chorus with one caption on screen.

    window   the highest-energy chorus stanza (strategies/cta.py ranks the anchors), cut to
             7.0-8.0 s: starts on the beat at / just before the stanza's first word and ends
             on a beat 7.0-8.0 s later (no beat there: exactly 7.5 s, frame-snapped)
    cuts     3-5 cuts of ~1.5-2.5 s, cut on beats, alternating framings
             (wide -> three-quarter -> crowd -> ...), never the same shot twice in a row
    picture  bright clean windows (moment_picker) of wide stage / three-quarter / crowd
             shots. A shot where someone visibly sings is used only when it IS the live
             footage of that moment (in sync); never as montage
    audio    one continuous slice of the song; no cut SFX
    text     only the CTA caption (Timeline.overlay_hook, the whole clip, upper-middle) and
             the AI-Assisted Edit badge: no lyrics

Fully rule-based (no LLM).
"""

from __future__ import annotations

import itertools
import json
import logging
import re
from dataclasses import asdict
from pathlib import Path

from schemas import Clip, OverlayHook, Shot, Timeline, TimelineAudio
from services import moment_picker
from services.engine import EnginePlan, Span, _covering, _mmss, chorus_anchor
from services.footage_map import ShotInfo
from services.hype_engine import _luma_ok, _window, _window_overlaps

log = logging.getLogger("clipper.cta")

FPS = 30
WIN_MIN, WIN_MAX, WIN_TARGET = 7.0, 8.0, 7.5
LEAD_MAX = 0.6  # the window may start this long before the chorus's first word (on a beat)
CUT_MIN, CUT_MAX = 1.5, 2.5
CAPTION_Y = 0.38  # top of the caption block (share of the 1920 px height)

PATTERN = ("wide", "three_quarter", "crowd")

CTA_CAPTIONS: tuple[str, ...] = (
    "Ce piesă vrei să auzi live anul ăsta? Scrie în comentarii.",
    "Ce artist vrei neapărat să vezi anul ăsta pe scenă?",
    "Zi sincer, vii la festival anul ăsta sau iar găsești scuze?",
    "Trimite-i asta prietenului care încă nu și-a luat bilet.",
    "Cine conduce anul ăsta până la mare? Trimite-i clipul.",
    "Anulează tot ce ai în plan și ia-ți bilet din profil.",
    "Ți-am zis să vii data trecută, vezi ce ai pierdut?",
    "Lasă stresul cu examenele și hai la vară. Trimite pe grup.",
    "Cine vine sigur la ediția de anul ăsta? Scrie jos.",
    "Dacă aveai nevoie de un semn să-ți iei bilet, ăsta e.",
    "Nu veni singur la vară, trimite-i asta omului tău de bază.",
    "Cine a fost și anul trecut? Scrie în comentarii cum a fost.",
    "O seară ca asta nu ai cum să ratezi. Salvează clipul.",
    "Cât mai așteptăm până ne strângem iar toți? Pune asta pe grup.",
    "Aici trebuia să fii și tu. Ne vedem la ediția asta?",
    "Ia-ți liber de pe acum, biletele sunt deja în profil.",
    "Pe cine vrei să prinzi neapărat în primul rând anul ăsta?",
    "Care a fost cel mai tare concert pe care l-ai prins aici? Zi jos.",
    "Cu cine vii sigur la festivalul de anul ăsta? Trimite-i asta.",
    "Nu mai sta pe gânduri, intră în profil până nu cresc prețurile.",
)

_PROMPT_CAPTION = re.compile(r"""^\s*(?:caption|cta|text)\s*[:=]\s*(.+?)\s*$|^\s*["“„](.+?)["”]\s*$""",
                             re.IGNORECASE | re.DOTALL)


def clip_index(name: str) -> int:
    """0-based index from a clip id like cta_03 (0 when it has no number)."""
    m = re.search(r"(\d+)$", name or "")
    return max(0, int(m.group(1)) - 1) if m else 0


def pick_caption(index: int, user_prompt: str = "") -> str:
    """Custom text when the prompt gives one ("caption: ..." or a quoted line), else the
    index-th approved caption (distinct across a job's clips until the list wraps)."""
    m = _PROMPT_CAPTION.match(user_prompt or "")
    if m:
        text = (m.group(1) or m.group(2) or "").strip()
        if text:
            return text
    return CTA_CAPTIONS[index % len(CTA_CAPTIONS)]


def _frame(t: float) -> float:
    return round(t * FPS) / FPS


def cta_window(start: float, beats: list[float], song_duration: float) -> tuple[float, float] | None:
    """(t0, t1) song seconds, 7.0-8.0 s long: t0 on the beat at / just before `start`
    (within LEAD_MAX), t1 on the beat closest to t0 + 7.5 within 7.0..8.0 s."""
    before = [b for b in beats if start - LEAD_MAX <= b <= start + 0.05]
    t0 = _frame(max(before) if before else start)
    ends = [b for b in beats if t0 + WIN_MIN - 1e-6 <= b <= t0 + WIN_MAX + 1e-6]
    t1 = min(ends, key=lambda b: abs(b - t0 - WIN_TARGET)) if ends else t0 + WIN_TARGET
    t1 = _frame(t1)
    t1 = min(t1, t0 + WIN_MAX)  # frame snapping never pushes it past 8.0 s
    if t1 > song_duration + 1e-6 or t1 - t0 < WIN_MIN - 1e-6:
        return None
    return t0, t1


def cut_lengths(t0: float, t1: float, beats: list[float]) -> list[float]:
    """3-5 pieces of CUT_MIN..CUT_MAX s filling t0..t1, boundaries on beats when possible
    (even split, frame-snapped, otherwise)."""
    total = t1 - t0
    inside = [b - t0 for b in beats if t0 < b < t1]
    for n in (4, 3, 5):
        if not CUT_MIN * n - 1e-6 <= total <= CUT_MAX * n + 1e-6:
            continue
        bounds, prev = [], 0.0
        for k in range(1, n):
            target = total * k / n
            near = [b for b in inside if CUT_MIN - 1e-6 <= b - prev <= CUT_MAX + 1e-6
                    and CUT_MIN * (n - k) - 1e-6 <= total - b <= CUT_MAX * (n - k) + 1e-6]
            b = min(near, key=lambda x: abs(x - target)) if near else target
            b = _frame(b)
            bounds.append(b)
            prev = b
        edges = [0.0, *bounds, total]
        lengths = [round(b - a, 4) for a, b in itertools.pairwise(edges)]
        if all(CUT_MIN - 0.04 <= x <= CUT_MAX + 0.04 for x in lengths):
            return lengths
    n = max(3, min(5, round(total / 2.0)))
    edges = [0.0, *(_frame(total * k / n) for k in range(1, n)), total]
    return [round(b - a, 4) for a, b in itertools.pairwise(edges)]


def _kind(shot: Shot, info: ShotInfo) -> str:
    if info.subject == "crowd" or ("crowd" in shot.tags and not info.artist_visible):
        return "crowd"
    return info.shot_size


def _montage(shots: list[Shot], footage: dict[str, ShotInfo], quality: dict[str, list], length: float,
             kind: str | None) -> list[tuple[Shot, ShotInfo, float]]:
    """Clean montage candidates of `kind` (None: any), best first. Never a visible singer
    (lip_sync): that only goes in where it is in sync."""
    out = []
    for s in shots:
        info = footage.get(s.shot_id)
        if info is None or "unusable" in s.tags or info.lip_sync or s.end - s.start < length - 1e-6:
            continue
        if kind and _kind(s, info) != kind:
            continue
        if kind in ("wide", "three_quarter") and not info.artist_visible and info.subject != "stage":
            continue
        if not moment_picker.has_clean_window(s, quality.get(s.shot_id, []), length):
            continue
        out.append((s, info, s.composite_score + 0.03 * info.energy))
    out.sort(key=lambda c: c[2], reverse=True)
    return out


def _live(shots: list[Shot], footage: dict[str, ShotInfo], quality: dict[str, list], v0: float, v1: float,
          video_dur: float) -> Shot | None:
    """The one clean described shot covering video v0..v1 (the live footage of the moment)."""
    if v0 < 0 or v1 > video_dur:
        return None
    cover = _covering(shots, v0, v1)
    if len(cover) != 1:
        return None
    s = cover[0]
    info = footage.get(s.shot_id)
    if (info is None or "unusable" in s.tags or s.start > v0 + 1e-3 or s.end < v1 - 1e-3
            or not _luma_ok(quality.get(s.shot_id, []), v0, v1)):
        return None
    return s


def build_cta_cuts(*, t0: float, t1: float, song, shots: list[Shot], footage: dict[str, ShotInfo],
                   quality: dict[str, list], offset: float, video_dur: float, seed: int = 0
                   ) -> tuple[list[tuple[Shot, float, float, bool]], list[str]]:
    """[(shot, in_sec, out_sec, sync)] for t0..t1 and the fixes made. Framings follow PATTERN
    but never repeat back to back (a framing the footage lacks is skipped); `seed` (the clip's
    index) makes a job's clips start from different good shots."""
    fixes: list[str] = []
    used: dict[str, int] = {}
    cuts: list[tuple[Shot, float, float, bool]] = []
    prev_id, prev_kind = None, None
    cursor = t0
    for k, length in enumerate(cut_lengths(t0, t1, song.beats)):
        rotation = PATTERN[k % len(PATTERN):] + PATTERN[:k % len(PATTERN)]
        fresh = [w for w in rotation if w != prev_kind]
        # Live footage of this very moment in a new framing (a visible singer is fine: in sync).
        live = _live(shots, footage, quality, cursor + offset, cursor + length + offset, video_dur)
        if live is not None and live.shot_id != prev_id and _kind(live, footage[live.shot_id]) in fresh:
            v0 = cursor + offset
            cuts.append((live, v0, v0 + length, True))
        else:
            pick = None
            for kind in [*fresh, prev_kind, None]:
                pool = [c for c in _montage(shots, footage, quality, length, kind) if c[0].shot_id != prev_id]
                if not pool:
                    continue
                least = min(used.get(c[0].shot_id, 0) for c in pool)
                top = [c for c in pool if used.get(c[0].shot_id, 0) == least][:3]
                pick = top[seed % len(top)]  # clip n starts from its n-th best shot
                if kind not in fresh:
                    fixes.append(f"cut {k + 1}: only {kind or 'any'} footage left -> {pick[0].shot_id} "
                                 f"(same framing as the cut before)" if kind else
                                 f"cut {k + 1}: no clean framed shot -> {pick[0].shot_id}")
                break
            if pick is None:
                raise ValueError(f"no clean montage shot of {length:.1f}s for cut {k + 1}")
            shot = pick[0]
            start = _window(shot, quality.get(shot.shot_id, []), length, used.get(shot.shot_id, 0) + seed)
            cuts.append((shot, start, start + length, False))
        sid = cuts[-1][0].shot_id
        used[sid] = used.get(sid, 0) + 1
        prev_id, prev_kind = sid, _kind(cuts[-1][0], footage[sid])
        cursor += length
    return cuts, fixes


def plan_cta_clip(*, ranked: list[Span], song, shots_result, footage: dict[str, ShotInfo], quality: dict[str, list],
                  offset: float, video_dur: float, job_id: str, audio_source: str, style_preset: str,
                  template: str, avoid: list[tuple[float, float]], job_dir: str | None, name: str,
                  user_prompt: str = "", **_ignored) -> tuple[Timeline, EnginePlan]:
    """The best-ranked chorus anchor (not overlapping `avoid`) that yields a full montage."""
    shots = list(shots_result.shots)
    lines = sorted(song.lines, key=lambda ln: ln.start)
    errors: list[str] = []
    for span in ranked:
        first = next((i for i, ln in enumerate(lines) if abs(ln.start - span.start) < 1e-6), None)
        anchor = chorus_anchor(lines[first:]) if first is not None else None
        start = anchor.start if anchor else span.start
        win = cta_window(start, song.beats, song.duration)
        if win is None or _window_overlaps(*win, avoid):
            continue
        t0, t1 = win
        try:
            cuts, fixes = build_cta_cuts(t0=t0, t1=t1, song=song, shots=shots, footage=footage, quality=quality,
                                         offset=offset, video_dur=video_dur, seed=clip_index(name))
        except ValueError as exc:
            errors.append(str(exc))
            continue
        return _finish(span=span, cuts=cuts, t0=t0, t1=t1, fixes=fixes, footage=footage, job_id=job_id,
                       audio_source=audio_source, style_preset=style_preset, template=template,
                       caption=pick_caption(clip_index(name), user_prompt), job_dir=job_dir, name=name)
    raise ValueError("No chorus could be turned into a call-to-action clip" + (f" ({errors[0]})" if errors else ""))


def _finish(*, span: Span, cuts, t0: float, t1: float, fixes: list[str], footage: dict[str, ShotInfo], job_id: str,
            audio_source: str, style_preset: str, template: str, caption: str, job_dir: str | None,
            name: str) -> tuple[Timeline, EnginePlan]:
    clips: list[Clip] = []
    rows: list[dict] = []
    cursor = 0.0
    for k, (shot, a, b, sync) in enumerate(cuts, start=1):
        dur = b - a
        clips.append(Clip(
            clip_id=f"c_{k:02d}", shot_id=shot.shot_id, source_file="source.mp4", in_sec=round(a, 3),
            out_sec=round(b, 3), timeline_start=round(cursor, 3), timeline_end=round(cursor + dur, 3),
            crop_x=shot.subject_x_center, tags=shot.tags,
        ))
        info = footage.get(shot.shot_id)
        rows.append({"clip_id": f"c_{k:02d}", "shot_id": shot.shot_id, "kind": _kind(shot, info) if info else "",
                     "start": round(cursor, 3), "duration": round(dur, 3), "sync": sync})
        cursor += dur
    total = round(t1 - t0, 3)
    timeline = Timeline(
        job_id=job_id, template=template, style_preset=style_preset,
        audio=TimelineAudio(source_file=audio_source, start=round(t0, 3), end=round(t1, 3)),
        overlay_hook=OverlayHook(text=caption, start=0.0, end=total, y_pos=CAPTION_Y),
        lyrics=[], clips=clips, sfx_timestamps=[],
    )
    plan = EnginePlan(
        span_id=span.span_id, span_reason=f"loudest chorus at {_mmss(span.start)} (score {span.score:.2f})",
        span_source="rules", picks=[f"{r['kind']}:{r['shot_id']}" for r in rows],
        shots_reason="beat-cut montage alternating wide / three-quarter / crowd", shots_source="rules",
        fixes=fixes, slots=rows, description=f"Chorus, {_mmss(t0)}–{_mmss(t1)}",
    )
    if job_dir:
        (Path(job_dir) / f"engine_{name}.json").write_text(
            json.dumps(asdict(plan), ensure_ascii=False, indent=1), encoding="utf-8")
    return timeline, plan
