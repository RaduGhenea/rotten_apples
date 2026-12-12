"""Text overlays drawn with Pillow and composited by FFmpeg's `overlay` filter.

Why not drawtext/ass: they need an FFmpeg built with freetype/libass (Homebrew's default
`ffmpeg` has neither), and they can't do the justified, word-by-word block layout of the
target style. PNG overlays work with every FFmpeg build and any bundled font.

How it works: every moment where the visible text changes (a lyric word appears, a block
clears, the hook starts/ends) starts a new "state". Each distinct state is drawn once as a
transparent 1080x1920 PNG; an ffconcat playlist shows each PNG for its duration, and the
renderer overlays that single image stream on the cut video.

Kinetic lyrics style (from the reference clip):
  - words appear one by one and build a block of up to 4 lines, then the block clears
  - lines are justified (first word flush left, last word flush right)
  - thin white condensed sans, no outline, block centred in the upper-middle of the frame
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from schemas import LyricLine, Timeline

log = logging.getLogger("clipper.text_overlay")

W, H = 1080, 1920
FONT_PATH = Path(__file__).resolve().parent.parent / "assets" / "fonts" / "RobotoCondensed.ttf"

# Kinetic lyrics layout (measured on the reference clip, scaled to 1080x1920).
LYRIC_SIZE = 104
LYRIC_WEIGHT = 400
LYRIC_LINE_HEIGHT = 1.45  # airy line spacing, like the reference
BLOCK_WIDTH = 0.64 * W
BLOCK_TOP = 0.34 * H
MAX_WORDS_PER_LINE = 3
MAX_CHARS_PER_LINE = 13
MAX_LINES = 4
NEW_BLOCK_GAP = 0.7  # silence (s) that starts a new block
BLOCK_HOLD = 0.8  # how long a finished block stays before clearing (s)

HOOK_SIZE = 62
HOOK_WEIGHT = 700
HOOK_WRAP_CHARS = 22

BADGE_TEXT = "AI-Assisted Edit"
BADGE_SIZE = 26


# --- fonts ----------------------------------------------------------------------


_font_cache: dict[tuple[int, int], ImageFont.FreeTypeFont] = {}


def _font(size: int, weight: int) -> ImageFont.FreeTypeFont:
    key = (size, weight)
    if key not in _font_cache:
        if FONT_PATH.is_file():
            f = ImageFont.truetype(str(FONT_PATH), size)
            try:
                f.set_variation_by_axes([weight])
            except Exception:  # static font or no variation support: keep the default weight
                pass
        else:  # never crash the demo over a missing font file
            log.warning("Bundled font missing at %s; using Pillow's default font", FONT_PATH)
            f = ImageFont.load_default(size)
        _font_cache[key] = f
    return _font_cache[key]


def _text_width(text: str, font: ImageFont.FreeTypeFont) -> float:
    return font.getlength(text)


# --- kinetic lyrics: words -> blocks -> laid-out words --------------------------


@dataclass
class TimedWord:
    text: str
    start: float  # timeline time
    end: float


@dataclass
class PlacedWord:
    word: TimedWord
    x: float
    y: float


@dataclass
class Block:
    words: list[PlacedWord] = field(default_factory=list)
    end: float = 0.0  # when the whole block clears


def _norm(word: str) -> str:
    return re.sub(r"[^\w]+", "", word.lower())


def _words_from_analysis(job_path: Path, audio_start: float, audio_end: float) -> list[TimedWord]:
    """Per-word times from audio_analysis.json (Whisper or forced alignment), in timeline time."""
    path = job_path / "audio_analysis.json"
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8")).get("words") or []
    except (OSError, ValueError):
        return []
    words = []
    for w in raw:
        try:
            text, s, e = str(w["word"]).strip(), float(w["start"]), float(w["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if text and e > audio_start and s < audio_end:
            words.append(TimedWord(text, max(0.0, s - audio_start), min(audio_end, e) - audio_start))
    return words


def _words_from_lines(lines: list[LyricLine]) -> list[TimedWord]:
    """Fallback: spread each lyric line's words over the line, weighted by length."""
    words = []
    for line in lines:
        tokens = line.text.split()
        if not tokens or line.end <= line.start:
            continue
        total = sum(max(len(t), 1) for t in tokens)
        cursor = line.start
        for t in tokens:
            dur = (line.end - line.start) * max(len(t), 1) / total
            words.append(TimedWord(t, cursor, cursor + dur))
            cursor += dur
    return words


def kinetic_words(timeline: Timeline, job_path: Path) -> list[TimedWord]:
    """Word timings for the lyric reveal: precise per-word times if available, else spread lines.

    Precise words are only used when they agree with timeline.lyrics (the timeline is the source
    of truth; audio_analysis.json may be stale or unaligned)."""
    from_lines = _words_from_lines(timeline.lyrics)
    precise = _words_from_analysis(job_path, timeline.audio.start, timeline.audio.end)
    if precise and [_norm(w.text) for w in precise] == [_norm(w.text) for w in from_lines]:
        return precise
    return from_lines


def layout_blocks(words: list[TimedWord], total: float) -> list[Block]:
    font = _font(LYRIC_SIZE, LYRIC_WEIGHT)
    line_step = LYRIC_SIZE * LYRIC_LINE_HEIGHT
    x0 = (W - BLOCK_WIDTH) / 2

    # 1. Group words into blocks (new block on a pause or when it would exceed MAX_LINES).
    groups: list[list[list[TimedWord]]] = []  # blocks -> lines -> words
    prev_end = None
    for w in words:
        new_block = not groups or (prev_end is not None and w.start - prev_end > NEW_BLOCK_GAP)
        if not new_block:
            line = groups[-1][-1]
            fits = len(line) < MAX_WORDS_PER_LINE and len(" ".join(x.text for x in line + [w])) <= MAX_CHARS_PER_LINE
            if not fits:
                if len(groups[-1]) >= MAX_LINES:
                    new_block = True
                else:
                    groups[-1].append([w])
            else:
                line.append(w)
        if new_block:
            groups.append([[w]])
        prev_end = w.end

    # 2. Place words: justified lines (first word left, last word right, even gaps).
    blocks: list[Block] = []
    for g in groups:
        block = Block()
        for li, line in enumerate(g):
            y = BLOCK_TOP + li * line_step
            widths = [_text_width(w.text, font) for w in line]
            if len(line) == 1:
                xs = [x0]
            else:
                gap = max(font.getlength(" "), (BLOCK_WIDTH - sum(widths)) / (len(line) - 1))
                xs, x = [], x0
                for wd in widths:
                    xs.append(x)
                    x += wd + gap
            block.words += [PlacedWord(w, x, y) for w, x in zip(line, xs)]
        blocks.append(block)

    # 3. Each block stays until shortly after its last word, but never overlaps the next block.
    for i, block in enumerate(blocks):
        end = block.words[-1].word.end + BLOCK_HOLD
        if i + 1 < len(blocks):
            end = min(end, blocks[i + 1].words[0].word.start)
        block.end = min(end, total)
    return blocks


# --- drawing --------------------------------------------------------------------


def _draw_with_shadow(canvas: Image.Image, items: list[tuple[float, float, str, ImageFont.FreeTypeFont]],
                      fill=(255, 255, 255, 255), shadow_alpha=110, blur=6, stroke=0) -> None:
    """Draw text items with a soft drop shadow (keeps thin text readable on bright frames)."""
    shadow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    for x, y, text, font in items:
        sd.text((x + 2, y + 3), text, font=font, fill=(0, 0, 0, shadow_alpha), stroke_width=stroke,
                stroke_fill=(0, 0, 0, shadow_alpha))
    canvas.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(blur)))
    d = ImageDraw.Draw(canvas)
    for x, y, text, font in items:
        d.text((x, y), text, font=font, fill=fill, stroke_width=stroke, stroke_fill=(0, 0, 0, 255))


def _hook_items(text: str, y_pos: float) -> list[tuple[float, float, str, ImageFont.FreeTypeFont]]:
    import textwrap

    font = _font(HOOK_SIZE, HOOK_WEIGHT)
    lines = textwrap.wrap(text.strip(), width=HOOK_WRAP_CHARS) or []
    step = HOOK_SIZE * 1.15
    return [((W - font.getlength(ln)) / 2, y_pos * H + i * step, ln, font) for i, ln in enumerate(lines)]


def _badge_items() -> list[tuple[float, float, str, ImageFont.FreeTypeFont]]:
    font = _font(BADGE_SIZE, 500)
    return [(W - font.getlength(BADGE_TEXT) - 32, H - BADGE_SIZE - 40, BADGE_TEXT, font)]


@dataclass(frozen=True)
class _State:
    lyric_words: tuple[int, ...] = ()  # indices into the flat placed-word list
    hook: bool = False


def build_overlay_stream(timeline: Timeline, job_path: Path, total: float) -> Path | None:
    """Write overlay PNGs + an ffconcat playlist; return the playlist path (None if no text)."""
    out_dir = job_path / "overlay"
    out_dir.mkdir(exist_ok=True)
    for stale in out_dir.glob("*"):
        stale.unlink()

    placed: list[PlacedWord] = []
    word_windows: list[tuple[float, float]] = []
    if timeline.template == "kinetic_lyrics" and timeline.lyrics:
        for block in layout_blocks(kinetic_words(timeline, job_path), total):
            for pw in block.words:
                placed.append(pw)
                word_windows.append((pw.word.start, block.end))

    hook = timeline.overlay_hook if timeline.template == "pov_concert_cut" else None
    hook_window = (hook.start, min(hook.end, total)) if hook and hook.text.strip() else None
    badge = timeline.ai_disclosure_badge
    if not placed and not hook_window and not badge:
        return None

    # Every time point where visible text changes.
    cuts = {0.0, total}
    for s, e in word_windows:
        cuts |= {s, e}
    if hook_window:
        cuts |= set(hook_window)
    times = sorted(t for t in cuts if 0.0 <= t <= total)

    def state_at(t: float) -> _State:
        return _State(
            lyric_words=tuple(i for i, (s, e) in enumerate(word_windows) if s <= t < e),
            hook=bool(hook_window and hook_window[0] <= t < hook_window[1]),
        )

    pngs: dict[_State, Path] = {}

    def png_for(state: _State) -> Path:
        if state not in pngs:
            canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            font = _font(LYRIC_SIZE, LYRIC_WEIGHT)
            lyric_items = [(placed[i].x, placed[i].y, placed[i].word.text, font) for i in state.lyric_words]
            if lyric_items:
                _draw_with_shadow(canvas, lyric_items)
            if state.hook and hook:
                _draw_with_shadow(canvas, _hook_items(hook.text, hook.y_pos), stroke=3, shadow_alpha=140)
            if badge:
                _draw_with_shadow(canvas, _badge_items(), fill=(255, 255, 255, 160), shadow_alpha=90, blur=3)
            path = out_dir / f"state_{len(pngs):03d}.png"
            canvas.save(path)
            pngs[state] = path
        return pngs[state]

    entries = []
    for a, b in zip(times, times[1:]):
        if b - a >= 0.001:
            entries.append((png_for(state_at(a)), b - a))
    if not entries:
        return None

    lines = ["ffconcat version 1.0"]
    for path, dur in entries:
        lines += [f"file '{path.name}'", f"duration {dur:.3f}"]
    lines.append(f"file '{entries[-1][0].name}'")  # concat demuxer ignores the last duration
    playlist = out_dir / "overlay.ffconcat"
    playlist.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return playlist
