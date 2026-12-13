"""Text overlays drawn with Pillow and composited by FFmpeg's `overlay` filter.

Why not drawtext/ass: they need an FFmpeg built with freetype/libass (Homebrew's default
`ffmpeg` has neither), and they can't do the justified, word-by-word block layout of the
target style. PNG overlays work with every FFmpeg build and any bundled font.

How it works: every moment where the visible text changes (a lyric word appears, a block
clears, the hook starts/ends) starts a new "state". Each distinct state is drawn once as a
transparent 1080x1920 PNG; an ffconcat playlist shows each PNG for its duration, and the
renderer overlays that single image stream on the cut video.

Kinetic lyric presets (Timeline.style_preset):
  - `cyan_pop` (default, from the reference clip): words appear one by one and build a
    justified block of up to 4 lines (first word flush left, last flush right), thin white
    condensed sans in the upper-middle of the frame.
  - `gold_center`: the whole phrase is shown centred mid-frame in bold uppercase; upcoming
    words are translucent (karaoke).
  - `red_impact` (hype_beat): heavy uppercase words centred mid-frame with a black outline,
    revealed one by one.

Active-word highlight (TextStyle.highlight_enabled, off by default): off, the word being sung
and the sung words are all the base colour (white unless the user picked one); on, the word
being sung is `highlight_color` (the preset's own cyan / gold / red if that isn't a colour).

Each word is drawn once per (text, font, colour, position) with its blurred drop shadow and
reused by every state that shows it (_glyph), instead of re-blurring a full frame per state.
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

# gold_center preset
GOLD_SIZE = 84
GOLD_WEIGHT = 700
GOLD_TOP = 0.42 * H
GOLD_MAX_CHARS_PER_LINE = 16

# red_impact preset
RED_SIZE = 100
RED_WEIGHT = 900
RED_MAX_CHARS_PER_LINE = 14
RED_STROKE = 4

WHITE = (255, 255, 255, 255)
CYAN = (0, 229, 255, 255)
GOLD = (255, 212, 0, 255)
RED = (255, 36, 36, 255)
UPCOMING = (255, 255, 255, 110)

HOOK_SIZE = 62
HOOK_WEIGHT = 700
HOOK_MAX_WIDTH = 0.84 * W  # caption lines wrap at this width (centred)
HOOK_LEADING = 1.18
HOOK_STROKE = 3

# cta_center preset (Call to Action caption): bigger, bold, centred multi-line block
CTA_SIZE = 72
CTA_WEIGHT = 800

BADGE_TEXT = "AI-Assisted Edit"
BADGE_SIZE = 26


# --- fonts ----------------------------------------------------------------------


_font_cache: dict[tuple[int, int, str], ImageFont.FreeTypeFont] = {}


def _font(size: int, weight: int, path: str | None = None) -> ImageFont.FreeTypeFont:
    """The bundled variable font at `weight`, or a user-chosen system font file (`path`)."""
    key = (size, weight, path or "")
    if key not in _font_cache:
        f = None
        if path:
            try:
                f = ImageFont.truetype(path, size)
            except OSError:
                log.warning("Font %s could not be loaded; using the bundled font", path)
        if f is None and FONT_PATH.is_file():
            f = ImageFont.truetype(str(FONT_PATH), size)
            try:
                f.set_variation_by_axes([weight])
            except Exception:  # static font or no variation support: keep the default weight
                pass
        if f is None:  # never crash the demo over a missing font file
            log.warning("Bundled font missing at %s; using Pillow's default font", FONT_PATH)
            f = ImageFont.load_default(size)
        _font_cache[key] = f
    return _font_cache[key]


@dataclass
class TextStyle:
    """User text style for one clip ({clip_dir}/text_style.json, written by the app's editor).
    Empty fields keep the preset's own value."""

    font_path: str = ""
    size: int = 0
    color: str = ""  # "#rrggbb"
    highlight_enabled: bool = False  # colour the word being sung
    highlight_color: str = ""  # "#rrggbb"; empty = the preset's own highlight colour

    def rgb(self) -> tuple[int, int, int] | None:
        return _hex(self.color)

    def highlight_rgb(self) -> tuple[int, int, int] | None:
        return _hex(self.highlight_color)


def _hex(color: str) -> tuple[int, int, int] | None:
    if re.fullmatch(r"#[0-9a-fA-F]{6}", color or ""):
        return tuple(int(color[i : i + 2], 16) for i in (1, 3, 5))
    return None


def load_style(job_path: Path) -> TextStyle:
    path = job_path / "text_style.json"
    if not path.is_file():
        return TextStyle()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return TextStyle(str(raw.get("font_path") or ""), int(raw.get("size") or 0), str(raw.get("color") or ""),
                         bool(raw.get("highlight_enabled", False)), str(raw.get("highlight_color") or ""))
    except (OSError, ValueError, TypeError):
        return TextStyle()


def _text_width(text: str, font: ImageFont.FreeTypeFont) -> float:
    return font.getlength(text)


# --- kinetic lyrics: words -> blocks -> laid-out words --------------------------


@dataclass
class TimedWord:
    text: str
    start: float  # timeline time
    end: float
    line: int = -1  # lyric-sheet line occurrence (song map); -1 when unknown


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


def _job_file(job_path: Path, name: str) -> Path | None:
    """A file of the job; variants render in {job}/variants/{id}/."""
    roots = [job_path]
    if job_path.parent.name in ("variants", "clips"):
        roots.append(job_path.parent.parent)
    for root in roots:
        if (root / name).is_file():
            return root / name
    return None


def _analysis_path(job_path: Path) -> Path | None:
    return _job_file(job_path, "audio_analysis.json")


def _words_from_song_map(job_path: Path, audio_start: float, audio_end: float,
                         within: tuple[float, float] | None = None) -> list[TimedWord]:
    """Force-aligned words (song_map.json, song time) inside the timeline's audio window,
    shifted to timeline time, with the lyric line they belong to. `within` (song time)
    keeps only the words entirely inside that range."""
    path = _job_file(job_path, "song_map.json")
    if path is None:
        return []
    try:
        lines = json.loads(path.read_text(encoding="utf-8")).get("lines") or []
    except (OSError, ValueError):
        return []
    words = []
    for li, line in enumerate(lines):
        for w in line.get("words") or []:
            try:
                text, s, e = str(w["text"]), float(w["start"]), float(w["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if within is not None and not (within[0] - 0.01 <= s and e <= within[1] + 0.01):
                continue
            if e > audio_start and s < audio_end:
                words.append(TimedWord(text, max(0.0, s - audio_start), min(audio_end, e) - audio_start, li))
    return words


def _words_from_analysis(job_path: Path, audio_start: float, audio_end: float) -> list[TimedWord]:
    """Per-word times from audio_analysis.json (Whisper or forced alignment), in timeline time."""
    path = _analysis_path(job_path)
    if path is None:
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
    target = [_norm(w.text) for w in from_lines]
    candidates = [
        lambda: _words_from_song_map(job_path, timeline.audio.start, timeline.audio.end),
        lambda: _words_from_analysis(job_path, timeline.audio.start, timeline.audio.end),
    ]
    if timeline.lyrics:
        # Lyrics on only part of the clip (hype_beat: the close-up phase): the words sung
        # inside the lyric lines' own time range.
        a = timeline.audio.start + min(ln.start for ln in timeline.lyrics)
        b = timeline.audio.start + max(ln.end for ln in timeline.lyrics)
        candidates.append(lambda: _words_from_song_map(job_path, timeline.audio.start, timeline.audio.end, (a, b)))
    for get in candidates:
        precise = get()
        if precise and [_norm(w.text) for w in precise] == target:
            return precise
    return from_lines


def _is_gold(preset: str) -> bool:
    return preset == "gold_center"


def _is_red(preset: str) -> bool:
    return preset == "red_impact"


def _is_centered(preset: str) -> bool:
    """Centred, uppercase phrase layout (gold_center, red_impact)."""
    return _is_gold(preset) or _is_red(preset)


def _is_cta(preset: str) -> bool:
    return preset == "cta_center"


def lyric_size(preset: str = "cyan_pop", style: TextStyle | None = None) -> int:
    """The editor's text size for a clip (lyrics; for cta_center the caption)."""
    if style and style.size:
        return style.size
    if _is_cta(preset):
        return CTA_SIZE
    if _is_red(preset):
        return RED_SIZE
    return GOLD_SIZE if _is_gold(preset) else LYRIC_SIZE


def lyric_font(preset: str = "cyan_pop", style: TextStyle | None = None) -> ImageFont.FreeTypeFont:
    weight = RED_WEIGHT if _is_red(preset) else GOLD_WEIGHT if _is_gold(preset) else LYRIC_WEIGHT
    return _font(lyric_size(preset, style), weight, style.font_path if style else None)


def layout_blocks(words: list[TimedWord], total: float, preset: str = "cyan_pop",
                  style: TextStyle | None = None) -> list[Block]:
    gold = _is_centered(preset)  # gold_center and red_impact share the centred layout
    font = lyric_font(preset, style)
    size = lyric_size(preset, style)
    line_step = size * (1.2 if gold else LYRIC_LINE_HEIGHT)
    max_chars = (RED_MAX_CHARS_PER_LINE if _is_red(preset) else GOLD_MAX_CHARS_PER_LINE) if gold else MAX_CHARS_PER_LINE
    max_words = (3 if _is_red(preset) else 4) if gold else MAX_WORDS_PER_LINE
    x0 = (W - BLOCK_WIDTH) / 2
    if _is_red(preset):
        words = [TimedWord(w.text.upper(), w.start, w.end, w.line) for w in words]
    elif gold:
        words = [TimedWord(w.text.upper(), w.start, w.end) for w in words]

    # 1. Group words into blocks (new block on a pause or when it would exceed MAX_LINES).
    groups: list[list[list[TimedWord]]] = []  # blocks -> lines -> words
    prev_end = None
    prev_line = None
    for w in words:
        new_block = not groups or (prev_end is not None and w.start - prev_end > NEW_BLOCK_GAP)
        if not new_block and w.line >= 0 and prev_line is not None and w.line != prev_line:
            # A new lyric line: new block if this one already fills 2+ rows, else a new row.
            if len(groups[-1]) >= 2:
                new_block = True
            else:
                groups[-1].append([w])
                prev_end, prev_line = w.end, w.line
                continue
        if not new_block:
            line = groups[-1][-1]
            fits = len(line) < max_words and len(" ".join(x.text for x in line + [w])) <= max_chars
            if not fits:
                if len(groups[-1]) >= MAX_LINES:
                    new_block = True
                else:
                    groups[-1].append([w])
            else:
                line.append(w)
        if new_block:
            groups.append([[w]])
        prev_end, prev_line = w.end, w.line

    # 2. Place words: cyan_pop justifies lines (first word left, last word right, even gaps);
    #    gold_center centres each line with normal spacing.
    blocks: list[Block] = []
    space = font.getlength(" ")
    for g in groups:
        block = Block()
        for li, line in enumerate(g):
            y = (GOLD_TOP - (len(g) - 1) * line_step / 2 if gold else BLOCK_TOP) + li * line_step
            widths = [_text_width(w.text, font) for w in line]
            if gold:
                xs, x = [], (W - (sum(widths) + space * (len(line) - 1))) / 2
                for wd in widths:
                    xs.append(x)
                    x += wd + space
            elif len(line) == 1:
                xs = [x0]
            else:
                gap = max(space, (BLOCK_WIDTH - sum(widths)) / (len(line) - 1))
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


_GLYPHS: dict[tuple, tuple[Image.Image, int, int]] = {}
_GLYPHS_MAX = 4000


def _glyph(text: str, font: ImageFont.FreeTypeFont, fx: float, fy: float, fill, shadow_alpha: int, blur: int,
           stroke: int) -> tuple[Image.Image, int, int]:
    """One word with its soft drop shadow as a small RGBA tile, cached; (tile, dx, dy) = where
    the tile's corner goes relative to the word's integer position. fx / fy: the position's
    fractional part (drawn as before, to the pixel)."""
    key = (text, id(font), round(fx, 2), round(fy, 2), fill, shadow_alpha, blur, stroke)
    hit = _GLYPHS.get(key)
    if hit is not None:
        return hit
    pad = 5 * blur + stroke + 4  # Pillow's box-approximated Gaussian reaches past 3 sigma
    left, top, right, bottom = font.getbbox(text, stroke_width=stroke)
    # the word's origin stays at a positive position in the tile (Pillow truncates negative
    # fractional coordinates differently from positive ones)
    ox, oy = pad + max(0, -int(left) + 1), pad + max(0, -int(top) + 1)
    w, h = ox + int(right) + pad + 4, oy + int(bottom) + pad + 4
    shadow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).text((ox + fx + 2, oy + fy + 3), text, font=font, fill=(0, 0, 0, shadow_alpha),
                                stroke_width=stroke, stroke_fill=(0, 0, 0, shadow_alpha))
    tile = shadow.filter(ImageFilter.GaussianBlur(blur))
    ImageDraw.Draw(tile).text((ox + fx, oy + fy), text, font=font, fill=fill, stroke_width=stroke,
                              stroke_fill=(0, 0, 0, 255))
    if len(_GLYPHS) >= _GLYPHS_MAX:
        _GLYPHS.clear()
    _GLYPHS[key] = (tile, -ox, -oy)
    return _GLYPHS[key]


def _draw_with_shadow(canvas: Image.Image, items: list[tuple[float, float, str, ImageFont.FreeTypeFont]],
                      fill=(255, 255, 255, 255), shadow_alpha=110, blur=6, stroke=0) -> None:
    """Draw text items with a soft drop shadow (keeps thin text readable on bright frames)."""
    for x, y, text, font in items:
        ix, iy = int(x // 1), int(y // 1)
        tile, dx, dy = _glyph(text, font, x - ix, y - iy, fill, shadow_alpha, blur, stroke)
        _paste_clipped(canvas, tile, ix + dx, iy + dy)


def _paste_clipped(canvas: Image.Image, tile: Image.Image, x: int, y: int) -> None:
    """alpha_composite at (x, y); it needs a non-negative destination, so the part off the
    canvas is cropped away first."""
    sx, sy = max(0, -x), max(0, -y)
    if sx < tile.width and sy < tile.height:
        canvas.alpha_composite(tile.crop((sx, sy, tile.width, tile.height)), dest=(x + sx, y + sy))


def _wrap(text: str, font: ImageFont.FreeTypeFont, width: float) -> list[str]:
    """Greedy word wrap by rendered width (explicit newlines kept)."""
    out: list[str] = []
    for para in text.strip().splitlines():
        line = ""
        for word in para.split():
            trial = f"{line} {word}".strip()
            if line and font.getlength(trial) > width:
                out.append(line)
                line = word
            else:
                line = trial
        if line:
            out.append(line)
    return out


def _hook_items(text: str, y_pos: float, preset: str = "", style: TextStyle | None = None
                ) -> list[tuple[float, float, str, ImageFont.FreeTypeFont]]:
    """The caption, centred, wrapped to HOOK_MAX_WIDTH, its first line's top at y_pos. Uses the
    clip's text style (font, size) when set; else the preset's (cta_center: 72 px bold)."""
    size = style.size if style and style.size else CTA_SIZE if _is_cta(preset) else HOOK_SIZE
    font = _font(size, CTA_WEIGHT if _is_cta(preset) else HOOK_WEIGHT, style.font_path if style else None)
    lines = _wrap(text, font, HOOK_MAX_WIDTH)
    step = size * HOOK_LEADING
    top = min(y_pos * H, H - 200 - step * len(lines))  # long captions stay above the badge
    return [((W - font.getlength(ln)) / 2, top + i * step, ln, font) for i, ln in enumerate(lines)]


def _badge_items() -> list[tuple[float, float, str, ImageFont.FreeTypeFont]]:
    font = _font(BADGE_SIZE, 500)
    return [(W - font.getlength(BADGE_TEXT) - 32, H - BADGE_SIZE - 40, BADGE_TEXT, font)]


@dataclass(frozen=True)
class _State:
    lyric_words: tuple[tuple[int, str], ...] = ()  # (placed-word index, "sung"|"active"|"upcoming")
    hook: bool = False


def _is_kinetic(template: str) -> bool:
    return template in ("kinetic_lyrics", "kinetic_lyric")


def build_overlay_stream(timeline: Timeline, job_path: Path, total: float) -> Path | None:
    """Write overlay PNGs + an ffconcat playlist; return the playlist path (None if no text)."""
    out_dir = job_path / "overlay"
    out_dir.mkdir(exist_ok=True)
    for stale in out_dir.glob("*"):
        stale.unlink()

    preset = timeline.style_preset or "cyan_pop"
    style = load_style(job_path)
    gold = _is_gold(preset)
    placed: list[PlacedWord] = []
    word_windows: list[tuple[float, float]] = []  # when each word is on screen
    if _is_kinetic(timeline.template) and timeline.lyrics:
        for block in layout_blocks(kinetic_words(timeline, job_path), total, preset, style):
            # gold_center shows the whole phrase up front; cyan_pop reveals word by word.
            block_start = block.words[0].word.start
            for pw in block.words:
                placed.append(pw)
                word_windows.append((block_start if gold else pw.word.start, block.end))

    # The timeline is the source of truth: the director leaves the hook out of lyric videos.
    hook = timeline.overlay_hook
    hook_window = (hook.start, min(hook.end, total)) if hook and hook.text.strip() else None
    badge = timeline.ai_disclosure_badge
    if not placed and not hook_window and not badge:
        return None

    # Every time point where visible text changes.
    cuts = {0.0, total}
    for (s, e), pw in zip(word_windows, placed):
        cuts |= {s, e, pw.word.start, pw.word.end}
    if hook_window:
        cuts |= set(hook_window)
    times = sorted(t for t in cuts if 0.0 <= t <= total)

    base = style.rgb()
    sung = (*base, 255) if base else WHITE
    upcoming = (*base, UPCOMING[3]) if base else UPCOMING
    red = _is_red(preset)
    if style.highlight_enabled:
        pick = style.highlight_rgb()
        active = (*pick, 255) if pick else RED if red else GOLD if gold else CYAN
    else:
        active = sung  # default: no highlight, the sung word looks like the others
    colours = {"sung": sung, "active": active, "upcoming": upcoming if gold else sung}

    same_active = colours["active"] == colours["sung"]

    def word_style(pw: PlacedWord, t: float) -> str:
        if t < pw.word.start:
            return "upcoming"
        # no highlight: "active" draws like "sung", so it's the same state (one PNG less)
        return "active" if t < pw.word.end and not same_active else "sung"

    def state_at(t: float) -> _State:
        return _State(
            lyric_words=tuple(
                (i, word_style(placed[i], t)) for i, (s, e) in enumerate(word_windows) if s <= t < e
            ),
            hook=bool(hook_window and hook_window[0] <= t < hook_window[1]),
        )


    pngs: dict[_State, Path] = {}

    def png_for(state: _State) -> Path:
        if state not in pngs:
            canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            font = lyric_font(preset, style)
            for word_state in ("upcoming", "sung", "active"):
                items = [(placed[i].x, placed[i].y, placed[i].word.text, font)
                         for i, st in state.lyric_words if st == word_state]
                if items:
                    _draw_with_shadow(canvas, items, fill=colours[word_state],
                                      shadow_alpha=60 if word_state == "upcoming" else 110,
                                      stroke=RED_STROKE if red else 0)
            if state.hook and hook:
                _draw_with_shadow(canvas, _hook_items(hook.text, hook.y_pos, preset, style), fill=sung,
                                  stroke=HOOK_STROKE, shadow_alpha=140)
            if badge:
                _draw_with_shadow(canvas, _badge_items(), fill=(255, 255, 255, 160), shadow_alpha=90, blur=3)
            path = out_dir / f"state_{len(pngs):03d}.png"
            canvas.save(path, compress_level=1)  # mostly transparent: fast and still small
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
