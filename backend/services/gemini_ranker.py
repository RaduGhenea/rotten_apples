"""4x4 numbered contact-sheet builder + parallel Gemini Flash tagging. Owner: Dev 2.

Pipeline:
  1. **Zero video uploads:** Gemini NEVER receives ``.mp4`` files or ``client.files.upload()``
     streams. Only lightweight local JPEG contact sheets are sent as inline bytes.
  2. **4x4 numbered contact-sheet JPEGs (Pillow):** surviving keyframes are resized to ``512px``
     width (preserving aspect ratio), stamped with a high-contrast top-left badge (``#00``,
     ``#01``, ``#02``, ... matching each shot's index), and stitched into 4x4 grids saved as
     JPEG (``quality=75``, ``optimize=True``, targeting ~300-450 KB per sheet). Sheets and their
     ``sheet_path`` <-> ``shot_id`` manifest are saved under ``{job_dir}/contact_sheets/``.
  3. **Parallel Gemini Flash tagging:** one ``google-genai`` call per sheet (at most
     ``MAX_SHEETS = 4`` calls, run concurrently in a ``ThreadPoolExecutor``) using inline JPEG
     bytes and strict structured JSON output (``response_mime_type="application/json"``).
     For each tile Gemini returns ``tags`` (``schemas.ShotTag``), ``visual_energy`` (1-10), and
     ``subject_x_center`` (0-1). If more than 64 shots survive, the top 64 by OpenCV quality are
     tagged with Gemini and the remainder receive the deterministic OpenCV fallback.
  4. **Deterministic fallback:** every Gemini call is wrapped in ``try/except`` with 1 retry. On
     failure (no key, 429, network/API error), affected shots fall back to ``tags=[]``,
     OpenCV-derived ``visual_energy``, and gradient-centroid ``subject_x_center``.
  5. **Composite score & output:**
     ``composite_score = 0.40*(visual_energy/10) + 0.30*sharpness_norm + 0.30*motion_norm``.
     Sorted descending by ``composite_score`` and written to ``{job_dir}/shots.json`` matching
     ``schemas.ShotsResult``.

AI Disclosure (EU AI Act Art. 5.2): sends downscaled local JPEG contact sheets (never raw video)
to the Google Gemini API (``config.GEMINI_MODEL``, via ``google-genai``) for shot tagging.
Libraries: Pillow (HPND), OpenCV (Apache-2.0), NumPy (BSD-3), google-genai (Apache-2.0),
Pydantic (MIT).
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import get_args

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel

import config
from schemas import RawShot, Shot, ShotsResult, ShotTag

log = logging.getLogger(__name__)

GRID_COLS, GRID_ROWS = 4, 4
TILE_W = 512  # every surviving keyframe is resized to 512px width (aspect preserved)
DEFAULT_TILE_H = 288  # 16:9 height at 512px width (512 * 9 / 16)
MIN_TILE_H, MAX_TILE_H = 256, 512
SHEET_JPEG_QUALITY = 75
TILES_PER_SHEET = GRID_COLS * GRID_ROWS
MAX_SHEETS = 4  # <= 4 parallel Gemini API calls
MAX_GEMINI_SHOTS = TILES_PER_SHEET * MAX_SHEETS
GEMINI_TIMEOUT_MS = 30_000
GEMINI_RETRIES = 1

BADGE_BG = (0, 0, 0)
BADGE_BORDER = (255, 212, 0)  # high-contrast yellow border + text on solid black
BADGE_TEXT = (255, 212, 0)
ALLOWED_TAGS: tuple[str, ...] = get_args(ShotTag)

W_ENERGY, W_SHARP, W_MOTION = 0.40, 0.30, 0.30


class _GeminiShot(BaseModel):
    """Structured JSON schema enforced on Gemini's response, one entry per tile."""

    tile_id: str  # e.g. "#00", "#01"
    tags: list[ShotTag]
    visual_energy: float
    subject_x_center: float


# --- helpers ------------------------------------------------------------------


def _clip01(v: float) -> float:
    return float(min(1.0, max(0.0, v)))


def composite_score(visual_energy: float, sharpness_norm: float, motion_norm: float) -> float:
    """Spec formula: ``0.40*(visual_energy/10) + 0.30*sharpness_norm + 0.30*motion_norm``."""
    return round(
        W_ENERGY * (min(10.0, max(0.0, visual_energy)) / 10.0)
        + W_SHARP * _clip01(sharpness_norm)
        + W_MOTION * _clip01(motion_norm),
        4,
    )


def _abs_keyframe(shot: RawShot, job_dir: str) -> Path:
    p = Path(shot.keyframe_path)
    return p if p.is_absolute() else Path(job_dir) / p


def _tile_label(shot_id: str, fallback_idx: int) -> str:
    """Derive a compact numbered tile badge (``#00``, ``#01``, ...) matching ``shot_id`` index."""
    m = re.search(r"(\d+)$", shot_id)
    idx = int(m.group(1)) if m else fallback_idx
    return f"#{idx:02d}"


def _fallback_energy(shot: RawShot) -> float:
    return round(1.0 + 9.0 * (0.5 * _clip01(shot.sharpness) + 0.5 * _clip01(shot.motion)), 2)


def _fallback_x_center(keyframe: Path) -> float:
    """Gradient-energy horizontal centroid (OpenCV), damped toward centre for a safe 9:16 crop."""
    img = cv2.imread(str(keyframe), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.5
    if img.shape[1] > 320:
        img = cv2.resize(img, (320, max(1, round(img.shape[0] * 320 / img.shape[1]))))
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    col_energy = np.sqrt(gx * gx + gy * gy).sum(axis=0)
    total = float(col_energy.sum())
    if total <= 1e-6:
        return 0.5
    cx = float((col_energy * np.arange(img.shape[1])).sum() / total) / max(1, img.shape[1] - 1)
    return round(_clip01(0.5 + 0.7 * (cx - 0.5)), 3)


def _probe_video_meta(job_dir: str, shots: list[RawShot] | None = None) -> tuple[int, int, float]:
    """Source ``(width, height, fps)``: ffprobe on source.mp4, OpenCV on proxy.mp4, or keyframe size."""
    d = Path(job_dir)
    source = d / "source.mp4"
    if source.exists():
        try:
            out = subprocess.run(
                [
                    "ffprobe", "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=width,height,r_frame_rate", "-of", "json", str(source),
                ],
                capture_output=True, text=True, timeout=10, check=False,
            )
            if out.returncode == 0:
                st = json.loads(out.stdout)["streams"][0]
                num, _, den = st["r_frame_rate"].partition("/")
                fps = float(num) / float(den or 1)
                return int(st["width"]), int(st["height"]), round(fps, 3)
            log.warning("ffprobe failed: %s", out.stderr.strip())
        except Exception as exc:
            log.warning("ffprobe unavailable (%s); falling back to proxy header", exc)
    proxy = d / "proxy.mp4"
    if proxy.exists():
        cap = cv2.VideoCapture(str(proxy))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        if w and h:
            return w, h, round(float(fps), 3)
    if shots:
        for s in shots:
            p = _abs_keyframe(s, job_dir)
            if p.exists():
                try:
                    with Image.open(p) as im:
                        return im.width, im.height, 30.0
                except Exception:
                    continue
    return 1920, 1080, 30.0


# --- contact sheets -----------------------------------------------------------


def _load_font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf", "LiberationSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _infer_tile_height(shots: list[RawShot], job_dir: str) -> int:
    """Compute tile height at ``TILE_W=512`` preserving the primary keyframes' aspect ratio."""
    for shot in shots:
        p = _abs_keyframe(shot, job_dir)
        if not p.exists():
            continue
        try:
            with Image.open(p) as im:
                if im.width > 0 and im.height > 0:
                    h = round(TILE_W * (im.height / im.width))
                    # Make even for clean JPEG 4:2:0 subsampling
                    h = max(MIN_TILE_H, min(MAX_TILE_H, h))
                    return h - (h % 2)
        except Exception:
            continue
    return DEFAULT_TILE_H


def build_contact_sheets(shots: list[RawShot], job_dir: str) -> list[dict]:
    """Pack surviving keyframes into 4x4 numbered JPEG contact sheets (``512px`` tiles, q=75).

    Saves sheets to ``{job_dir}/contact_sheets/sheet_XX.jpg`` and writes the
    ``sheet_path`` <-> ``shot_id`` mapping to ``{job_dir}/contact_sheets/manifest.json``.

    Returns a list of dicts:
      ``{"sheet_path": Path, "rel_path": str, "labels": [...], "label_to_shot_id": {...},
         "shot_ids": [...], "boxes": {shot_id: (x_off, content_w)}, "tile_w": int, "tile_h": int}``
    """
    out_dir = Path(job_dir) / "contact_sheets"
    out_dir.mkdir(parents=True, exist_ok=True)
    tile_h = _infer_tile_height(shots, job_dir)
    sheet_w, sheet_h = GRID_COLS * TILE_W, GRID_ROWS * tile_h
    font = _load_font(30)

    sheets: list[dict] = []
    manifest_entries: list[dict] = []

    for s_idx in range(0, len(shots), TILES_PER_SHEET):
        chunk = shots[s_idx : s_idx + TILES_PER_SHEET]
        sheet = Image.new("RGB", (sheet_w, sheet_h), (0, 0, 0))
        draw = ImageDraw.Draw(sheet)
        boxes: dict[str, tuple[int, int]] = {}
        cols: dict[str, int] = {}
        label_to_shot_id: dict[str, str] = {}
        labels: list[str] = []

        for t_idx, shot in enumerate(chunk):
            col, row = t_idx % GRID_COLS, t_idx // GRID_COLS
            x0, y0 = col * TILE_W, row * tile_h
            x_off, content_w = 0, TILE_W

            try:
                with Image.open(_abs_keyframe(shot, job_dir)) as im:
                    im = im.convert("RGB")
                    # Resize preserving aspect ratio so width is 512px (or fits within tile_h)
                    scale = min(TILE_W / im.width, tile_h / im.height)
                    new_w = max(1, round(im.width * scale))
                    new_h = max(1, round(im.height * scale))
                    im = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
                    x_off = (TILE_W - new_w) // 2
                    y_off = (tile_h - new_h) // 2
                    content_w = new_w
                    sheet.paste(im, (x0 + x_off, y0 + y_off))
            except Exception as exc:
                log.warning("Keyframe missing for %s: %s", shot.shot_id, exc)

            label = _tile_label(shot.shot_id, s_idx + t_idx)
            # Ensure uniqueness even if caller passes unusual duplicate numeric suffixes
            if label in label_to_shot_id:
                label = f"#{s_idx + t_idx:02d}"
            labels.append(label)
            label_to_shot_id[label] = shot.shot_id
            boxes[shot.shot_id] = (x_off, content_w)
            cols[shot.shot_id] = col

            # High-contrast top-left badge (#00, #01, ...)
            tb = draw.textbbox((0, 0), label, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            pad_x, pad_y = 10, 6
            bx0, by0 = x0 + 6, y0 + 6
            bx1, by1 = bx0 + tw + 2 * pad_x, by0 + th + 2 * pad_y
            draw.rectangle([bx0, by0, bx1, by1], fill=BADGE_BG, outline=BADGE_BORDER, width=2)
            draw.text((bx0 + pad_x - tb[0], by0 + pad_y - tb[1]), label, fill=BADGE_TEXT, font=font)
            draw.rectangle([x0, y0, x0 + TILE_W - 1, y0 + tile_h - 1], outline=(45, 45, 45))

        sheet_name = f"sheet_{len(sheets) + 1:02d}.jpg"
        path = out_dir / sheet_name
        sheet.save(path, "JPEG", quality=SHEET_JPEG_QUALITY, optimize=True)
        rel_path = f"contact_sheets/{sheet_name}"
        sheets.append(
            {
                "sheet_path": path,
                "rel_path": rel_path,
                "labels": labels,
                "label_to_shot_id": label_to_shot_id,
                "shot_ids": [s.shot_id for s in chunk],
                "boxes": boxes,
                "cols": cols,
                "tile_w": TILE_W,
                "tile_h": tile_h,
            }
        )
        manifest_entries.append(
            {
                "sheet_path": rel_path,
                "bytes": path.stat().st_size,
                "size": [sheet_w, sheet_h],
                "tiles": [{"label": lbl, "shot_id": label_to_shot_id[lbl]} for lbl in labels],
            }
        )

    try:
        (out_dir / "manifest.json").write_text(json.dumps(manifest_entries, indent=2))
    except OSError:
        log.warning("Could not write contact-sheet manifest to %s", out_dir)

    return sheets


# --- Gemini Vision (inline JPEG contact sheets ONLY) --------------------------


def _build_prompt(labels: list[str], user_focus: str) -> str:
    focus = (
        f'\nThe artist/editor asked to focus on: "{user_focus.strip()}". Give matching shots '
        "a higher visual_energy (+1 to +2)."
        if user_focus and user_focus.strip()
        else ""
    )
    return (
        "You are an expert music-video editor cutting a vertical 9:16 TikTok/Reels concert edit.\n"
        f"The image is a {GRID_COLS}x{GRID_ROWS} contact sheet of concert keyframes. Each tile has a "
        "high-contrast numbered badge (#00, #01, ...) in its top-left corner.\n"
        f"Return one JSON object for EACH of these tile badges: {', '.join(labels)}.\n"
        "Fields:\n"
        "- tile_id: exact badge printed in the tile's top-left corner (e.g. \"#00\").\n"
        f"- tags: 1-3 tags, ONLY from {list(ALLOWED_TAGS)}. Use \"unusable\" for black, blurred, "
        "obstructed, or meaningless frames.\n"
        "- visual_energy: 1-10, how exciting/dynamic the shot is for a high-energy concert edit "
        "(pyro/fire, strobes, hyped crowd, strong artist presence = high; dull or unusable = 1-2).\n"
        "- subject_x_center: horizontal centre of the main subject as a fraction of the TILE "
        "width, 0.0 = tile left edge, 1.0 = tile right edge (used for smart 9:16 cropping).\n"
        "Ignore the numbered corner badges themselves when judging visual content." + focus
    )


def _call_gemini(sheet_path: Path, labels: list[str], user_focus: str) -> list[dict]:
    """Send a single local JPEG contact sheet inline to Gemini Flash. Never uploads video."""
    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=config.GEMINI_API_KEY, http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_MS)
    )
    cfg_kwargs: dict = dict(
        response_mime_type="application/json",
        response_schema=list[_GeminiShot],
        temperature=0.2,
    )
    if "2.5-flash" in config.GEMINI_MODEL:
        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    elif "flash" in config.GEMINI_MODEL and hasattr(types, "ThinkingLevel"):
        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL)

    resp = client.models.generate_content(
        model=config.GEMINI_MODEL,
        contents=[
            types.Part.from_bytes(data=sheet_path.read_bytes(), mime_type="image/jpeg"),
            _build_prompt(labels, user_focus),
        ],
        config=types.GenerateContentConfig(**cfg_kwargs),
    )
    data = json.loads(resp.text or "[]")
    if isinstance(data, dict):  # tolerate {"shots": [...]} wrappers
        data = next((v for v in data.values() if isinstance(v, list)), [])
    if not isinstance(data, list):
        raise ValueError(f"Unexpected Gemini payload type: {type(data).__name__}")
    return data


def _resolve_shot_id(raw_id: str, sheet: dict) -> str | None:
    """Resolve a tile badge (``#00``, ``00``) or direct ``shot_id`` (``s_000``) to ``shot_id``."""
    token = raw_id.strip()
    if not token:
        return None
    lmap: dict[str, str] = sheet["label_to_shot_id"]
    if token in lmap:
        return lmap[token]
    if f"#{token}" in lmap:
        return lmap[f"#{token}"]
    if token in sheet["shot_ids"]:
        return token
    # Tolerate single-digit "#0" -> "#00"
    m = re.fullmatch(r"#?(\d+)", token)
    if m:
        norm_lbl = f"#{int(m.group(1)):02d}"
        if norm_lbl in lmap:
            return lmap[norm_lbl]
    return None


SHEET_GLOBAL_SHARE = 0.7  # share of a sheet's informative tiles inside their own column band
SHEET_GLOBAL_MIN = 4
CENTRED = 0.05  # |x - 0.5| below this says nothing about which coordinates were used


def _in_band(x: float, col: int, interior: bool = False) -> bool:
    """x inside column `col`'s share of the sheet width (`interior`: not on its edges, where
    a tile-relative reading is just as likely)."""
    m = 0.01 if interior else -1e-6
    return col / GRID_COLS + m <= x <= (col + 1) / GRID_COLS - m


def sheet_global_x(xs: dict[str, float], cols: dict[str, int]) -> bool:
    """True when Gemini answered subject_x_center in SHEET coordinates instead of tile ones:
    most informative tiles' x (not ~0.5) falls inside their own column's band
    [col/4, (col+1)/4] (by chance only ~25 % would), with tiles from 2+ columns.
    E.g. a centred face in column 3 comes back as 0.82."""
    pts = [(xs[sid], cols[sid]) for sid in xs if sid in cols and abs(xs[sid] - 0.5) > CENTRED]
    if len(pts) < SHEET_GLOBAL_MIN or len({c for _, c in pts}) < 2:
        return False
    return sum(_in_band(x, c) for x, c in pts) >= SHEET_GLOBAL_SHARE * len(pts)


# A keyframe face this tall (share of the frame), with at most PERFORMER_FACES of them, is a
# performer (not the crowd): its centre replaces the sheet's x.
ARTIST_TAGS = {"artist_closeup", "artist_entry"}
PERFORMER_FACE_H = 0.12
PERFORMER_FACES = 2


def keyframe_face_x(keyframe: Path) -> float | None:
    """Centre of the performer's face on a shot's keyframe (services/face_center.py)."""
    from services import face_center

    img = cv2.imread(str(keyframe))
    if img is None:
        return None
    big = [f for f in face_center.faces(img) if f[1] >= (PERFORMER_FACE_H * img.shape[0]) ** 2 * 0.6]
    if not big or len(big) > PERFORMER_FACES:
        return None
    return face_center.pick_primary(big, None)


def _parse_items(items: list, sheet: dict) -> dict[str, dict]:
    """Validate/clamp Gemini output and map tile-relative x back to frame-relative x
    (sheet-global answers are detected and converted back to tile-relative first)."""
    tile_w = sheet.get("tile_w", TILE_W)
    parsed: dict[str, dict] = {}
    raw_x: dict[str, float] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_id = str(item.get("tile_id") or item.get("shot_id") or "").strip()
        sid = _resolve_shot_id(raw_id, sheet)
        if sid is None:
            continue
        tags = [t for t in item.get("tags", []) if t in ALLOWED_TAGS]
        tags = list(dict.fromkeys(tags))  # dedupe while keeping order
        try:
            energy = min(10.0, max(1.0, float(item.get("visual_energy", 5.0))))
        except (TypeError, ValueError):
            energy = 5.0
        try:
            raw_x[sid] = _clip01(float(item.get("subject_x_center", 0.5)))
        except (TypeError, ValueError):
            raw_x[sid] = 0.5
        parsed[sid] = {"tags": tags, "visual_energy": round(energy, 2)}
    cols = sheet.get("cols") or {}
    is_global = sheet_global_x(raw_x, cols)
    if is_global:
        log.warning("Gemini returned sheet-wide x on %s; converting to tile x", sheet.get("sheet_path"))
    for sid, x_tile in raw_x.items():
        if is_global and abs(x_tile - 0.5) > CENTRED and _in_band(x_tile, cols[sid], interior=True):
            x_tile = _clip01(x_tile * GRID_COLS - cols[sid])
        x_off, content_w = sheet["boxes"].get(sid, (0, tile_w))
        parsed[sid]["subject_x_center"] = round(_clip01((x_tile * tile_w - x_off) / max(1, content_w)), 3)
    return parsed


def _tag_sheet(sheet: dict, user_focus: str) -> dict[str, dict]:
    sheet_path: Path = sheet["sheet_path"]
    for attempt in range(1 + GEMINI_RETRIES):
        try:
            t0 = time.perf_counter()
            raw_items = _call_gemini(sheet_path, sheet["labels"], user_focus)
            parsed = _parse_items(raw_items, sheet)
            log.info(
                "Gemini tagged %d/%d shots on %s in %.2fs",
                len(parsed), len(sheet["shot_ids"]), sheet_path.name, time.perf_counter() - t0,
            )
            return parsed
        except Exception as exc:
            log.warning("Gemini call failed for %s (attempt %d): %s", sheet_path.name, attempt + 1, exc)
            if "GenerateRequestsPerDay" in str(exc):
                break
            if attempt < GEMINI_RETRIES:
                time.sleep(0.5)
    return {}


def tag_with_gemini(sheets: list[dict], user_focus: str) -> dict[str, dict]:
    """Tag all contact sheets concurrently (<= 4 calls). Returns ``{}`` on unavailable key/failure."""
    if not config.GEMINI_API_KEY:
        log.warning("GEMINI_API_KEY not set; using deterministic OpenCV fallback ranking")
        return {}
    results: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=min(MAX_SHEETS, max(1, len(sheets)))) as pool:
        for part in pool.map(lambda s: _tag_sheet(s, user_focus), sheets):
            results.update(part)
    return results


# --- public API ---------------------------------------------------------------


def rank_shots(shots: list[RawShot], job_dir: str, user_focus: str = "", use_gemini: bool = True) -> ShotsResult:
    """Build 4x4 numbered contact sheets, tag via parallel Gemini Flash, score & save ``shots.json``.

    ``use_gemini=False`` skips tagging (no API call): shots are ranked on sharpness and motion only
    (the same fallback used when Gemini fails); the lyrics engine fills tags in from Qwen later."""
    width, height, fps = _probe_video_meta(job_dir, shots)
    if not shots:
        result = ShotsResult(video_width=width, video_height=height, fps=fps, shots=[])
        _save(result, job_dir)
        return result

    # Send at most 64 shots (4 sheets) to Gemini: the top 64 by OpenCV quality, kept in time order.
    by_quality = sorted(shots, key=lambda s: s.sharpness + s.motion, reverse=True)
    selected_ids = {s.shot_id for s in by_quality[:MAX_GEMINI_SHOTS]}
    selected = [s for s in shots if s.shot_id in selected_ids]

    tagged: dict[str, dict] = {}
    if use_gemini:
        try:
            sheets = build_contact_sheets(selected, job_dir)
            tagged = tag_with_gemini(sheets, user_focus)
        except Exception:
            log.exception("Contact-sheet/Gemini stage failed; using fallback ranking for all shots")

    # Never trust the sheet's x on artist shots whose keyframe shows the performer's face.
    by_id = {s.shot_id: s for s in shots}
    for sid, g in tagged.items():
        raw = by_id.get(sid)
        if raw is None or not set(g["tags"]) & ARTIST_TAGS:
            continue
        fx = keyframe_face_x(_abs_keyframe(raw, job_dir))
        if fx is not None:
            g["subject_x_center"] = round(fx, 3)

    ranked: list[Shot] = []
    for raw in shots:
        g = tagged.get(raw.shot_id)
        if g is None:
            g = {
                "tags": [],
                "visual_energy": _fallback_energy(raw),
                "subject_x_center": _fallback_x_center(_abs_keyframe(raw, job_dir)),
            }
        ranked.append(
            Shot(
                **raw.model_dump(),
                tags=g["tags"],
                visual_energy=g["visual_energy"],
                subject_x_center=g["subject_x_center"],
                composite_score=composite_score(g["visual_energy"], raw.sharpness, raw.motion),
            )
        )
    ranked.sort(key=lambda s: (-s.composite_score, s.start))
    log.info("rank_shots: %d shots, %d tagged by Gemini", len(ranked), len(tagged))

    result = ShotsResult(video_width=width, video_height=height, fps=fps, shots=ranked)
    _save(result, job_dir)
    return result


def _save(result: ShotsResult, job_dir: str) -> None:
    try:
        Path(job_dir).mkdir(parents=True, exist_ok=True)
        (Path(job_dir) / "shots.json").write_text(result.model_dump_json(indent=2))
    except OSError:
        log.exception("Could not write shots.json to %s", job_dir)
