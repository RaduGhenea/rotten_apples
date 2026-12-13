"""FCPXML v1.10 + JSON bundle exporters. Owner: Dev 4.

Produces human-NLE fallback exports from a canonical Timeline:
  - export_fcpxml: FCPXML v1.10 ({job_dir}/export.fcpxml) for DaVinci Resolve,
    Premiere Pro and Final Cut Pro:
      * 1080x1920 vertical sequence; each source gets its own <format> (real size + fps)
      * frame-aligned <asset-clip> cuts with an <adjust-transform> that reproduces the
        renderer's 9:16 crop on clip.crop_x (instead of letterboxing the 16:9 source)
      * hype_beat punch-ins (clip ids ending "_punch118") scale the same 1.18x
      * camera audio on the video clips is muted (-96dB); the master audio slice sits on
        lane -1 (audio only), so nothing plays twice
      * the hype_beat cut sound (Timeline.sfx_timestamps) on lane -2, one clip per hit, from a
        copy with a real audio extension next to the export (editors go by the extension)
      * <title> nodes for the POV hook, lyrics (in the clip's text style: font, size,
        colour from text_style.json) and the AI-Assisted Edit disclosure
  - export_json_bundle: canonical EDL bundle ({job_dir}/export.json) with schema
    version and EU AI Act disclosure metadata for custom/web/CapCut adapters.

All times are exact rationals (fractions.Fraction): clip `start` is snapped to the
source's own frame grid, `offset`/`duration` to the 30fps sequence grid.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

from schemas import SCHEMA_VERSION, Timeline
from services.renderer import find_cut_sfx, punch_in_zoom

log = logging.getLogger("clipper.exporters")

SEQ_WIDTH = 1080
SEQ_HEIGHT = 1920
SEQ_FPS = 30
SEQ_FRAME = Fraction(1, SEQ_FPS)

# Used when ffprobe is unavailable or the file is missing.
DEFAULT_SRC_WIDTH = 1920
DEFAULT_SRC_HEIGHT = 1080
DEFAULT_SRC_FRAME = Fraction(1, 30)

MUTE_DB = "-96dB"

BASIC_TITLE_UID = (
    ".../Titles.localized/Bumper:Opener.localized/Basic Title.localized/Basic Title.moti"
)


# --- time helpers ---------------------------------------------------------------


def _t(value: Fraction) -> str:
    """Format a rational number of seconds as an FCPXML time string."""
    if value <= 0:
        return "0s"
    if value.denominator == 1:
        return f"{value.numerator}s"
    return f"{value.numerator}/{value.denominator}s"


def _snap(seconds: float | Fraction, frame: Fraction) -> Fraction:
    """Snap seconds to the nearest whole frame of the given frame duration."""
    frames = round(Fraction(seconds).limit_denominator(1_000_000) / frame)
    return max(0, frames) * frame


# --- media probing --------------------------------------------------------------


@dataclass
class MediaInfo:
    exists: bool
    duration: float
    has_video: bool
    has_audio: bool
    width: int
    height: int
    frame: Fraction  # frame duration in seconds, e.g. 1/25
    channels: int = 2
    sample_rate: int = 48000


def _parse_rate(rate: str | None) -> Fraction | None:
    """Parse an ffprobe rate like '30000/1001' into frames-per-second; None if unusable."""
    if not rate or rate in ("0/0", "0"):
        return None
    try:
        fps = Fraction(rate)
    except (ValueError, ZeroDivisionError):
        return None
    if not (1 <= fps <= 120):
        return None
    return fps.limit_denominator(1001)


def _probe_media(path: Path) -> MediaInfo:
    """Probe size, frame rate, duration and stream presence via ffprobe (safe defaults)."""
    info = MediaInfo(
        exists=path.is_file(),
        duration=0.0,
        has_video=False,
        has_audio=False,
        width=DEFAULT_SRC_WIDTH,
        height=DEFAULT_SRC_HEIGHT,
        frame=DEFAULT_SRC_FRAME,
    )
    if not info.exists:
        return info

    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration:stream=codec_type,width,height,avg_frame_rate,r_frame_rate,duration,channels,sample_rate",
        "-of", "json", str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            log.warning("ffprobe failed for %s: %s", path, proc.stderr.strip())
            return info
        data = json.loads(proc.stdout)
    except (OSError, ValueError):
        return info

    streams = data.get("streams", [])
    info.duration = float(data.get("format", {}).get("duration") or 0.0)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if audio:
        info.has_audio = True
        info.channels = int(audio.get("channels") or 2)
        info.sample_rate = int(audio.get("sample_rate") or 48000)
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video:
        # An NLE links an asset only if its declared length fits the media: use the video
        # stream's own length (the container's is often longer, padded to the audio).
        if float(video.get("duration") or 0) > 0:
            info.duration = float(video["duration"])
        info.has_video = True
        info.width = int(video.get("width") or DEFAULT_SRC_WIDTH)
        info.height = int(video.get("height") or DEFAULT_SRC_HEIGHT)
        # avg_frame_rate is more reliable for phone (VFR) footage; r_frame_rate as backup.
        fps = _parse_rate(video.get("avg_frame_rate")) or _parse_rate(video.get("r_frame_rate"))
        if fps:
            info.frame = 1 / fps
    return info


def _resolve_asset_path(job_path: Path, filename: str) -> Path:
    candidate = Path(filename)
    if candidate.is_absolute():
        return candidate
    in_job = (job_path / filename).resolve()
    if in_job.is_file():
        return in_job
    if job_path.parent.name in ("variants", "clips"):
        in_root = (job_path.parent.parent / filename).resolve()
        if in_root.is_file():
            return in_root
    return in_job


# --- crop -> transform ------------------------------------------------------------


def _crop_transform(src_w: int, src_h: int, crop_x: float, zoom: float = 1.0) -> tuple[float, float]:
    """Return (scale, position_x) reproducing the renderer's 9:16 crop in an NLE (`zoom`: the
    renderer's punch-in, applied before the crop).

    The NLE conforms the source into the sequence with "fit" (set explicitly via
    <adjust-conform type="fit"/>). We then scale up from fit to fill and slide
    horizontally so the crop window centred on crop_x lands in frame. The shift is
    clamped exactly like the renderer clamps its crop window, so no black edges show.

    FCPXML position units: 100 units == sequence frame height, origin at centre.
    """
    fit = min(SEQ_WIDTH / src_w, SEQ_HEIGHT / src_h)
    fill = max(SEQ_WIDTH / src_w, SEQ_HEIGHT / src_h) * zoom
    scale = fill / fit

    displayed_w = src_w * fill  # source width in sequence pixels after fill
    max_shift = max(0.0, (displayed_w - SEQ_WIDTH) / 2)
    crop_x = min(1.0, max(0.0, crop_x))
    shift_px = min(max_shift, max(-max_shift, -(crop_x - 0.5) * displayed_w))
    position_x = shift_px / SEQ_HEIGHT * 100 + 0.0  # + 0.0 avoids printing "-0.0000"
    return scale, position_x


# --- titles -----------------------------------------------------------------------


def _add_title_node(
    parent_clip: ET.Element,
    *,
    title_ref: str,
    lane: str,
    offset: Fraction,
    duration: Fraction,
    name: str,
    text: str,
    style_id: str,
    font_size: int = 64,
    font: str = "Helvetica",
    color: str = "1 1 1 1",
) -> None:
    """Attach an FCPXML <title> node to a spine clip."""
    title_el = ET.SubElement(
        parent_clip,
        "title",
        {
            "ref": title_ref,
            "lane": lane,
            "offset": _t(offset),
            "name": name,
            "duration": _t(max(SEQ_FRAME, duration)),
        },
    )
    text_el = ET.SubElement(title_el, "text")
    ts_el = ET.SubElement(text_el, "text-style", {"ref": style_id})
    ts_el.text = text

    style_def = ET.SubElement(title_el, "text-style-def", {"id": style_id})
    ET.SubElement(
        style_def,
        "text-style",
        {
            "font": font,
            "fontSize": str(font_size),
            "fontFace": "Bold",
            "fontColor": color,
            "strokeColor": "0 0 0 1",
            "strokeWidth": "3",
            "alignment": "center",
        },
    )


def _lyric_style(job_path: Path) -> tuple[str, int, str]:
    """(font family, size, "r g b a") for the lyric titles from the clip's text_style.json
    (the desktop editor's choice); Helvetica 70 white without one."""
    font, size, color = "Helvetica", 70, "1 1 1 1"
    try:
        raw = json.loads((job_path / "text_style.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return font, size, color
    if raw.get("font_path"):
        try:
            from PIL import ImageFont

            font = ImageFont.truetype(raw["font_path"], 12).getname()[0] or font
        except (OSError, ImportError):
            pass
    if raw.get("size"):
        size = max(24, min(240, int(raw["size"]) * 70 // 104))  # renderer px -> title points
    c = str(raw.get("color") or "")
    if len(c) == 7 and c.startswith("#"):
        try:
            color = " ".join(f"{int(c[i:i + 2], 16) / 255:.3f}" for i in (1, 3, 5)) + " 1"
        except ValueError:
            pass
    return font, size, color


_SFX_EXT = {"mp3": ".mp3", "ogg": ".ogg", "flac": ".flac", "wav": ".wav", "mov": ".m4a"}


def _sfx_asset(job_path: Path) -> str | None:
    """The cut sound as a file with a real audio extension next to the export."""
    found = find_cut_sfx()
    if found is None:
        return None
    path, fmt = found
    ext = _SFX_EXT.get(fmt or "", path.suffix.lower())
    target = job_path / f"cut_sfx{ext}"
    if not target.is_file() or target.stat().st_size != path.stat().st_size:
        target.write_bytes(path.read_bytes())
    return target.name


# --- FCPXML export -------------------------------------------------------------------


@dataclass
class _SpineEntry:
    element: ET.Element
    offset: Fraction  # position on the sequence
    duration: Fraction
    start: Fraction  # in-point inside the source


def export_fcpxml(timeline: Timeline, job_dir: str) -> str:
    """Write a FCPXML v1.10 project to {job_dir}/export.fcpxml and return its path."""
    job_path = Path(job_dir)
    job_path.mkdir(parents=True, exist_ok=True)
    out_path = job_path / "export.fcpxml"

    clips = [c for c in timeline.clips if c.out_sec > c.in_sec]
    if not clips:
        raise ValueError("Timeline contains no valid clips to export.")

    root = ET.Element("fcpxml", {"version": "1.10"})
    resources = ET.SubElement(root, "resources")
    rid_counter = 0

    def next_rid() -> str:
        nonlocal rid_counter
        rid_counter += 1
        return f"r{rid_counter}"

    # Sequence format: 1080x1920 vertical @ 30fps (custom format -> no "name" attribute).
    seq_format_id = next_rid()
    ET.SubElement(
        resources,
        "format",
        {
            "id": seq_format_id,
            "frameDuration": _t(SEQ_FRAME),
            "width": str(SEQ_WIDTH),
            "height": str(SEQ_HEIGHT),
            "colorSpace": "1-1-1 (Rec. 709)",
        },
    )

    # One <format> per distinct source geometry/frame rate.
    format_ids: dict[tuple[int, int, Fraction], str] = {}

    def format_for(info: MediaInfo) -> str:
        key = (info.width, info.height, info.frame)
        if key not in format_ids:
            fid = next_rid()
            format_ids[key] = fid
            ET.SubElement(
                resources,
                "format",
                {
                    "id": fid,
                    "frameDuration": _t(info.frame),
                    "width": str(info.width),
                    "height": str(info.height),
                    "colorSpace": "1-1-1 (Rec. 709)",
                },
            )
        return format_ids[key]

    # One <asset> per distinct media file.
    assets: dict[str, tuple[str, MediaInfo, str | None]] = {}  # filename -> (rid, info, format id)
    max_needed = max([c.out_sec for c in clips] + [timeline.audio.end]) + 1.0

    def register_asset(filename: str, expect_video: bool, expect_audio: bool) -> tuple[str, MediaInfo, str | None]:
        if filename in assets:
            return assets[filename]
        abs_path = _resolve_asset_path(job_path, filename)
        info = _probe_media(abs_path)
        if not info.exists:
            log.warning("Asset %s not found; using default format guesses.", abs_path)
            info.has_video, info.has_audio = expect_video, expect_audio
        frame = info.frame if info.has_video else SEQ_FRAME
        if info.duration > 0:  # the media's real length, whole frames only (never past its end)
            duration = int(Fraction(info.duration).limit_denominator(1_000_000) / frame) * frame
        else:
            duration = _snap(max(max_needed, 1.0), frame)
        fmt_id = format_for(info) if info.has_video else None

        rid = next_rid()
        attrs = {
            "id": rid,
            "name": abs_path.name,
            "start": "0s",
            "duration": _t(duration),
            "hasVideo": "1" if info.has_video else "0",
            "hasAudio": "1" if info.has_audio else "0",
        }
        if fmt_id:
            attrs["format"] = fmt_id
        if info.has_audio:
            attrs.update({"audioSources": "1", "audioChannels": str(info.channels),
                          "audioRate": str(info.sample_rate)})
        asset_el = ET.SubElement(resources, "asset", attrs)
        ET.SubElement(asset_el, "media-rep", {"kind": "original-media", "src": abs_path.as_uri()})

        assets[filename] = (rid, info, fmt_id)
        return assets[filename]

    for clip in clips:
        register_asset(clip.source_file, expect_video=True, expect_audio=True)
    audio_rid, audio_info, _ = register_asset(
        timeline.audio.source_file, expect_video=False, expect_audio=True
    )
    sfx_name = _sfx_asset(job_path) if timeline.sfx_timestamps else None
    sfx_rid, sfx_info = (register_asset(sfx_name, expect_video=False, expect_audio=True)[:2]
                         if sfx_name else (None, None))

    hook = timeline.overlay_hook if timeline.overlay_hook and timeline.overlay_hook.text.strip() else None
    lyrics = [ln for ln in timeline.lyrics if ln.text.strip() and ln.end > ln.start]
    title_ref = None
    if hook or lyrics or timeline.ai_disclosure_badge:
        title_ref = next_rid()
        ET.SubElement(resources, "effect", {"id": title_ref, "name": "Basic Title", "uid": BASIC_TITLE_UID})

    library = ET.SubElement(root, "library", {"location": job_path.resolve().as_uri()})
    event = ET.SubElement(library, "event", {"name": "HACKSTAGE Clipper"})
    project = ET.SubElement(event, "project", {"name": f"HACKSTAGE_{timeline.job_id}"})

    durations = [max(SEQ_FRAME, _snap(c.out_sec - c.in_sec, SEQ_FRAME)) for c in clips]
    total = sum(durations, Fraction(0))

    sequence = ET.SubElement(
        project,
        "sequence",
        {
            "format": seq_format_id,
            "duration": _t(total),
            "tcStart": "0s",
            "tcFormat": "NDF",
            "audioLayout": "stereo",
            "audioRate": "48k",
        },
    )
    spine = ET.SubElement(sequence, "spine")

    # Video clips on the primary storyline. Child order follows the FCPXML DTD:
    # note, adjust-conform, adjust-transform, adjust-volume, then anchored items.
    entries: list[_SpineEntry] = []
    cursor = Fraction(0)
    for clip, duration in zip(clips, durations):
        rid, info, fmt_id = assets[clip.source_file]
        start = _snap(clip.in_sec, info.frame)
        attrs = {
            "ref": rid,
            "offset": _t(cursor),
            "name": f"{clip.clip_id}_{clip.shot_id}",
            "start": _t(start),
            "duration": _t(duration),
            "tcFormat": "NDF",
        }
        if fmt_id:
            attrs["format"] = fmt_id
        if info.has_audio:
            attrs["audioRole"] = "dialogue"
        clip_el = ET.SubElement(spine, "asset-clip", attrs)

        note_el = ET.SubElement(clip_el, "note")
        note_el.text = f"tags={','.join(clip.tags) or '-'} crop_x={clip.crop_x:.2f}"

        scale, pos_x = _crop_transform(info.width, info.height, clip.crop_x, punch_in_zoom(clip.clip_id))
        ET.SubElement(clip_el, "adjust-conform", {"type": "fit"})
        ET.SubElement(
            clip_el,
            "adjust-transform",
            {"position": f"{pos_x:.4f} 0", "scale": f"{scale:.4f} {scale:.4f}", "anchor": "0 0"},
        )
        if info.has_audio:
            # Camera audio off: the master track below is the only thing that should play.
            ET.SubElement(clip_el, "adjust-volume", {"amount": MUTE_DB})

        entries.append(_SpineEntry(clip_el, cursor, duration, start))
        cursor += duration

    def anchor_at(seq_time: Fraction) -> tuple[ET.Element, Fraction]:
        """Spine clip covering seq_time, plus the matching time inside that clip."""
        for e in entries:
            if e.offset <= seq_time < e.offset + e.duration:
                return e.element, e.start + (seq_time - e.offset)
        first = entries[0]
        return first.element, first.start + max(Fraction(0), seq_time - first.offset)

    first = entries[0]

    # Master audio slice on lane -1, audio only, attached to the first spine clip.
    audio_len = max(Fraction(0), _snap(timeline.audio.end - timeline.audio.start, SEQ_FRAME))
    if audio_len > 0 and audio_info.has_audio:
        audio_frame = audio_info.frame if audio_info.has_video else SEQ_FRAME
        ET.SubElement(
            first.element,
            "asset-clip",
            {
                "ref": audio_rid,
                "lane": "-1",
                "offset": _t(first.start),
                "name": "Master Audio",
                "start": _t(_snap(timeline.audio.start, audio_frame)),
                "duration": _t(min(total, audio_len)),
                "srcEnable": "audio",
                "audioRole": "music",
            },
        )

    # The cut sound on lane -2: one short audio clip at every hit (hype_beat build-up cuts).
    if sfx_rid and sfx_info is not None and sfx_info.has_audio:
        hit_len = max(SEQ_FRAME, _snap(min(sfx_info.duration or 0.2, 1.0), SEQ_FRAME))
        for k, t in enumerate(timeline.sfx_timestamps, start=1):
            at = _snap(t, SEQ_FRAME)
            if at >= total:
                continue
            el, local = anchor_at(at)
            ET.SubElement(el, "asset-clip", {
                "ref": sfx_rid, "lane": "-2", "offset": _t(local), "name": f"Cut SFX {k}", "start": "0s",
                "duration": _t(min(hit_len, total - at)), "srcEnable": "audio", "audioRole": "effects",
            })

    # Titles: hook on lane 1, lyrics on lane 2, AI disclosure on lane 3.
    lyric_font, lyric_size, lyric_color = _lyric_style(job_path)
    style_idx = 1
    if title_ref and hook:
        start = _snap(hook.start, SEQ_FRAME)
        if start < total:
            el, local = anchor_at(start)
            _add_title_node(
                el,
                title_ref=title_ref,
                lane="1",
                offset=local,
                duration=min(_snap(max(0.1, hook.end - hook.start), SEQ_FRAME), total - start),
                name="POV Hook",
                text=hook.text.strip(),
                style_id=f"ts{style_idx}",
                font_size=64,
                font=lyric_font,
                color=lyric_color,
            )
            style_idx += 1

    for idx, line in enumerate(lyrics, start=1):
        start = _snap(line.start, SEQ_FRAME)
        if start >= total:
            continue
        el, local = anchor_at(start)
        _add_title_node(
            el,
            title_ref=title_ref,
            lane="2",
            offset=local,
            duration=min(_snap(line.end - line.start, SEQ_FRAME), total - start),
            name=f"Lyric {idx}",
            text=line.text.strip(),
            style_id=f"ts{style_idx}",
            font_size=lyric_size,
            font=lyric_font,
            color=lyric_color,
        )
        style_idx += 1

    if title_ref and timeline.ai_disclosure_badge:
        _add_title_node(
            first.element,
            title_ref=title_ref,
            lane="3",
            offset=first.start,
            duration=total,
            name="AI-Assisted Edit",
            text="AI-Assisted Edit",
            style_id=f"ts{style_idx}",
            font_size=24,
        )

    ET.indent(root, space="  ")
    xml_body = ET.tostring(root, encoding="unicode")
    full_xml = '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n' + xml_body + "\n"
    _atomic_write_text(out_path, full_xml)

    log.info("Exported FCPXML v1.10 (%d clips) to %s", len(clips), out_path)
    return str(out_path)


def _atomic_write_text(target: Path, content: str) -> None:
    """Write text to a temp sibling file and atomically replace target."""
    tmp = target.parent / f".{target.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def export_json_bundle(timeline: Timeline, job_dir: str) -> str:
    """Write canonical timeline JSON bundle with schema & AI metadata to {job_dir}/export.json."""
    job_path = Path(job_dir)
    job_path.mkdir(parents=True, exist_ok=True)
    path = job_path / "export.json"

    bundle = {
        "schema_version": SCHEMA_VERSION,
        "format": "hackstage-edl",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "ai_disclosure": {
            "enabled": timeline.ai_disclosure_badge,
            "label": "AI-Assisted Edit",
            "regulation": "EU AI Act Art. 9.2",
        },
        "timeline": timeline.model_dump(mode="json"),
    }
    _atomic_write_text(path, json.dumps(bundle, indent=2) + "\n")
    log.info("Exported JSON bundle to %s", path)
    return str(path)
