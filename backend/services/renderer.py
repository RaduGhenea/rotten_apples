"""FFmpeg 9:16 vertical renderer with kinetic word reveal & zero-dropout audio muxing.

Renders a canonical `Timeline` into `{job_dir}/output.mp4` (1080x1920, 30fps, H.264 + AAC):
  - Never concatenates camera audio from individual clips (`concat=...:v=1:a=0`).
  - Normalizes every trimmed video segment before concat:
    `setpts=PTS-STARTPTS,fps=30,scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920...,setsar=1`
  - Slices ONE single continuous master audio track matching the exact summed clip duration
    (`total_duration`), clamping `audio_start` so `audio_start + total_duration <= track_duration`,
    and applying sample-accurate `atrim -> asetpts -> aresample=48000:async=1:first_pts=0 -> afade`
    encoded as `-c:a aac -b:a 192k -ar 48000 -ac 2 -shortest`.
  - Kinetic Lyric Reveal (`kinetic_lyric` / `kinetic_lyrics`): two typography presets
    (`cyan_pop` justified word-by-word block vs. `gold_center` centered karaoke phrase), synced to
    word timestamps, plus a moody colour grade.
  - Beat-Cut POV & Long-Take POV: wrapped centered hook/quote overlay.
  - EU AI Act Art. 9.2: `"AI-Assisted Edit"` visual badge + MP4 container metadata.
  - All text is drawn by services/text_overlay.py (Pillow PNGs composited with `overlay`), so
    no drawtext/libass FFmpeg build is required.
  - H.264 via the platform's hardware encoder when it works (h264_videotoolbox on macOS,
    h264_nvenc on NVIDIA), else libx264 (system_resources.video_encoder; VIDEO_ENCODER env).
  - Fast re-style: the full render also writes `base_clean.mp4` (cut, cropped and graded, no
    text) in the clip folder; a text-style change (restyle_timeline) only overlays the new
    text on it and copies the audio track, without decoding source.mp4 again.
  - hype_beat cut sound: the file in <repo>/sound_effects/ (or HYPE_CUT_SFX) is mixed in at
    every Timeline.sfx_timestamps point (`adelay` + `amix ... normalize=0`, so the song keeps
    its level, then a transparent `alimiter` at 0.95).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import uuid
from pathlib import Path

import config
from schemas import Clip, Timeline
from services import system_resources
from services.text_overlay import build_overlay_stream

log = logging.getLogger("clipper.renderer")

TARGET_WIDTH = 1080
TARGET_HEIGHT = 1920
TARGET_FPS = 30
AUDIO_FADE_IN_SEC = 0.05
AUDIO_FADE_OUT_SEC = 0.10

# Encoder settings. VideoToolbox -q:v 65 measured equal to libx264 -crf 23 (SSIM 0.9815 vs
# 0.9814 against a lossless render of the same 10 s cut, smaller file, ~1.5x faster).
# base_clean.mp4 is an intermediate that is encoded again on re-style: much higher quality.
_ENCODER_ARGS = {
    "h264_videotoolbox": {"final": ["-q:v", "65"], "base": ["-q:v", "88"]},
    "h264_nvenc": {"final": ["-preset", "p5", "-rc", "vbr", "-cq", "23", "-b:v", "0"],
                   "base": ["-preset", "p5", "-rc", "vbr", "-cq", "12", "-b:v", "0"]},
    "libx264": {"final": ["-preset", "veryfast", "-crf", "23"], "base": ["-preset", "veryfast", "-crf", "12"]},
}
# Re-style (interactive text edits): libx264 ultrafast at CRF 18 measured the same SSIM as the
# final encoders (0.9712 vs 0.9715 against a lossless reference) in 1.1 s instead of 1.95 s
# for a 12.7 s clip on an M3 (its single media engine caps VideoToolbox at ~195 fps at
# 1080x1920); the price is a bigger file (~12 Mbit/s).
RESTYLE_ARGS = ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p"]
BASE_NAME = "base_clean.mp4"
BASE_META = "base_clean.json"
SFX_EXTS = (".mp3", ".wav", ".m4a", ".ogg")
SFX_LIMIT = 0.95


def video_args(kind: str = "final") -> list[str]:
    enc = system_resources.video_encoder()
    return ["-c:v", enc, *_ENCODER_ARGS.get(enc, _ENCODER_ARGS["libx264"])[kind], "-pix_fmt", "yuv420p"]


# --- cut sound effect -----------------------------------------------------------------

_AUDIO_MAGIC = ((b"ID3", "mp3"), (b"\xff\xfb", "mp3"), (b"\xff\xf3", "mp3"), (b"\xff\xf2", "mp3"),
                (b"OggS", "ogg"), (b"fLaC", "flac"))
_SFX_WARNED = False


def _sniff_audio(path: Path) -> str | None:
    """Audio container from the file's first bytes (files are sometimes saved with a wrong
    extension, e.g. an MP3 named .jpeg): FFmpeg format name, or None."""
    try:
        head = path.read_bytes()[:12]
    except OSError:
        return None
    for magic, fmt in _AUDIO_MAGIC:
        if head.startswith(magic):
            return fmt
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "wav"
    if head[4:8] == b"ftyp":
        return "mov"
    return None


def find_cut_sfx() -> tuple[Path, str | None] | None:
    """(path, forced FFmpeg input format or None) of the hype_beat cut sound: HYPE_CUT_SFX, else
    the first audio file in <repo>/sound_effects/ (by extension, then by content)."""
    global _SFX_WARNED
    env = os.getenv("HYPE_CUT_SFX", "").strip()
    if env:
        path = Path(env).expanduser()
        if path.is_file():
            return path, None if path.suffix.lower() in SFX_EXTS else _sniff_audio(path)
        log.warning("HYPE_CUT_SFX=%s does not exist", env)
    folder = config.REPO_ROOT / "sound_effects"
    files = sorted(p for p in folder.iterdir() if p.is_file()) if folder.is_dir() else []
    for p in files:
        if p.suffix.lower() in SFX_EXTS:
            return p, None
    for p in files:
        fmt = _sniff_audio(p)
        if fmt:
            return p, fmt
    if not _SFX_WARNED:
        _SFX_WARNED = True
        log.warning("No sound effect in %s (or HYPE_CUT_SFX): hype_beat cuts render without it", folder)
    return None


def _search_roots(job_path: Path) -> tuple[Path, ...]:
    """Search `job_path` first, then parent job workspace if rendering inside `variants/{id}/`."""
    roots = [job_path]
    if job_path.parent.name in ("variants", "clips"):
        roots.append(job_path.parent.parent)
    elif job_path.parent.is_dir():
        roots.append(job_path.parent)
    return tuple(roots)


def _resolve_media_path(job_path: Path, filename: str, fallbacks: tuple[str, ...] = ()) -> Path:
    """Resolve a media path relative to `job_dir` (or parent workspace) with safe fallbacks."""
    candidate = Path(filename)
    if candidate.is_absolute() and candidate.is_file():
        return candidate
    roots = _search_roots(job_path)
    for root in roots:
        in_dir = root / filename
        if in_dir.is_file():
            return in_dir
    for fb in fallbacks:
        for root in roots:
            fb_path = root / fb
            if fb_path.is_file():
                return fb_path
    raise FileNotFoundError(f"Media file '{filename}' not found in {job_path}")


def _probe_duration(media_path: Path) -> float | None:
    """Return media duration in seconds via ffprobe, or None if unavailable."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "csv=p=0",
        str(media_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and proc.stdout.strip():
            dur = float(proc.stdout.strip())
            return dur if dur > 0 else None
    except (OSError, ValueError):
        pass
    return None


def _find_master_audio(job_path: Path) -> Path | None:
    """Return an uploaded `master_audio.*` file in `job_path` (or parent job dir) if present."""
    for root in _search_roots(job_path):
        for p in sorted(root.glob("master_audio.*")):
            if p.is_file():
                return p
    return None


def _has_audio_stream(media_path: Path) -> bool:
    """Check via ffprobe whether `media_path` contains at least one audio stream."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_type",
        "-of",
        "csv=p=0",
        str(media_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        return proc.returncode == 0 and "audio" in proc.stdout.strip()
    except OSError:
        return False


def _is_kinetic_template(template: str) -> bool:
    return template in ("kinetic_lyrics", "kinetic_lyric")


# Timelines with more cuts than this are rendered in two stages: every cut is first trimmed
# and normalised on its own (one decoder at a time, lossless intermediate), then the final
# pass reads those small files. Many simultaneous 4K decoders (e.g. 8+ rapid 0.2 s cuts)
# would otherwise each hold their own reference-frame buffers and spike RAM past 8 GB.
MAX_DIRECT_INPUTS = 8
# Up to 1080p sources the decoders are small and the single pass is faster (measured: 14-cut
# timeline 10.7 s direct vs 12.8 s two-stage, bit-identical frames), so the limit is higher.
MAX_DIRECT_INPUTS_HD = 24
HD_PIXELS = 1920 * 1080


def _probe_pixels(media_path: Path) -> int | None:
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
           "-of", "csv=p=0", str(media_path)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        w, h = (int(x) for x in proc.stdout.strip().split(",")[:2])
        return w * h
    except (OSError, ValueError):
        return None


def _direct_input_limit(sources: set[Path]) -> int:
    pixels = [_probe_pixels(p) for p in sources]
    if pixels and all(px is not None and px <= HD_PIXELS for px in pixels):
        return MAX_DIRECT_INPUTS_HD
    return MAX_DIRECT_INPUTS

# Punch-in: a clip whose id ends in "_punch<zoom*100>" (e.g. "c_09_punch118") is scaled up by
# that factor before the 9:16 crop, centred on its crop_x. Used to turn a three-quarter shot
# into bust framing when a video has no close-up (Clip has no zoom field; see hype_engine).
PUNCH_SUFFIX = "_punch"


def punch_in_zoom(clip_id: str) -> float:
    head, sep, tail = clip_id.rpartition(PUNCH_SUFFIX)
    if sep and tail.isdigit():
        return max(1.0, min(2.0, int(tail) / 100))
    return 1.0


def _segment_chain(clip: Clip, level: str) -> str:
    """setpts/fps/scale/crop chain that turns one trimmed input into a 1080x1920 30 fps cut."""
    zoom = punch_in_zoom(clip.clip_id)
    w = int(round(TARGET_WIDTH * zoom / 2)) * 2
    h = int(round(TARGET_HEIGHT * zoom / 2)) * 2
    if level in ("plain", "video_only"):
        crop_expr = f"crop={TARGET_WIDTH}:{TARGET_HEIGHT}"
    else:
        crop_x = min(1.0, max(0.0, clip.crop_x))
        half_w = TARGET_WIDTH // 2
        crop_expr = (
            f"crop={TARGET_WIDTH}:{TARGET_HEIGHT}:"
            f"x='max(0,min(iw-{TARGET_WIDTH},iw*{crop_x:.4f}-{half_w}))':"
            f"y='(ih-{TARGET_HEIGHT})/2'"
        )
    # Normalize timestamps, constant 30fps, 1080x1920 fill-scale + crop, and SAR=1 before concat
    return (
        f"setpts=PTS-STARTPTS,"
        f"fps={TARGET_FPS},"
        f"scale={w}:{h}:force_original_aspect_ratio=increase,"
        f"{crop_expr},"
        f"setsar=1,"
        f"format=yuv420p"
    )


def _pretrim_segments(resolved_clips: list[tuple[Clip, Path, float, float]], level: str,
                      scratch: Path) -> list[Path]:
    """Stage 1 of a many-cut render: each cut trimmed + normalised alone (lossless x264)."""
    scratch.mkdir(parents=True, exist_ok=True)
    out = []
    for idx, (clip, clip_src, in_sec, duration) in enumerate(resolved_clips):
        seg = scratch / f"seg_{idx:03d}.mp4"
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-threads", "2",
               "-ss", f"{in_sec:.4f}", "-t", f"{duration:.4f}", "-i", str(clip_src),
               "-vf", _segment_chain(clip, level), "-an",
               "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0", str(seg)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not seg.is_file():
            raise RuntimeError(f"segment {idx} trim failed (ffmpeg exit {proc.returncode}): {proc.stderr.strip()}")
        out.append(seg)
    return out


def _build_render_command(
    timeline: Timeline,
    clips: list[Clip],
    job_path: Path,
    out_path: Path,
    level: str,
    duration_cache: dict[Path, float | None],
    scratch: Path | None = None,
    base_path: Path | None = None,
) -> list[str]:
    """Build the FFmpeg command for one render attempt. `base_path` (full level only): also
    write the cut + graded video without text there (second output of the same pass)."""
    def get_duration(p: Path) -> float | None:
        if p not in duration_cache:
            duration_cache[p] = _probe_duration(p)
        return duration_cache[p]

    resolved_clips: list[tuple[Clip, Path, float, float]] = []
    for clip in clips:
        clip_src = _resolve_media_path(job_path, clip.source_file, fallbacks=("source.mp4",))
        src_dur = get_duration(clip_src)
        in_sec = max(0.0, clip.in_sec)
        out_sec = clip.out_sec
        if src_dur is not None:
            if in_sec >= src_dur - 0.05:
                log.warning(
                    "Skipping clip %s: in_sec=%.2fs exceeds source duration %.2fs.",
                    clip.clip_id, in_sec, src_dur,
                )
                continue
            if out_sec > src_dur:
                log.warning(
                    "Clamping clip %s out_sec from %.2fs to source duration %.2fs.",
                    clip.clip_id, out_sec, src_dur,
                )
                out_sec = src_dur
        if out_sec - in_sec >= 0.05:
            resolved_clips.append((clip, clip_src, in_sec, out_sec - in_sec))

    if not resolved_clips:
        fallback_src = _resolve_media_path(job_path, clips[0].source_file, fallbacks=("source.mp4",))
        src_dur = get_duration(fallback_src) or 5.0
        log.warning("All clips out of source bounds; falling back to 0.0..%.2fs.", min(src_dur, 8.0))
        resolved_clips.append((clips[0], fallback_src, 0.0, max(0.5, min(src_dur, 8.0))))

    cmd: list[str] = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-filter_threads", "2"]
    filter_parts: list[str] = []
    concat_inputs: list[str] = []
    total_video_dur = sum(duration for _, _, _, duration in resolved_clips)

    # Video inputs ONLY: source clip audio is never mapped or concatenated.
    # `-threads 2` per input prevents 9x16 4K reference-frame buffers from spiking >8 GB RAM on laptops.
    pretrimmed = None
    if scratch is not None and len(resolved_clips) > MAX_DIRECT_INPUTS:
        if len(resolved_clips) > _direct_input_limit({src for _, src, _, _ in resolved_clips}):
            pretrimmed = _pretrim_segments(resolved_clips, level, scratch)
    for idx, (clip, clip_src, in_sec, duration) in enumerate(resolved_clips):
        if pretrimmed is not None:
            # already 1080x1920, 30 fps, trimmed: only timestamps / format are re-asserted
            cmd.extend(["-threads", "2", "-i", str(pretrimmed[idx])])
            chain = f"setpts=PTS-STARTPTS,fps={TARGET_FPS},setsar=1,format=yuv420p"
        else:
            cmd.extend(["-threads", "2", "-ss", f"{in_sec:.4f}", "-t", f"{duration:.4f}", "-i", str(clip_src)])
            chain = _segment_chain(clip, level)
        filter_parts.append(f"[{idx}:v]{chain}[v{idx}]")
        concat_inputs.append(f"[v{idx}]")

    if len(resolved_clips) == 1:
        current_v = "v0"
    else:
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={len(resolved_clips)}:v=1:a=0[vcat]")
        current_v = "vcat"

    next_input = len(resolved_clips)

    if level == "full" and _is_kinetic_template(timeline.template):
        # Moody music-video grade like the kinetic reference: a bit more contrast and
        # saturation, slightly darker, soft vignette (stock filters, any FFmpeg build).
        filter_parts.append(
            f"[{current_v}]eq=contrast=1.08:saturation=1.12:brightness=-0.02,vignette=angle=PI/5[graded]"
        )
        current_v = "graded"

    write_base = base_path is not None and level == "full"
    if write_base:
        filter_parts.append(f"[{current_v}]split=2[vbase][vmain]")
        current_v = "vmain"
    final_v = f"[{current_v}]"
    if level == "full":
        # Hook, lyrics and AI badge are Pillow-drawn PNGs (see text_overlay.py): one image
        # stream, composited with `overlay`, which every FFmpeg build has (no drawtext/libass).
        playlist = build_overlay_stream(timeline, job_path, total_video_dur)
        if playlist is not None:
            cmd.extend(["-f", "concat", "-safe", "0", "-i", str(playlist)])
            filter_parts.append(
                f"[{next_input}:v]format=rgba,setpts=PTS-STARTPTS[txt];"
                f"[{current_v}][txt]overlay=0:0:eof_action=pass:format=auto[vout]"
            )
            next_input += 1
            final_v = "[vout]"

    # Single continuous master audio slice matching `total_video_dur` with sample-accurate `atrim`.
    audio_map: str | None = None
    if level != "video_only" and total_video_dur > 0.05:
        master_audio = _find_master_audio(job_path)
        audio_src: Path | None = None
        if timeline.audio.source_file == "audio.wav" and master_audio is not None:
            audio_src = master_audio
        else:
            fallbacks = ((master_audio.name,) if master_audio else ()) + ("source.mp4", "audio.wav")
            try:
                audio_src = _resolve_media_path(job_path, timeline.audio.source_file, fallbacks=fallbacks)
            except FileNotFoundError:
                if level != "plain":
                    raise
                audio_src = None

        if audio_src is not None and _has_audio_stream(audio_src):
            audio_start = max(0.0, timeline.audio.start)
            audio_src_dur = get_duration(audio_src)
            if audio_src_dur is not None and audio_src_dur > 0:
                if total_video_dur >= audio_src_dur:
                    audio_start = 0.0
                    slice_dur = audio_src_dur
                else:
                    # Clamp audio_start so audio_start + total_video_dur <= track_duration (no trailing silence)
                    if audio_start + total_video_dur > audio_src_dur:
                        clamped = max(0.0, audio_src_dur - total_video_dur)
                        log.warning(
                            "Clamping audio_start from %.2fs to %.2fs so %.2fs audio fits track duration %.2fs.",
                            audio_start, clamped, total_video_dur, audio_src_dur,
                        )
                        audio_start = clamped
                    slice_dur = total_video_dur
            else:
                slice_dur = total_video_dur

            if slice_dur >= 0.05:
                audio_input_idx = next_input
                cmd.extend(["-i", str(audio_src)])
                next_input += 1
                fade_in = min(AUDIO_FADE_IN_SEC, slice_dur * 0.25)
                fade_out = min(AUDIO_FADE_OUT_SEC, slice_dur * 0.25)
                fade_out_st = max(0.0, slice_dur - fade_out)
                master = (
                    f"[{audio_input_idx}:a:0]"
                    f"atrim=start={audio_start:.4f}:duration={slice_dur:.4f},"
                    f"asetpts=PTS-STARTPTS,"
                    f"aresample=48000:async=1:first_pts=0,"
                    f"afade=t=in:st=0:d={fade_in:.3f},"
                    f"afade=t=out:st={fade_out_st:.4f}:d={fade_out:.3f}"
                )
                hits = [t for t in timeline.sfx_timestamps if 0.0 <= t < slice_dur - 0.01]
                sfx = find_cut_sfx() if hits and level != "plain" else None
                if sfx is not None:
                    path, fmt = sfx
                    cmd.extend((["-f", fmt] if fmt else []) + ["-i", str(path)])
                    sfx_idx = next_input
                    next_input += 1
                    stereo = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
                    labels = "".join(f"[sfx{k}]" for k in range(len(hits)))
                    filter_parts.append(f"{master},{stereo}[amaster]")
                    filter_parts.append(f"[{sfx_idx}:a:0]{stereo},asplit={len(hits)}{labels}")
                    for k, t in enumerate(hits):
                        ms = round(t * 1000)
                        filter_parts.append(f"[sfx{k}]adelay={ms}|{ms}[hit{k}]")
                    # normalize=0: amix must not divide the song by the number of inputs;
                    # the limiter only touches peaks above SFX_LIMIT (no auto gain).
                    filter_parts.append(
                        "[amaster]" + "".join(f"[hit{k}]" for k in range(len(hits)))
                        + f"amix=inputs={len(hits) + 1}:duration=first:dropout_transition=0:normalize=0,"
                        f"alimiter=limit={SFX_LIMIT}:level=false:latency=true[aout]"
                    )
                else:
                    filter_parts.append(f"{master}[aout]")
                audio_map = "[aout]"
        elif audio_src is not None:
            log.warning("Audio source %s has no audio stream; rendering silent video.", audio_src)

    cmd.extend(["-filter_complex", ";".join(filter_parts), "-map", final_v])
    if audio_map is not None:
        cmd.extend(["-map", audio_map, "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"])
    else:
        cmd.append("-an")

    cmd.extend([*video_args("final"), "-r", str(TARGET_FPS), "-movflags", "+faststart", "-shortest"])
    cmd.extend(_disclosure(timeline))
    cmd.append(str(out_path))
    if write_base:
        cmd.extend(["-map", "[vbase]", "-an", *video_args("base"), "-r", str(TARGET_FPS),
                    "-movflags", "+faststart", str(base_path)])
    return cmd


def _disclosure(timeline: Timeline) -> list[str]:
    """EU AI Act: the "AI-Assisted Edit" label in the MP4 container metadata."""
    if not timeline.ai_disclosure_badge:
        return []
    return ["-metadata", "comment=AI-Assisted Edit", "-metadata", "description=AI-Assisted Edit (HACKSTAGE 2026)"]


def _check_timeline_drift(clips: list[Clip]) -> None:
    """Warn if clip `timeline_start`/`timeline_end` has gaps, overlaps, or duration drift."""
    cursor = 0.0
    for clip in clips:
        src_dur = clip.out_sec - clip.in_sec
        tl_dur = clip.timeline_end - clip.timeline_start
        if abs(clip.timeline_start - cursor) > 0.05:
            log.warning(
                "Clip %s timeline_start=%.2fs drifts from expected %.2fs (gap/overlap).",
                clip.clip_id, clip.timeline_start, cursor,
            )
        if tl_dur > 0 and abs(src_dur - tl_dur) > 0.05:
            log.warning(
                "Clip %s source duration (%.2fs) != timeline duration (%.2fs).",
                clip.clip_id, src_dur, tl_dur,
            )
        cursor += src_dur


RENDER_LEVELS = ("full", "no_text", "plain", "video_only")


def _base_key(timeline: Timeline) -> str:
    """What base_clean.mp4 depends on: everything but the text (lyrics, hook, style)."""
    body = timeline.model_dump(include={"template", "audio", "clips"})
    return hashlib.sha1(json.dumps(body, sort_keys=True).encode()).hexdigest()


def render_timeline(timeline: Timeline, job_dir: str) -> str:
    """Render `{job_dir}/output.mp4` from a canonical `Timeline` and return its path
    (also `{job_dir}/base_clean.mp4`, the same edit without text, for restyle_timeline)."""
    job_path = Path(job_dir)
    job_path.mkdir(parents=True, exist_ok=True)
    output_path = job_path / "output.mp4"

    clips = [c for c in timeline.clips if c.out_sec > c.in_sec]
    if not clips:
        raise ValueError("Timeline contains no valid clips (out_sec must be > in_sec).")

    _check_timeline_drift(clips)

    duration_cache: dict[Path, float | None] = {}
    errors: list[str] = []
    base_path, meta_path = job_path / BASE_NAME, job_path / BASE_META
    meta_path.unlink(missing_ok=True)
    for level in RENDER_LEVELS:
        tag = uuid.uuid4().hex[:8]
        tmp_path = job_path / f".output.{tag}.tmp.mp4"
        tmp_base = job_path / f".base.{tag}.tmp.mp4"
        scratch = job_path / f".segments.{tag}"
        try:
            cmd = _build_render_command(timeline, clips, job_path, tmp_path, level, duration_cache, scratch,
                                        base_path=tmp_base)
            log.info("Render attempt '%s': %d clips -> %s", level, len(clips), output_path)
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"ffmpeg exit {proc.returncode}: {proc.stderr.strip()}")
            if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
                raise RuntimeError("ffmpeg produced no output")
            os.replace(tmp_path, output_path)
            if tmp_base.is_file() and tmp_base.stat().st_size > 0:
                os.replace(tmp_base, base_path)
                meta_path.write_text(json.dumps({"key": _base_key(timeline), "total": _total(clips, timeline)}),
                                     encoding="utf-8")
            if level != "full":
                log.warning("Rendered with fallback level '%s' (earlier attempts failed).", level)
            return str(output_path)
        except Exception as exc:  # noqa: BLE001
            log.error("Render attempt '%s' failed: %s", level, exc)
            errors.append(f"[{level}] {exc}")
        finally:
            tmp_path.unlink(missing_ok=True)
            tmp_base.unlink(missing_ok=True)
            shutil.rmtree(scratch, ignore_errors=True)

    raise RuntimeError("All render attempts failed:\n" + "\n".join(errors))


def _total(clips: list[Clip], timeline: Timeline) -> float:
    return round(sum(c.out_sec - c.in_sec for c in clips), 4)


def restyle_timeline(timeline: Timeline, job_dir: str) -> str:
    """Re-render `{job_dir}/output.mp4` after a text-style change: the new text over
    base_clean.mp4, the audio track copied from the current output (song + cut sounds are
    unchanged). Falls back to a full render when the base is missing or from another edit."""
    job_path = Path(job_dir)
    output_path, base_path, meta_path = job_path / "output.mp4", job_path / BASE_NAME, job_path / BASE_META
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    if meta.get("key") != _base_key(timeline) or not base_path.is_file() or not output_path.is_file():
        log.info("No matching base_clean.mp4 in %s: full render", job_path)
        return render_timeline(timeline, job_dir)

    playlist = build_overlay_stream(timeline, job_path, float(meta["total"]))
    tmp_path = job_path / f".output.{uuid.uuid4().hex[:8]}.tmp.mp4"
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(base_path)]
    if playlist is not None:
        cmd += ["-f", "concat", "-safe", "0", "-i", str(playlist), "-i", str(output_path),
                "-filter_complex", "[1:v]format=rgba,setpts=PTS-STARTPTS[txt];"
                "[0:v][txt]overlay=0:0:eof_action=pass:format=auto[vout]", "-map", "[vout]", "-map", "2:a?"]
    else:
        cmd += ["-i", str(output_path), "-map", "0:v", "-map", "1:a?"]
    cmd += ["-c:a", "copy", *RESTYLE_ARGS, "-r", str(TARGET_FPS), "-movflags", "+faststart",
            *_disclosure(timeline), str(tmp_path)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not tmp_path.is_file() or tmp_path.stat().st_size == 0:
            log.error("Re-style render failed (exit %s): %s", proc.returncode, proc.stderr.strip())
            return render_timeline(timeline, job_dir)
        os.replace(tmp_path, output_path)
        return str(output_path)
    finally:
        tmp_path.unlink(missing_ok=True)
