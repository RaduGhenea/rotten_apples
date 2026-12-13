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
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import uuid
from pathlib import Path

from schemas import Clip, Timeline
from services.text_overlay import build_overlay_stream

log = logging.getLogger("clipper.renderer")

TARGET_WIDTH = 1080
TARGET_HEIGHT = 1920
TARGET_FPS = 30
AUDIO_FADE_IN_SEC = 0.05
AUDIO_FADE_OUT_SEC = 0.10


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
) -> list[str]:
    """Build the FFmpeg command for one render attempt."""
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
                fade_in = min(AUDIO_FADE_IN_SEC, slice_dur * 0.25)
                fade_out = min(AUDIO_FADE_OUT_SEC, slice_dur * 0.25)
                fade_out_st = max(0.0, slice_dur - fade_out)
                filter_parts.append(
                    f"[{audio_input_idx}:a:0]"
                    f"atrim=start={audio_start:.4f}:duration={slice_dur:.4f},"
                    f"asetpts=PTS-STARTPTS,"
                    f"aresample=48000:async=1:first_pts=0,"
                    f"afade=t=in:st=0:d={fade_in:.3f},"
                    f"afade=t=out:st={fade_out_st:.4f}:d={fade_out:.3f}[aout]"
                )
                audio_map = "[aout]"
        elif audio_src is not None:
            log.warning("Audio source %s has no audio stream; rendering silent video.", audio_src)

    cmd.extend(["-filter_complex", ";".join(filter_parts), "-map", final_v])
    if audio_map is not None:
        cmd.extend(["-map", audio_map, "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"])
    else:
        cmd.append("-an")

    cmd.extend(
        [
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
            "-r", str(TARGET_FPS), "-movflags", "+faststart", "-shortest",
        ]
    )
    if timeline.ai_disclosure_badge:
        cmd.extend(
            [
                "-metadata", "comment=AI-Assisted Edit",
                "-metadata", "description=AI-Assisted Edit (HACKSTAGE 2026)",
            ]
        )
    cmd.append(str(out_path))
    return cmd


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


def render_timeline(timeline: Timeline, job_dir: str) -> str:
    """Render `{job_dir}/output.mp4` from a canonical `Timeline` and return its path."""
    job_path = Path(job_dir)
    job_path.mkdir(parents=True, exist_ok=True)
    output_path = job_path / "output.mp4"

    clips = [c for c in timeline.clips if c.out_sec > c.in_sec]
    if not clips:
        raise ValueError("Timeline contains no valid clips (out_sec must be > in_sec).")

    _check_timeline_drift(clips)

    duration_cache: dict[Path, float | None] = {}
    errors: list[str] = []
    for level in RENDER_LEVELS:
        tag = uuid.uuid4().hex[:8]
        tmp_path = job_path / f".output.{tag}.tmp.mp4"
        scratch = job_path / f".segments.{tag}"
        try:
            cmd = _build_render_command(timeline, clips, job_path, tmp_path, level, duration_cache, scratch)
            log.info("Render attempt '%s': %d clips -> %s", level, len(clips), output_path)
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"ffmpeg exit {proc.returncode}: {proc.stderr.strip()}")
            if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
                raise RuntimeError("ffmpeg produced no output")
            os.replace(tmp_path, output_path)
            if level != "full":
                log.warning("Rendered with fallback level '%s' (earlier attempts failed).", level)
            return str(output_path)
        except Exception as exc:  # noqa: BLE001
            log.error("Render attempt '%s' failed: %s", level, exc)
            errors.append(f"[{level}] {exc}")
        finally:
            tmp_path.unlink(missing_ok=True)
            shutil.rmtree(scratch, ignore_errors=True)

    raise RuntimeError("All render attempts failed:\n" + "\n".join(errors))
