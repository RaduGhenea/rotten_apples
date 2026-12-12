"""FFmpeg 9:16 vertical renderer. Owner: Dev 4.

Renders a canonical Timeline into {job_dir}/output.mp4 (1080x1920, H.264 + AAC):
  - Input-seeking per-clip trim from source video + smart 9:16 crop on clip.crop_x
  - Audio slice from timeline.audio.start -> timeline.audio.end
  - Template 1 (pov_concert_cut): wrapped hook caption
  - Template 2 (kinetic_lyrics): word-by-word justified lyric blocks + colour grade
  - EU AI Act Art. 9.2: optional bottom-right "AI-Assisted Edit" badge + container metadata
  - All text is drawn by services/text_overlay.py (Pillow PNGs + `overlay`), so no
    drawtext/libass FFmpeg build is required
  - Atomic output swap (temp file + os.replace) and 3-level render fallback for live demos
"""

from __future__ import annotations

import logging
import os
import subprocess
import uuid
from pathlib import Path

from schemas import Clip, Timeline
from services.text_overlay import build_overlay_stream

log = logging.getLogger("clipper.renderer")

TARGET_WIDTH = 1080
TARGET_HEIGHT = 1920
TARGET_FPS = 30
AUDIO_FADE_IN_SEC = 0.12
AUDIO_FADE_OUT_SEC = 0.20


def _resolve_media_path(job_path: Path, filename: str, fallbacks: tuple[str, ...] = ()) -> Path:
    """Resolve a media path relative to job_dir with safe fallbacks."""
    candidate = Path(filename)
    if candidate.is_absolute() and candidate.is_file():
        return candidate
    in_job = job_path / filename
    if in_job.is_file():
        return in_job
    for fb in fallbacks:
        fb_path = job_path / fb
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
    """Return an uploaded master_audio.* file in job_path if present."""
    for p in sorted(job_path.glob("master_audio.*")):
        if p.is_file():
            return p
    return None


def _has_audio_stream(media_path: Path) -> bool:
    """Check via ffprobe whether media_path contains at least one audio stream."""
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


def _build_render_command(
    timeline: Timeline,
    clips: list[Clip],
    job_path: Path,
    out_path: Path,
    level: str,
    duration_cache: dict[Path, float | None],
) -> list[str]:
    """Build the FFmpeg command for one render attempt.

    Levels (tried in order by render_timeline):
      - "full":       smart crop on crop_x + hook/lyrics + visible AI badge + faded audio
      - "no_text":    smart crop + faded audio, no text overlays (badge kept as metadata)
      - "plain":      simplest centre fill-crop + raw audio, no overlays
      - "video_only": simplest centre fill-crop, silent (-an), last-resort safety net
    """
    def get_duration(p: Path) -> float | None:
        if p not in duration_cache:
            duration_cache[p] = _probe_duration(p)
        return duration_cache[p]

    # Clamp clips against real source duration so out-of-range timestamps never produce 0-frame inputs.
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
        # Last-resort guard: if every clip was out of bounds (e.g. mock fixture on a short clip),
        # take the opening slice of the first clip's source so the pipeline still produces a video.
        fallback_src = _resolve_media_path(job_path, clips[0].source_file, fallbacks=("source.mp4",))
        src_dur = get_duration(fallback_src) or 5.0
        log.warning("All clips out of source bounds; falling back to 0.0..%.2fs.", min(src_dur, 8.0))
        resolved_clips.append((clips[0], fallback_src, 0.0, max(0.5, min(src_dur, 8.0))))

    cmd: list[str] = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    filter_parts: list[str] = []
    concat_inputs: list[str] = []
    total_video_dur = 0.0

    for idx, (clip, clip_src, in_sec, duration) in enumerate(resolved_clips):
        total_video_dur += duration
        cmd.extend(["-ss", f"{in_sec:.4f}", "-t", f"{duration:.4f}", "-i", str(clip_src)])

        if level in ("plain", "video_only"):
            geom = (
                f"scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=increase,"
                f"crop={TARGET_WIDTH}:{TARGET_HEIGHT}"
            )
        else:
            crop_x = min(1.0, max(0.0, clip.crop_x))
            # Safe 9:16 crop for both landscape (iw/ih >= 9/16) and already-vertical sources.
            geom = (
                "crop="
                "w='min(iw,ih*9/16)':"
                "h='min(ih,iw*16/9)':"
                f"x='max(0,min(iw-min(iw,ih*9/16),iw*{crop_x:.4f}-min(iw,ih*9/16)/2))':"
                "y='(ih-min(ih,iw*16/9))/2',"
                f"scale={TARGET_WIDTH}:{TARGET_HEIGHT}:flags=lanczos"
            )
        filter_parts.append(
            f"[{idx}:v]{geom},fps={TARGET_FPS},setsar=1,format=yuv420p,setpts=PTS-STARTPTS[v{idx}]"
        )
        concat_inputs.append(f"[v{idx}]")

    if len(resolved_clips) == 1:
        current_v = "v0"
    else:
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={len(resolved_clips)}:v=1:a=0[vcat]")
        current_v = "vcat"

    next_input = len(resolved_clips)

    if level == "full" and timeline.template == "kinetic_lyrics":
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

    # Audio slice with short fade-in/out to prevent clicks at cut boundaries.
    audio_map: str | None = None
    audio_dur = max(0.0, timeline.audio.end - timeline.audio.start)
    if level != "video_only" and audio_dur > 0:
        master_audio = _find_master_audio(job_path)
        audio_src: Path | None = None
        if timeline.audio.source_file == "audio.wav" and master_audio is not None:
            # Prefer full-quality uploaded master track over Dev 1's 22kHz mono analysis WAV.
            audio_src = master_audio
        else:
            fallbacks = ((master_audio.name,) if master_audio else ()) + ("audio.wav", "source.mp4")
            try:
                audio_src = _resolve_media_path(job_path, timeline.audio.source_file, fallbacks=fallbacks)
            except FileNotFoundError:
                if level != "plain":
                    raise
                audio_src = None

        if audio_src is not None and _has_audio_stream(audio_src):
            audio_start = max(0.0, timeline.audio.start)
            audio_src_dur = get_duration(audio_src)
            if audio_src_dur is not None:
                if audio_start >= audio_src_dur - 0.1:
                    log.warning(
                        "audio.start=%.2fs exceeds audio duration %.2fs; clamping to 0.0s.",
                        audio_start, audio_src_dur,
                    )
                    audio_start = 0.0
                avail_audio = max(0.0, audio_src_dur - audio_start)
                slice_dur = min(audio_dur, total_video_dur, avail_audio)
            else:
                slice_dur = min(audio_dur, total_video_dur)

            if slice_dur >= 0.1:
                audio_input_idx = next_input
                cmd.extend(["-ss", f"{audio_start:.4f}", "-t", f"{slice_dur:.4f}", "-i", str(audio_src)])
                if level != "plain" and slice_dur > (AUDIO_FADE_IN_SEC + AUDIO_FADE_OUT_SEC + 0.1):
                    fade_out_start = max(0.0, slice_dur - AUDIO_FADE_OUT_SEC)
                    filter_parts.append(
                        f"[{audio_input_idx}:a:0]"
                        f"afade=t=in:st=0:d={AUDIO_FADE_IN_SEC:.3f},"
                        f"afade=t=out:st={fade_out_start:.3f}:d={AUDIO_FADE_OUT_SEC:.3f}[aout]"
                    )
                    audio_map = "[aout]"
                else:
                    audio_map = f"{audio_input_idx}:a:0"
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
            "-movflags", "+faststart", "-shortest",
        ]
    )
    if timeline.ai_disclosure_badge:
        # Container metadata is kept at every level, so the EU AI Act tag survives fallbacks.
        cmd.extend(
            [
                "-metadata", "comment=AI-Assisted Edit",
                "-metadata", "description=AI-Assisted Edit (HACKSTAGE 2026)",
            ]
        )
    cmd.append(str(out_path))
    return cmd


def _check_timeline_drift(clips: list[Clip]) -> None:
    """Warn if clip timeline_start/timeline_end has gaps, overlaps, or duration drift."""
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
    """Render {job_dir}/output.mp4 from a canonical Timeline and return its path.

    - Renders into a unique temp file, then os.replace()s it onto output.mp4, so readers
      only ever see the previous complete video or the new complete video.
    - On failure, retries with progressively simpler renders (see _build_render_command).
      Only raises if every level fails; the previous output.mp4 is left untouched.
    """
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
        tmp_path = job_path / f".output.{uuid.uuid4().hex[:8]}.tmp.mp4"
        try:
            cmd = _build_render_command(timeline, clips, job_path, tmp_path, level, duration_cache)
            log.info("Render attempt '%s': %d clips -> %s", level, len(clips), output_path)
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"ffmpeg exit {proc.returncode}: {proc.stderr.strip()}")
            if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
                raise RuntimeError("ffmpeg produced no output")
            os.replace(tmp_path, output_path)  # atomic on the same filesystem
            if level != "full":
                log.warning("Rendered with fallback level '%s' (earlier attempts failed).", level)
            return str(output_path)
        except Exception as exc:  # noqa: BLE001 - every failure should trigger the next fallback
            log.error("Render attempt '%s' failed: %s", level, exc)
            errors.append(f"[{level}] {exc}")
        finally:
            tmp_path.unlink(missing_ok=True)

    raise RuntimeError("All render attempts failed:\n" + "\n".join(errors))
