"""Proxy generation + WAV extraction. Owner: Dev 1."""

import json
import logging
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from schemas import VideoMeta

log = logging.getLogger(__name__)


def _parse_number(value: object) -> float | None:
    """Parse ffprobe numeric fields, which may be missing or reported as N/A."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _parse_frame_rate(value: object) -> float | None:
    """Parse ffprobe frame rates, commonly represented as a fraction."""
    if not isinstance(value, str):
        return _parse_number(value)

    try:
        if "/" in value:
            numerator, denominator = value.split("/", maxsplit=1)
            denominator_value = float(denominator)
            if denominator_value == 0:
                return None
            rate = float(numerator) / denominator_value
        else:
            rate = float(value)
    except ValueError:
        return None
    return rate if math.isfinite(rate) and rate > 0 else None


def _run_ffmpeg(args: list[str], operation: str, nice: int = 0) -> None:
    lower = (lambda: os.nice(nice)) if nice and hasattr(os, "nice") else None
    try:
        result = subprocess.run(args, capture_output=True, text=True, check=False, preexec_fn=lower)
    except OSError as exc:
        log.exception("Could not start FFmpeg for %s", operation)
        raise RuntimeError(f"Could not start FFmpeg for {operation}: {exc}") from exc

    if result.returncode != 0:
        stderr = result.stderr.strip()
        log.error("FFmpeg failed during %s (exit %s): %s", operation, result.returncode, stderr)
        raise RuntimeError(
            f"FFmpeg failed during {operation} (exit {result.returncode}): "
            f"{stderr or 'no stderr output'}"
        )


def _probe_video(source: Path) -> VideoMeta:
    args = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate,r_frame_rate,duration:format=duration",
        "-of",
        "json",
        str(source),
    ]
    try:
        result = subprocess.run(args, capture_output=True, text=True, check=False)
    except OSError as exc:
        log.exception("Could not start ffprobe for %s", source)
        raise RuntimeError(f"Could not start ffprobe: {exc}") from exc

    if result.returncode != 0:
        stderr = result.stderr.strip()
        log.error("ffprobe failed for %s (exit %s): %s", source, result.returncode, stderr)
        raise RuntimeError(
            f"ffprobe failed for {source} (exit {result.returncode}): "
            f"{stderr or 'no stderr output'}"
        )

    try:
        probe = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ffprobe returned invalid JSON for {source}") from exc

    streams = probe.get("streams", [])
    if not streams:
        raise RuntimeError(f"No video stream found in {source}")
    stream = streams[0]

    width = _parse_number(stream.get("width"))
    height = _parse_number(stream.get("height"))
    fps = _parse_frame_rate(stream.get("avg_frame_rate"))
    if fps is None:
        fps = _parse_frame_rate(stream.get("r_frame_rate"))

    duration = _parse_number(stream.get("duration"))
    if duration is None:
        duration = _parse_number(probe.get("format", {}).get("duration"))

    if (
        width is None
        or height is None
        or fps is None
        or duration is None
        or width <= 0
        or height <= 0
        or duration <= 0
    ):
        raise RuntimeError(f"ffprobe returned incomplete video metadata for {source}")

    return VideoMeta(
        width=int(width),
        height=int(height),
        fps=fps,
        duration=duration,
    )


def _paths(source_path: str, job_dir: str) -> tuple[Path, Path]:
    source = Path(source_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Source video does not exist: {source}")
    output_dir = Path(job_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    return source, output_dir


def extract_audio(source_path: str, job_dir: str, audio_path: str | None = None) -> Path:
    """{job_dir}/audio.wav (22.05 kHz mono) from the master audio or the video (~0.2 s: the
    audio stream is demuxed and decoded, the video is not touched)."""
    source, output_dir = _paths(source_path, job_dir)
    master_audio = Path(audio_path).expanduser().resolve() if audio_path else source
    if not master_audio.is_file():
        raise FileNotFoundError(f"Audio source does not exist: {master_audio}")
    wav_path = output_dir / "audio.wav"
    _run_ffmpeg(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(master_audio), "-map", "0:a:0", "-vn",
         "-ac", "1", "-ar", "22050", "-c:a", "pcm_s16le", str(wav_path)],
        "audio extraction")
    return wav_path


# The proxy runs next to the audio branch (the job's critical path): a lower CPU priority
# lets that branch go first. Priority, not thread count: x264's output changes with its
# thread count, and the proxy's frames must not change.
PROXY_NICE = 10


def make_proxy(source_path: str, job_dir: str) -> VideoMeta:
    """{job_dir}/proxy.mp4 (480p, 15 fps, libx264) for analysis; returns the source metadata.

    Software decode + libx264 on purpose: measured on a 1080p60 concert (171 s), VideoToolbox
    decode took 25 s and decode + VideoToolbox encode 42 s against 9.2 s in software, and the
    proxy feeds shot detection, so its frames must not change."""
    source, output_dir = _paths(source_path, job_dir)
    metadata = _probe_video(source)
    _run_ffmpeg(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source), "-map", "0:v:0",
         "-vf", "scale=-2:480", "-r", "15", "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
         "-pix_fmt", "yuv420p", str(output_dir / "proxy.mp4")],
        "proxy generation", nice=PROXY_NICE)
    return metadata


def create_proxies(source_path: str, job_dir: str, audio_path: str | None = None) -> VideoMeta:
    """Writes {job_dir}/proxy.mp4 and {job_dir}/audio.wav; returns source video metadata.
    The two are independent reads of the source: both FFmpeg processes run at the same time."""
    _paths(source_path, job_dir)
    with ThreadPoolExecutor(max_workers=2) as pool:
        proxy = pool.submit(make_proxy, source_path, job_dir)
        wav = pool.submit(extract_audio, source_path, job_dir, audio_path)
        wav.result()
        return proxy.result()
