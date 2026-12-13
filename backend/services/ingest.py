"""Proxy generation + WAV extraction. Owner: Dev 1."""

import json
import logging
import math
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


def _run_ffmpeg(args: list[str], operation: str) -> None:
    try:
        result = subprocess.run(args, capture_output=True, text=True, check=False)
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


def create_proxies(source_path: str, job_dir: str, audio_path: str | None = None) -> VideoMeta:
    """Writes {job_dir}/proxy.mp4 and {job_dir}/audio.wav; returns source video metadata."""
    source = Path(source_path).expanduser().resolve()
    output_dir = Path(job_dir).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Source video does not exist: {source}")

    master_audio = Path(audio_path).expanduser().resolve() if audio_path else source
    if not master_audio.is_file():
        raise FileNotFoundError(f"Audio source does not exist: {master_audio}")

    output_dir.mkdir(parents=True, exist_ok=True)
    proxy_path = output_dir / "proxy.mp4"
    wav_path = output_dir / "audio.wav"

    metadata = _probe_video(source)

    # The proxy (video) and audio.wav (audio) are independent reads of the source: both
    # FFmpeg processes run at the same time.
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [
            pool.submit(
                _run_ffmpeg,
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(source),
                    "-map",
                    "0:v:0",
                    "-vf",
                    "scale=-2:480",
                    "-r",
                    "15",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-crf",
                    "28",
                    "-pix_fmt",
                    "yuv420p",
                    str(proxy_path),
                ],
                "proxy generation"),
            pool.submit(
                _run_ffmpeg,
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(master_audio),
                    "-map",
                    "0:a:0",
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "22050",
                    "-c:a",
                    "pcm_s16le",
                    str(wav_path),
                ],
                "audio extraction"),
        ]
        for job in jobs:
            job.result()

    return metadata
