"""Proxy generation + WAV extraction. Owner: Dev 1.

TODO(Dev 1):
  - proxy.mp4: ffmpeg -vf scale=-2:480 -r 15 -preset ultrafast -crf 28
  - audio.wav: -ac 1 -ar 22050 (from the master audio track if one was uploaded)
  - metadata via ffprobe
  - subprocess.run with list[str] args, never shell=True; log stderr on failure; always -y
"""

from pathlib import Path

from schemas import VideoMeta


def create_proxies(source_path: str, job_dir: str, audio_path: str | None = None) -> VideoMeta:
    """Writes {job_dir}/proxy.mp4 and {job_dir}/audio.wav; returns source video metadata."""
    _ = (Path(source_path), Path(job_dir), audio_path)
    # STUB: replace with the real ffmpeg/ffprobe implementation.
    return VideoMeta(width=1920, height=1080, fps=30.0, duration=184.5)
