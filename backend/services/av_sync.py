"""Song clock <-> video clock.

The song map lives on the clock of audio.wav. Without a master track, audio.wav *is* the
video's own soundtrack, so both clocks are the same. With an uploaded master (studio)
track, the offset between master and video is measured by cross-correlating onset
envelopes (drum hits / note starts line up even when the mix and crowd noise differ).

video_time = song_time + offset
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

import numpy as np

log = logging.getLogger("clipper.av_sync")

SR = 11_025
HOP = 256
MIN_PEAK_RATIO = 3.0  # correlation peak / median: below this the offset is not trusted


def _onsets(path: str):
    import librosa

    from services import audio_io

    y, _ = audio_io.load(path, sr=SR, mono=True)
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    env = env - env.mean()
    return env / (env.std() + 1e-9)


def _source_audio(job: Path) -> Path | None:
    out = job / "source_audio.wav"
    if out.is_file():
        return out
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(job / "source.mp4"),
           "-vn", "-ac", "1", "-ar", str(SR), str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        log.warning("Could not extract source audio for sync: %s", proc.stderr.strip())
        return None
    return out


def song_to_video_offset(job_dir: str, has_master: bool) -> float:
    """Seconds to add to a song time to get the matching video time (0.0 without master)."""
    if not has_master:
        return 0.0
    job = Path(job_dir)
    cache = job / "av_sync.json"
    if cache.is_file():
        try:
            return float(json.loads(cache.read_text())["offset"])
        except (ValueError, KeyError, TypeError):
            pass
    offset = 0.0
    try:
        src = _source_audio(job)
        if src is not None:
            video_env, song_env = _onsets(str(src)), _onsets(str(job / "audio.wav"))
            n = len(video_env) + len(song_env)
            size = 1 << (n - 1).bit_length()
            corr = np.fft.irfft(np.fft.rfft(video_env, size) * np.conj(np.fft.rfft(song_env, size)), size)
            corr = np.concatenate((corr[-(len(song_env) - 1):], corr[: len(video_env)]))
            peak = int(np.argmax(corr))
            ratio = float(corr[peak] / (np.median(np.abs(corr)) + 1e-9))
            lag = peak - (len(song_env) - 1)
            if ratio >= MIN_PEAK_RATIO:
                offset = lag * HOP / SR
            else:
                log.warning("Master/video sync not confident (peak ratio %.1f); assuming offset 0", ratio)
            cache.write_text(json.dumps({"offset": offset, "peak_ratio": ratio}))
    except Exception as exc:  # noqa: BLE001 - sync must never break the job
        log.warning("Master/video sync failed (%s); assuming offset 0", exc)
    return offset
