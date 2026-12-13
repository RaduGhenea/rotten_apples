"""Pick the best moment inside each shot. Owner: Dev 3.

Problem it fixes: Dev 2 keeps long handheld takes whole (up to ~8 s) and Gemini tags their
*sharpest* keyframe, but the director used to cut the *middle* of the shot, which can be a
dark, blurred or whip-panning moment seconds away from what Gemini saw.

Here every candidate shot is sampled on the 480p proxy (cheap) at SAMPLE_FPS; each sample
gets a quality score from brightness, sharpness and motion, and the director takes the best
window of the cut's length (then the next-best non-overlapping one when the shot is reused).
Results are cached in {job_dir}/shot_quality.json so re-edits don't re-read the video.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from schemas import Shot
from services import frame_reader

log = logging.getLogger("clipper.moment_picker")

SAMPLE_FPS = 4.0
ANALYSIS_WIDTH = 320
DARK_LUMA = 28.0  # mean luma (0-255) below this reads as "black" on a phone
WINDOW_STEP = 0.25


@dataclass
class Sample:
    t: float
    luma: float
    score: float


def _frame_score(gray: np.ndarray, prev: np.ndarray | None) -> tuple[float, float]:
    luma = float(gray.mean())
    brightness = min(1.0, max(0.0, (luma - 20.0) / 40.0))  # 20 -> 0, 60+ -> 1
    if luma > 235:
        brightness *= 0.5  # blown-out flash frames
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sharpness = sharp / (sharp + 150.0)
    motion_ok = 1.0
    if prev is not None:
        diff = float(cv2.absdiff(gray, prev).mean())
        motion_ok = min(1.0, max(0.3, 1.0 - (diff - 25.0) / 40.0))  # whip pans / smears
    return luma, brightness * (0.4 + 0.6 * sharpness) * motion_ok


def sample_shots(proxy_path: Path, shots: list[Shot]) -> dict[str, list[Sample]]:
    """Quality samples every 1/SAMPLE_FPS s inside every shot, read in one forward pass over
    the proxy (services/frame_reader.py: same frames as seeking to each sample)."""
    cap = cv2.VideoCapture(str(proxy_path))
    opened = cap.isOpened()
    cap.release()
    if not opened:
        log.warning("Cannot open %s; moment picking disabled", proxy_path)
        return {}
    ordered = sorted(shots, key=lambda s: s.start)
    targets: list[tuple[int, float]] = []  # (shot position, sample time)
    for k, shot in enumerate(ordered):
        targets += [(k, float(t)) for t in np.arange(shot.start, shot.end, 1.0 / SAMPLE_FPS)]
    samples: list[list[Sample]] = [[] for _ in ordered]
    prev: list[np.ndarray | None] = [None] * len(ordered)
    stopped = [False] * len(ordered)
    # frames arrive in time order, so every shot sees its samples in order (streamed: the
    # frames are never all held in memory)
    for i, frame in frame_reader.read_frames(str(proxy_path), [t for _, t in targets]):
        k, t = targets[i]
        if stopped[k]:
            continue
        if frame is None:  # end of the video: the shot's samples stop here
            stopped[k] = True
            continue
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (ANALYSIS_WIDTH, max(1, round(h * ANALYSIS_WIDTH / w))))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        luma, score = _frame_score(gray, prev[k])
        samples[k].append(Sample(round(t, 3), round(luma, 1), round(score, 4)))
        prev[k] = gray
    out = {shot.shot_id: samples[k] for k, shot in enumerate(ordered)}
    return out


def load_or_sample(job_dir: str | None, shots: list[Shot]) -> dict[str, list[Sample]]:
    """Cached per job; only samples shots that aren't in the cache yet."""
    if not job_dir:
        return {}
    job = Path(job_dir)
    proxy = job / "proxy.mp4"
    cache_path = job / "shot_quality.json"
    cache: dict[str, list[Sample]] = {}
    if cache_path.is_file():
        try:
            raw = json.loads(cache_path.read_text())
            cache = {k: [Sample(**s) for s in v] for k, v in raw.items()}
        except (OSError, ValueError, TypeError):
            cache = {}
    missing = [s for s in shots if s.shot_id not in cache]
    if missing and proxy.is_file():
        cache.update(sample_shots(proxy, missing))
        tmp = cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({k: [s.__dict__ for s in v] for k, v in cache.items()}))
        tmp.replace(cache_path)
    return cache


def has_clean_window(shot: Shot, samples: list[Sample], length: float) -> bool:
    """True if some window of `length` inside the shot has no near-black frame.

    Shots without quality data count as clean (we can't judge them)."""
    if not samples:
        return True
    starts = np.arange(shot.start, max(shot.start, shot.end - length) + 1e-6, WINDOW_STEP)
    for st in starts:
        inside = [s.luma for s in samples if st <= s.t < st + length]
        if inside and min(inside) >= DARK_LUMA:
            return True
    return False


def ranked_windows(shot: Shot, samples: list[Sample], length: float) -> list[float]:
    """Window start times inside the shot, best first, mutually non-overlapping.

    Empty when there is no quality data or the shot is shorter than `length`."""
    if not samples or shot.end - shot.start < length:
        return []
    starts = np.arange(shot.start, shot.end - length + 1e-6, WINDOW_STEP)
    scored = []
    for st in starts:
        inside = [s for s in samples if st <= s.t < st + length]
        if not inside:
            continue
        score = float(np.mean([s.score for s in inside]))
        if min(s.luma for s in inside) < DARK_LUMA:
            score *= 0.2  # a black frame inside the cut is very visible
        scored.append((score, float(st)))
    scored.sort(reverse=True)
    chosen: list[float] = []
    for _, st in scored:
        if all(abs(st - c) >= length for c in chosen):
            chosen.append(round(st, 3))
    return chosen
