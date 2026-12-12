"""Native shot segmentation + local OpenCV quality filter. Owner: Dev 2.

Pipeline:
  1. **Native shot boundaries (PySceneDetect):** runs ``ContentDetector(threshold=27.0)`` locally
     on ``proxy.mp4`` (or directly on an input video with fast keyframe seeking if no proxy
     exists). Continuous takes are preserved intact — long shots are NEVER hard-sliced into 2s
     chunks, so downstream templates can filter ``duration >= 7.0`` for single-take POV cuts or
     slice 1.0-2.5s beat windows out of long takes for montages.
  2. **Multi-frame candidate sampling for long shots:**
       * Shots ``<= 4.0s`` sample the middle frame (50%) + an adjacent frame (``+0.2s``).
       * Shots ``> 4.0s`` sample 4 evenly spaced candidate frames internally (20/40/60/80%),
         each paired with its ``+0.2s`` neighbor, compute sharpness & motion per candidate, and
         select the sharpest/highest-energy non-black frame as the shot's primary keyframe.
     Frame reading uses hybrid fast seeking (``CAP_PROP_POS_FRAMES`` for large jumps, sequential
     ``grab()`` for nearby frames and ``+0.2s`` neighbors) so it stays fast even on raw videos.
  3. **Local OpenCV quality filter:** computes Laplacian variance (``sharpness``), mean absolute
     grayscale frame difference against ``+0.2s`` (``motion``), and luminance mean/contrast.
     Heavily blurred, black/transition, and unusable shots are dropped locally before any contact
     sheet or API call. A safe fallback guarantees at least the top N non-blank shots survive
     even on very dark / low-light concert footage.
  4. **Outputs:** surviving shots get sequential 0-based IDs (``s_000``, ``s_001``, ...) matching
     contact-sheet tile badges (``#00``, ``#01``, ...). Primary keyframes are saved to
     ``{job_dir}/keyframes/{shot_id}.jpg`` with ``keyframe_path`` stored relative to ``job_dir``.
     Normalised ``sharpness`` and ``motion`` in ``[0, 1]`` match ``schemas.RawShot``.

Libraries used (AI Disclosure, EU AI Act Art. 5.2): PySceneDetect (BSD-3), OpenCV
(``opencv-python-headless``, Apache-2.0), NumPy (BSD-3). No AI model or video upload is used here.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import cv2
import numpy as np

from schemas import RawShot

log = logging.getLogger(__name__)

SCENE_THRESHOLD = 27.0
LONG_SHOT_SEC = 4.0  # shots longer than this sample multiple candidate frames internally
LONG_SHOT_SAMPLES = 4  # evenly spaced candidate frames inside long shots
MIN_SHOT_SEC = 0.5  # micro-flashes shorter than this are dropped
MOTION_GAP_SEC = 0.2  # adjacent frame offset for motion_score
ANALYSIS_WIDTH = 320  # downscale width for fast Laplacian + frame-diff computation
MAX_KEYFRAME_WIDTH = 1280  # cap saved keyframe width (leaves 480p proxies untouched, avoids huge 4K JPEGs)
KEYFRAME_JPEG_QUALITY = 90
SEEK_JUMP_FRAMES = 45  # use fast keyframe seek when next frame is further than this

# Local garbage-frame thresholds (computed on ANALYSIS_WIDTH grayscale frames)
MIN_LUMA_MEAN = 12.0  # drop near-black / fade-to-black frames
MIN_LUMA_STD = 8.0  # drop solid-color / blank transition frames
MIN_SHARPNESS_VAR = 15.0  # drop heavily blurred frames (raw Laplacian variance)
MIN_FALLBACK_SHOTS = 8  # safe minimum survivors on dim/low-light concert footage


# --- video properties & scene detection ---------------------------------------


def _video_props(video_path: str) -> tuple[float, int, float, int, int]:
    """Return ``(fps, frame_count, duration_sec, width, height)`` from container header."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    if fps <= 0 or not math.isfinite(fps):
        fps = 15.0
    duration = frames / fps if frames > 0 else 0.0
    return fps, frames, duration, width, height


def detect_scenes(video_path: str, duration: float, fps: float = 15.0) -> list[tuple[float, float]]:
    """Run PySceneDetect ``ContentDetector`` locally and preserve native shot boundaries.

    Does NOT hard-slice long shots. Filters out micro-flashes shorter than ``MIN_SHOT_SEC``.
    Falls back to a single full-length scene if detection fails.
    """
    try:
        from scenedetect import ContentDetector, SceneManager, open_video

        video = open_video(video_path, backend="opencv")
        manager = SceneManager()
        manager.auto_downscale = True
        manager.add_detector(ContentDetector(threshold=SCENE_THRESHOLD))
        # On high-fps raw videos (e.g. 50-60fps), skipping every other frame doubles speed
        # with negligible effect on scene-cut timestamps.
        frame_skip = 1 if fps >= 45.0 else 0
        manager.detect_scenes(video, frame_skip=frame_skip, show_progress=False)
        scenes = manager.get_scene_list(start_in_scene=True)
        result = [
            (round(s.get_seconds(), 3), round(e.get_seconds(), 3))
            for s, e in scenes
            if (e.get_seconds() - s.get_seconds()) >= MIN_SHOT_SEC
        ]
        if result:
            return result
    except Exception:  # deterministic fallback, never crash the demo
        log.exception("PySceneDetect failed on %s; using a single full-length scene", video_path)
    return [(0.0, round(duration, 3))] if duration >= MIN_SHOT_SEC else []


# --- frame metrics & hybrid seeking reader ------------------------------------


def _gray_small(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    if w > ANALYSIS_WIDTH:
        frame = cv2.resize(
            frame, (ANALYSIS_WIDTH, max(1, round(h * ANALYSIS_WIDTH / w))), interpolation=cv2.INTER_AREA
        )
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _frame_metrics(frame: np.ndarray, next_frame: np.ndarray | None) -> tuple[float, float, float, float]:
    """Return ``(sharpness_var, motion_diff, mean_luma, std_luma)`` for a candidate frame."""
    gray = _gray_small(frame)
    sharpness_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_luma = float(gray.mean())
    std_luma = float(gray.std())
    if next_frame is not None:
        motion_diff = float(np.mean(cv2.absdiff(gray, _gray_small(next_frame)))) / 255.0
    else:
        motion_diff = 0.0
    return sharpness_var, motion_diff, mean_luma, std_luma


def _read_candidate_pairs(
    video_path: str, pairs: list[tuple[int, int]]
) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray | None]]:
    """Read ``(anchor, anchor + gap)`` frame pairs using hybrid fast seeking + sequential grabs.

    Avoids loading the full video into RAM and stays fast on both 480p proxies and raw 1080p/4K
    inputs by seeking across large gaps while grabbing sequentially across small gaps.
    """
    unique_pairs = sorted(set(pairs))
    out: dict[tuple[int, int], tuple[np.ndarray, np.ndarray | None]] = {}
    if not unique_pairs:
        return out

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return out

    cur_pos = 0
    try:
        for a, b in unique_pairs:
            # Position reader at frame `a`
            if a < cur_pos or (a - cur_pos) > SEEK_JUMP_FRAMES:
                cap.set(cv2.CAP_PROP_POS_FRAMES, a)
                cur_pos = a
            else:
                while cur_pos < a:
                    if not cap.grab():
                        break
                    cur_pos += 1

            ok_a, fa = cap.read()
            if not ok_a or fa is None:
                continue
            cur_pos += 1

            fb: np.ndarray | None = None
            if b > a:
                steps = b - a
                # We already advanced 1 frame by reading `fa`; grab `steps - 1` frames then read `fb`.
                ok_skip = True
                for _ in range(steps - 1):
                    if not cap.grab():
                        ok_skip = False
                        break
                    cur_pos += 1
                if ok_skip:
                    ok_b, frame_b = cap.read()
                    if ok_b and frame_b is not None:
                        fb = frame_b
                        cur_pos += 1
            out[(a, b)] = (fa, fb)
    finally:
        cap.release()
    return out


def _p95_normalise(values: list[float]) -> list[float]:
    if not values:
        return []
    ref = float(np.percentile(values, 95))
    if ref <= 1e-9:
        return [0.0 for _ in values]
    return [round(min(1.0, max(0.0, v / ref)), 4) for v in values]


def _is_black_or_blank(mean_luma: float, std_luma: float) -> bool:
    return mean_luma < MIN_LUMA_MEAN or std_luma < MIN_LUMA_STD


def _is_garbage(sharpness_var: float, mean_luma: float, std_luma: float) -> bool:
    return _is_black_or_blank(mean_luma, std_luma) or sharpness_var < MIN_SHARPNESS_VAR


# --- public API ---------------------------------------------------------------


def segment_video(proxy_path: str, job_dir: str) -> list[RawShot]:
    """Detect native shot boundaries, pick optimal keyframes, and drop garbage shots locally.

    Preserves full native shot durations (no 2s hard-slicing). For shots ``> 4.0s``, samples
    4 evenly spaced candidate frames internally and selects the sharpest/highest-energy frame.
    Returns surviving ``RawShot`` objects in chronological order with 0-based IDs (``s_000``...)
    and keyframes written to ``{job_dir}/keyframes/{shot_id}.jpg``.
    """
    fps, frame_count, duration, _w, _h = _video_props(proxy_path)
    scenes = detect_scenes(proxy_path, duration, fps=fps)
    if not scenes:
        log.warning("No usable shots found in %s", proxy_path)
        return []

    max_idx = max(frame_count - 1, 0) if frame_count > 0 else None
    gap = max(1, round(fps * MOTION_GAP_SEC))

    def clamp(i: int) -> int:
        i = max(0, i)
        return min(i, max_idx) if max_idx is not None else i

    # Build candidate frame pairs per native scene
    shot_plans: list[dict] = []
    all_pairs: list[tuple[int, int]] = []
    for start, end in scenes:
        shot_dur = end - start
        s_idx = clamp(int(round(start * fps)))
        e_idx = max(s_idx, clamp(int(round(end * fps)) - 1))

        if shot_dur > LONG_SHOT_SEC:
            fracs = [(k + 1) / (LONG_SHOT_SAMPLES + 1) for k in range(LONG_SHOT_SAMPLES)]
        else:
            fracs = [0.5]

        cand_pairs: list[tuple[int, int]] = []
        for frac in fracs:
            a = clamp(s_idx + int((e_idx - s_idx) * frac))
            b = clamp(min(a + gap, e_idx)) if e_idx > a else a
            cand_pairs.append((a, b))
        shot_plans.append({"start": start, "end": end, "pairs": cand_pairs})
        all_pairs.extend(cand_pairs)

    decoded = _read_candidate_pairs(proxy_path, all_pairs)

    # Evaluate every candidate frame across all shots so per-video normalization is scale-invariant
    evaluated_shots: list[list[dict]] = []
    all_log_sharp: list[float] = []
    all_motion: list[float] = []

    for plan in shot_plans:
        cands: list[dict] = []
        for pair in plan["pairs"]:
            got = decoded.get(pair)
            if got is None:
                continue
            fa, fb = got
            sharp_var, motion_diff, mean_luma, std_luma = _frame_metrics(fa, fb)
            cands.append(
                {
                    "frame": fa,
                    "sharp_var": sharp_var,
                    "log_sharp": math.log1p(sharp_var),
                    "motion_diff": motion_diff,
                    "mean_luma": mean_luma,
                    "std_luma": std_luma,
                }
            )
            all_log_sharp.append(math.log1p(sharp_var))
            all_motion.append(motion_diff)
        evaluated_shots.append(cands)

    sharp_ref = float(np.percentile(all_log_sharp, 95)) if all_log_sharp else 0.0
    motion_ref = float(np.percentile(all_motion, 95)) if all_motion else 0.0

    def norm(val: float, ref: float) -> float:
        return round(min(1.0, max(0.0, val / ref)), 4) if ref > 1e-9 else 0.0

    # Pick the single best candidate frame as each shot's primary keyframe
    picked: list[dict] = []
    for plan, cands in zip(shot_plans, evaluated_shots):
        if not cands:
            continue
        for c in cands:
            c["sharp_norm"] = norm(c["log_sharp"], sharp_ref)
            c["motion_norm"] = norm(c["motion_diff"], motion_ref)
            c["quality"] = 0.60 * c["sharp_norm"] + 0.40 * c["motion_norm"]
            c["black"] = _is_black_or_blank(c["mean_luma"], c["std_luma"])
            c["garbage"] = _is_garbage(c["sharp_var"], c["mean_luma"], c["std_luma"])

        # Prefer non-black candidates, then highest sharpness + energy score
        best = max(cands, key=lambda c: (not c["black"], c["quality"], c["sharp_var"]))
        picked.append(
            {
                "start": plan["start"],
                "end": plan["end"],
                "frame": best["frame"],
                "sharp_norm": best["sharp_norm"],
                "motion_norm": best["motion_norm"],
                "quality": best["quality"],
                "black": best["black"],
                "garbage": best["garbage"],
            }
        )

    if not picked:
        return []

    # Re-normalise shot-level sharpness & motion across the selected primary keyframes
    # so RawShot.sharpness / RawShot.motion span [0, 1] cleanly.
    clean_indices = [i for i, p in enumerate(picked) if not p["garbage"]]

    # Safe fallback for low-light concert footage: guarantee a minimum number of survivors
    # without rescuing garbage frames when >= 50% of shots are already clean.
    fallback_floor = min(len(picked), MIN_FALLBACK_SHOTS, max(1, math.ceil(len(picked) * 0.5)))
    if len(clean_indices) < fallback_floor:
        remaining = [i for i in range(len(picked)) if i not in set(clean_indices)]
        # Prefer non-black soft shots before completely black shots
        remaining.sort(key=lambda i: (not picked[i]["black"], picked[i]["quality"]), reverse=True)
        need = fallback_floor - len(clean_indices)
        survivor_indices = sorted(clean_indices + remaining[:need])
        log.info(
            "Low-light fallback kept %d/%d shots (clean=%d, rescued=%d)",
            len(survivor_indices), len(picked), len(clean_indices), min(need, len(remaining)),
        )
    else:
        survivor_indices = sorted(clean_indices)

    kf_dir = Path(job_dir) / "keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)

    shots: list[RawShot] = []
    for out_idx, src_idx in enumerate(survivor_indices):
        item = picked[src_idx]
        shot_id = f"s_{out_idx:03d}"
        rel = f"keyframes/{shot_id}.jpg"
        kf = item["frame"]
        if kf.shape[1] > MAX_KEYFRAME_WIDTH:
            new_h = max(1, round(kf.shape[0] * MAX_KEYFRAME_WIDTH / kf.shape[1]))
            kf = cv2.resize(kf, (MAX_KEYFRAME_WIDTH, new_h), interpolation=cv2.INTER_AREA)
        cv2.imwrite(
            str(Path(job_dir) / rel),
            kf,
            [cv2.IMWRITE_JPEG_QUALITY, KEYFRAME_JPEG_QUALITY],
        )
        shots.append(
            RawShot(
                shot_id=shot_id,
                start=round(item["start"], 3),
                end=round(item["end"], 3),
                sharpness=item["sharp_norm"],
                motion=item["motion_norm"],
                keyframe_path=rel,
            )
        )

    long_count = sum(1 for s in shots if (s.end - s.start) >= 7.0)
    log.info(
        "segment_video: %d native shots -> %d survivors (%d long >= 7s) from %s",
        len(picked), len(shots), long_count, proxy_path,
    )
    return shots
