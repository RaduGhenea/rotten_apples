"""Face-centred 9:16 crops: Clip.crop_x from the artist's face in the clip's own window.

The contact-sheet X from Gemini (gemini_ranker) is one keyframe per shot, and on a 4x4 sheet
it is sometimes answered in sheet coordinates (a centred face in column 3 comes back as 0.82).
For every close / three-quarter clip of the artist this module looks at the trimmed window
[in_sec, out_sec] itself on proxy.mp4 (frames at 15 %, 50 %, 85 %):

  1. YuNet face detection (OpenCV FaceDetectorYN, a 230 KB ONNX model, ~2-4 ms per 480p
     frame). Faces smaller than MIN_FACE_H of the frame (the crowd) are ignored.
  2. One performer, never the gap between two: the primary face is the largest one; in the
     next frames the face nearest to the previous pick among the large ones (>= 60 % of the
     largest area), so a pan doesn't flip between two singers.
  3. crop_x = median of the per-frame picks (a pan inside a long shot stays centred).
  4. No face in any frame (head down, mic over the face): a second pass with a lower
     detection threshold; then, for close shots only, the centre of the spectral-residual
     saliency map of the upper frame (head / upper body); else the clip keeps its crop_x.

Wide shots keep their crop (faces are tiny and the crowd's faces would win).
"""

from __future__ import annotations

import logging
import os
import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from schemas import Timeline
from services import frame_reader

log = logging.getLogger("clipper.face_center")

MODEL_NAME = "face_detection_yunet_2023mar.onnx"
MODEL_URL = f"https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/{MODEL_NAME}"
MODEL_PATH = Path(os.getenv("FACE_MODEL_PATH", Path.home() / ".cache/afterglow-models" / MODEL_NAME))
SAMPLE_FRACS = (0.15, 0.5, 0.85)
SCORE, SCORE_LOW = 0.6, 0.4
MIN_FACE_H = 0.06  # of the frame height
NEAR_AREA = 0.6
SIZES = ("close", "three_quarter")

_LOCK = threading.Lock()  # one FaceDetectorYN, not thread-safe
_DETECTOR = None
_UNAVAILABLE = False


def _detector():
    """The YuNet detector (downloaded once to MODEL_PATH), or None when it can't be had."""
    global _DETECTOR, _UNAVAILABLE
    if _DETECTOR is not None or _UNAVAILABLE:
        return _DETECTOR
    if not hasattr(cv2, "FaceDetectorYN"):
        _UNAVAILABLE = True
        log.warning("OpenCV has no FaceDetectorYN; crops keep the shot's subject position")
        return None
    if not MODEL_PATH.is_file():
        try:
            MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            tmp = MODEL_PATH.with_suffix(".part")
            urllib.request.urlretrieve(MODEL_URL, tmp)  # noqa: S310 - fixed https URL
            tmp.replace(MODEL_PATH)
        except OSError as exc:
            _UNAVAILABLE = True
            log.warning("Face model download failed (%s); crops keep the shot's subject position", exc)
            return None
    try:
        _DETECTOR = cv2.FaceDetectorYN.create(str(MODEL_PATH), "", (320, 320), SCORE_LOW, 0.3, 50)
    except cv2.error as exc:
        _UNAVAILABLE = True
        log.warning("Face model could not be loaded (%s)", exc)
    return _DETECTOR


def faces(frame: np.ndarray, min_score: float = SCORE) -> list[tuple[float, float, float]]:
    """(centre x 0..1, area px, score) of every performer-sized face in a BGR frame."""
    det = _detector()
    if det is None:
        return []
    h, w = frame.shape[:2]
    with _LOCK:
        det.setInputSize((w, h))
        _, found = det.detect(frame)
    out = []
    for f in found if found is not None else []:
        x, bw, bh, score = float(f[0]), float(f[2]), float(f[3]), float(f[-1])
        if score >= min_score and bh >= MIN_FACE_H * h:
            out.append(((x + bw / 2) / w, bw * bh, score))
    return out


def pick_primary(found: list[tuple[float, float, float]], prev_x: float | None) -> float | None:
    """The one performer to centre on: the largest face, or (after a first pick) the large
    face nearest the previous pick. Never an average of two faces."""
    if not found:
        return None
    biggest = max(a for _, a, _ in found)
    large = [f for f in found if f[1] >= NEAR_AREA * biggest]
    if prev_x is None:
        return max(large, key=lambda f: (f[1], f[2]))[0]
    return min(large, key=lambda f: abs(f[0] - prev_x))[0]


def saliency_x(frame: np.ndarray) -> float | None:
    """Horizontal centre of the most salient region of the upper 70 % of the frame (spectral
    residual saliency, Hou & Zhang 2007): the head / upper body when no face is detectable."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    small = cv2.resize(gray[: int(h * 0.7)], (64, max(8, round(64 * 0.7 * h / w))))
    spec = np.fft.fft2(small)
    log_amp = np.log(np.abs(spec) + 1e-6)
    residual = log_amp - cv2.blur(log_amp, (3, 3))
    sal = np.abs(np.fft.ifft2(np.exp(residual + 1j * np.angle(spec)))) ** 2
    sal = cv2.GaussianBlur(sal.astype(np.float32), (0, 0), 2.5)
    top = sal >= np.percentile(sal, 95)
    if not top.any():
        return None
    cols = np.nonzero(top)[1]
    return float(np.median(cols) + 0.5) / sal.shape[1]


def window_center(frames: list[np.ndarray], size: str) -> tuple[float | None, str]:
    """crop_x for one clip from its sampled frames: (x, method) or (None, "none")."""
    for min_score, method in ((SCORE, "face"), (SCORE_LOW, "face_low")):
        picks, prev = [], None
        for fr in frames:
            x = pick_primary(faces(fr, min_score), prev)
            if x is not None:
                picks.append(x)
                prev = x
        if picks:
            return float(np.median(picks)), method
    if size == "close":
        xs = [x for x in (saliency_x(fr) for fr in frames) if x is not None]
        if xs:
            return float(np.median(xs)), "saliency"
    return None, "none"


def center_timeline(timeline: Timeline, proxy: str | Path, footage: dict) -> Timeline:
    """The timeline with crop_x of every close / three-quarter artist clip taken from the
    performer's face in that clip's window (others unchanged)."""
    if _detector() is None or not Path(proxy).is_file():
        return timeline
    todo = []
    for k, clip in enumerate(timeline.clips):
        info = footage.get(clip.shot_id)
        if info is not None and info.shot_size in SIZES and info.artist_visible and clip.out_sec > clip.in_sec:
            todo.append(k)
    if not todo:
        return timeline
    times = [(k, timeline.clips[k].in_sec + f * (timeline.clips[k].out_sec - timeline.clips[k].in_sec))
             for k in todo for f in SAMPLE_FRACS]
    frames: dict[int, list[np.ndarray]] = {k: [] for k in todo}
    for i, frame in frame_reader.read_frames(str(proxy), [t for _, t in times]):
        if frame is not None:
            frames[times[i][0]].append(frame)
    clips = list(timeline.clips)
    methods: dict[str, int] = {}
    for k in todo:
        x, method = window_center(frames[k], footage[clips[k].shot_id].shot_size)
        methods[method] = methods.get(method, 0) + 1
        if x is not None:
            clips[k] = clips[k].model_copy(update={"crop_x": round(min(1.0, max(0.0, x)), 3)})
    log.info("Face-centred crops for %d clips (%s)", len(todo), ", ".join(f"{m}: {n}" for m, n in methods.items()))
    return timeline.model_copy(update={"clips": clips})
