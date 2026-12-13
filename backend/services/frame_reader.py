"""Read frames at many timestamps from one video in a single forward pass.

`cap.set(CAP_PROP_POS_MSEC, t); cap.read()` returns frame round(t * fps) (checked frame by
frame on the 15 fps proxy), but every call seeks back to a keyframe and decodes the GOP up
to the target again: hundreds of 0.25 s samples decode most of the video several times over.

Here the targets are sorted and read moving forward only: nearby targets are reached by
grabbing (decoding without converting) the frames in between; a far target (more than
MAX_GRAB frames ahead) uses the same seek as before. Each target gets the very frame the
old seek-and-read returned, so every metric computed from the frames is unchanged.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import cv2
import numpy as np

MAX_GRAB = 90  # ~6 s of the 15 fps proxy; decoding that many frames beats one GOP re-seek


def frame_index(t: float, fps: float) -> int:
    """The frame OpenCV's POS_MSEC seek lands on."""
    return int(t * fps + 0.5)


def read_frames(path: str, times: Iterable[float]) -> Iterator[tuple[int, np.ndarray | None]]:
    """Yield (position in `times`, frame) in increasing time order; frame None when the video
    has no frame there (past the end / unreadable). Targets on the same frame share it."""
    times = list(times)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        for i in range(len(times)):
            yield i, None
        return
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        order = sorted(range(len(times)), key=lambda i: times[i])
        if fps <= 0:  # unknown frame rate: plain seeks
            for i in order:
                cap.set(cv2.CAP_PROP_POS_MSEC, float(times[i]) * 1000.0)
                ok, frame = cap.read()
                yield i, frame if ok else None
            return
        pos = -1  # index of the frame `last` holds
        last: np.ndarray | None = None
        ended = False
        for i in order:
            target = frame_index(float(times[i]), fps)
            if target == pos and last is not None:
                yield i, last
                continue
            if ended:
                yield i, None
                continue
            if pos < 0 or target < pos or target - pos > MAX_GRAB:
                cap.set(cv2.CAP_PROP_POS_MSEC, float(times[i]) * 1000.0)
                ok, frame = cap.read()
            else:
                ok = True
                for _ in range(target - pos - 1):
                    if not cap.grab():
                        ok = False
                        break
                frame = None
                if ok:
                    ok, frame = cap.read()
            if not ok:
                if target > pos:
                    ended = True
                yield i, None
                continue
            pos, last = target, frame
            yield i, frame
    finally:
        cap.release()
