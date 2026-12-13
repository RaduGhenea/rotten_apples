"""audio.wav decoded once per job, shared by audio_analyzer, song_map (+ Demucs) and av_sync.

`load(path, sr, mono)` returns exactly what `librosa.load(path, sr=sr, mono=mono)` returns
(same decoder, same to_mono, same soxr_hq resampler), but the file is decoded once and each
(rate, channels) version is kept, so later stages don't decode or resample it again.
Entries are keyed by path + modification time, so a rewritten file is decoded again.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np

MAX_ENTRIES = 6  # a 4-minute song at 44.1 kHz stereo float32 is ~85 MB; few jobs run at once

_CACHE: OrderedDict[tuple, tuple[np.ndarray, int]] = OrderedDict()
_LOCK = threading.Lock()


def _key(path: Path, sr: int | None, mono: bool) -> tuple:
    st = path.stat()
    return (str(path.resolve()), st.st_mtime_ns, st.st_size, sr, mono)


def _get(key: tuple) -> tuple[np.ndarray, int] | None:
    with _LOCK:
        hit = _CACHE.get(key)
        if hit is not None:
            _CACHE.move_to_end(key)
        return hit


def _put(key: tuple, value: tuple[np.ndarray, int]) -> None:
    value[0].flags.writeable = False  # shared between callers: nobody may modify it in place
    with _LOCK:
        _CACHE[key] = value
        _CACHE.move_to_end(key)
        while len(_CACHE) > MAX_ENTRIES:
            _CACHE.popitem(last=False)


def load(path: str | Path, sr: int | None, mono: bool = True) -> tuple[np.ndarray, int]:
    """Like librosa.load(path, sr=sr, mono=mono) (read-only array), decoded once per file."""
    import librosa

    path = Path(path)
    key = _key(path, sr, mono)
    hit = _get(key)
    if hit is not None:
        return hit
    native_key = _key(path, None, False)
    native = _get(native_key)
    if native is None:
        y, sr_native = librosa.load(str(path), sr=None, mono=False)
        native = (y, sr_native)
        _put(native_key, native)
    y, sr_native = native
    if mono:
        y = librosa.to_mono(y)
    if sr is not None and sr != sr_native:
        y = librosa.resample(y, orig_sr=sr_native, target_sr=sr, res_type="soxr_hq")
    else:
        sr = sr_native
    if y is native[0]:
        return native
    out = (y, sr)
    _put(key, out)
    return out


def clear() -> None:
    with _LOCK:
        _CACHE.clear()
