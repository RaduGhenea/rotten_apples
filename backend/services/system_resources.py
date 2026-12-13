"""What this machine can do: memory, the torch device, how many renders may run at once."""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
from pathlib import Path

log = logging.getLogger("clipper.resources")


def _windows_memory() -> tuple[float, float] | None:
    import ctypes

    class _Mem(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("total", "avail", "tp", "ap", "tv", "av", "ae")]

    m = _Mem()
    m.len = ctypes.sizeof(_Mem)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        return None
    return m.total / 1e9, m.avail / 1e9


def free_memory_gb() -> float | None:
    """Memory available to a new process, in GB (None if it can't be measured)."""
    try:
        if sys.platform == "darwin":
            out = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout
            page = int(re.search(r"page size of (\d+)", out).group(1))
            pages = re.findall(r"Pages (?:free|inactive|speculative|purgeable):\s+(\d+)", out)
            return sum(int(p) for p in pages) * page / 1e9
        if sys.platform.startswith("linux"):
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024 / 1e9
        if sys.platform == "win32":
            mem = _windows_memory()
            return mem[1] if mem else None
    except Exception:  # noqa: BLE001
        return None
    return None


def total_memory_gb() -> float | None:
    """Installed RAM in GB (None if it can't be measured)."""
    try:
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=True).stdout
            return int(out.strip()) / 1e9
        if sys.platform.startswith("linux"):
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024 / 1e9
        if sys.platform == "win32":
            mem = _windows_memory()
            return mem[0] if mem else None
    except Exception:  # noqa: BLE001
        return None
    return None


def render_workers(total_gb: float | None = None, cpus: int | None = None) -> int:
    """Clips rendered at the same time. A 4K source decoded by several FFmpeg inputs at once
    needs a few GB per render: 1 worker up to 16 GB of RAM (or few cores), 2 from 24 GB."""
    total_gb = total_memory_gb() if total_gb is None else total_gb
    cpus = (os.cpu_count() or 1) if cpus is None else cpus
    if total_gb is None or total_gb <= 16 or cpus < 4:
        return 1
    return 2 if total_gb >= 24 else 1


def torch_device() -> str:
    """Best torch device here: "cuda" (NVIDIA), else "mps" (Apple silicon), else "cpu"."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:  # noqa: BLE001 - broken CUDA runtime libraries, old torch, ...
        pass
    return "cpu"


def is_device_failure(exc: BaseException) -> bool:
    """An error worth retrying on the CPU (GPU out of memory, missing CUDA/MPS libraries or ops)."""
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(k in text for k in ("out of memory", "cuda", "cudnn", "cublas", "mps", "nvrtc", "hip", "device"))
