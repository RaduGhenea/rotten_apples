"""Per-stage wall-clock timings of a job, logged and kept in {job_dir}/timings.json.

    with timing.stage(job_dir, "song_map"):
        ...

A stage that runs more than once (e.g. "render" per clip) adds up. timings.json holds
{"stages": {name: seconds}, "total": sum of the stages, "wall": seconds}; stages on parallel
branches overlap, so "wall" (job start to end, set_wall) is the real duration.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from contextlib import contextmanager
from pathlib import Path

log = logging.getLogger("clipper.timing")

STAGES = ("ingest", "proxy", "audio", "vision", "quality", "song_map", "footage_map", "planner", "render")
_LOCK = threading.Lock()


def _read(job_dir: str | Path) -> dict:
    try:
        return json.loads((Path(job_dir) / "timings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def load(job_dir: str | Path) -> dict[str, float]:
    try:
        return dict(_read(job_dir).get("stages") or {})
    except (TypeError, ValueError):
        return {}


def wall(job_dir: str | Path) -> float | None:
    return _read(job_dir).get("wall")


def _write(job_dir: str | Path, stages: dict[str, float], wall_s: float | None) -> None:
    path = Path(job_dir) / "timings.json"
    body = {"stages": stages, "total": round(sum(stages.values()), 3)}
    if wall_s is not None:
        body["wall"] = round(wall_s, 3)
    tmp = path.with_name(f".timings.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(body, indent=1), encoding="utf-8")
    tmp.replace(path)


def set_wall(job_dir: str | Path, seconds: float) -> None:
    """The job's wall-clock duration (stages on parallel branches overlap)."""
    with _LOCK:
        _write(job_dir, load(job_dir), seconds)


def add(job_dir: str | Path | None, name: str, seconds: float) -> None:
    log.info("Stage %-12s %7.2f s", name, seconds)
    if not job_dir:
        return
    with _LOCK:
        stages = load(job_dir)
        stages[name] = round(stages.get(name, 0.0) + seconds, 3)
        _write(job_dir, stages, wall(job_dir))


def reset(job_dir: str | Path) -> None:
    (Path(job_dir) / "timings.json").unlink(missing_ok=True)


@contextmanager
def stage(job_dir: str | Path | None, name: str):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        add(job_dir, name, time.perf_counter() - t0)


def format_table(stages: dict[str, float], wall_s: float | None = None) -> str:
    names = [s for s in STAGES if s in stages] + [s for s in stages if s not in STAGES]
    rows = [f"{n:<12} {stages[n]:>8.2f} s" for n in names]
    rows.append(f"{'sum':<12} {sum(stages.values()):>8.2f} s")
    if wall_s is not None:
        rows.append(f"{'wall':<12} {wall_s:>8.2f} s")
    return "\n".join(rows)
