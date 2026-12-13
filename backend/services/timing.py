"""Per-stage wall-clock timings of a job, logged and kept in {job_dir}/timings.json.

    with timing.stage(job_dir, "song_map"):
        ...

A stage that runs more than once (e.g. "render" per clip) adds up. timings.json holds
{"stages": {name: seconds}, "total": seconds}.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from contextlib import contextmanager
from pathlib import Path

log = logging.getLogger("clipper.timing")

STAGES = ("ingest", "audio", "vision", "song_map", "footage_map", "planner", "render")
_LOCK = threading.Lock()


def load(job_dir: str | Path) -> dict[str, float]:
    path = Path(job_dir) / "timings.json"
    try:
        return dict(json.loads(path.read_text(encoding="utf-8")).get("stages") or {})
    except (OSError, ValueError, AttributeError):
        return {}


def add(job_dir: str | Path | None, name: str, seconds: float) -> None:
    log.info("Stage %-12s %7.2f s", name, seconds)
    if not job_dir:
        return
    path = Path(job_dir) / "timings.json"
    with _LOCK:
        stages = load(job_dir)
        stages[name] = round(stages.get(name, 0.0) + seconds, 3)
        body = {"stages": stages, "total": round(sum(stages.values()), 3)}
        tmp = path.with_name(f".timings.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(body, indent=1), encoding="utf-8")
        tmp.replace(path)


def reset(job_dir: str | Path) -> None:
    (Path(job_dir) / "timings.json").unlink(missing_ok=True)


@contextmanager
def stage(job_dir: str | Path | None, name: str):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        add(job_dir, name, time.perf_counter() - t0)


def format_table(stages: dict[str, float]) -> str:
    names = [s for s in STAGES if s in stages] + [s for s in stages if s not in STAGES]
    rows = [f"{n:<12} {stages[n]:>8.2f} s" for n in names]
    return "\n".join(rows + [f"{'total':<12} {sum(stages.values()):>8.2f} s"])
