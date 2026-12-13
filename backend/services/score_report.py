"""Debug view of the scoring pass: every song segment the ranking ran on, with its scores.

Data comes from {job_dir}/segments.json (written by kinetic_engine_job). Used for the log
table after each run and by `python debug_scores.py <job_id>`.
"""

from __future__ import annotations

import json
from pathlib import Path


def _mmss(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def load(job_dir: Path) -> list[dict]:
    return json.loads((job_dir / "segments.json").read_text(encoding="utf-8"))


def format_table(segments: list[dict], sort_by: str | None = None, line_chars: int = 48) -> str:
    """Plain-text table. Columns: segment id, song time, duration, features, one score column
    per strategy (with its rank in that strategy's shortlist, '-' if not shortlisted), clips
    that used the segment, first lyric line."""
    if not segments:
        return "(no segments: the song had no run of aligned lyric lines long enough)"
    strategies = list(dict.fromkeys(st for s in segments for st in s["scores"]))
    if sort_by:  # only the segments that strategy scores
        rows = sorted((s for s in segments if sort_by in s["scores"]), key=lambda s: s["scores"][sort_by], reverse=True)
    else:
        rows = segments
    head = (f"{'seg':>4} {'time':>15} {'dur':>5}  {'chorus':>6} {'energy':>6} {'conf':>6} {'start':>5}  "
            + "  ".join(f"{st[:14]:>14} {'rank':>4}" for st in strategies) + f"  {'used by':<20} lyrics")
    out = [head, "-" * len(head)]
    for s in rows:
        f = s["features"]
        scores = "  ".join(
            (f"{s['scores'][st]:>14.3f}" if st in s["scores"] else f"{'':>14}")
            + f" {('#' + str(s['rank'][st])) if s['rank'].get(st) else '-':>4}" for st in strategies)
        used = ",".join(s.get("used_by", [])) or ""
        first = (s["lines"][0] if s["lines"] else "")[:line_chars]
        more = f" (+{len(s['lines']) - 1})" if len(s["lines"]) > 1 else ""
        out.append(f"{s['id']:>4} {_mmss(s['start']):>7}-{_mmss(s['end']):<7} {f['duration']:>5.1f}  "
                   f"{f['chorus_share']:>6.2f} {f['energy']:>6.2f} {f['confidence']:>6.2f} {int(f['starts_section']):>5}  "
                   f"{scores}  {used:<20} {first}{more}")
    return "\n".join(out)
