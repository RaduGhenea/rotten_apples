"""Print the scoring pass of a job: every song segment the ranking ran on, with its scores.

    cd backend && .venv/bin/python debug_scores.py <job_id> [--sort <strategy_id>] [--json]

Columns: segment, song time, duration, features (chorus share, energy, alignment
confidence, starts a section), one score + shortlist rank per strategy, clips that used it.
"""

from __future__ import annotations

import argparse
import json
import sys

import config
from services import score_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("job_id")
    parser.add_argument("--sort", metavar="STRATEGY", help="sort by this strategy's score (default: song order)")
    parser.add_argument("--json", action="store_true", help="print the raw segments.json")
    args = parser.parse_args()

    path = config.job_dir(args.job_id) / "segments.json"
    if not path.is_file():
        print(f"No segments.json for job {args.job_id} (run the engine on it first).", file=sys.stderr)
        return 1
    segments = score_report.load(config.job_dir(args.job_id))
    if args.json:
        print(json.dumps(segments, ensure_ascii=False, indent=1))
    else:
        print(score_report.format_table(segments, sort_by=args.sort, line_chars=60))
    return 0


if __name__ == "__main__":
    sys.exit(main())
