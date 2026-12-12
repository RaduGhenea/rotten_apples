"""FCPXML + JSON bundle exporters. Owner: Dev 4.

TODO(Dev 4):
  - export_fcpxml: FCPXML v1.10 with <resources> (source.mp4 + audio assets),
    1080x1920 <sequence>, frame-aligned <asset-clip>s in the <spine>, <title> nodes
    for the hook/lyrics. Check it imports in DaVinci Resolve / Premiere Pro.
  - export_json_bundle: timeline.json plus schema version metadata
"""

import json
from pathlib import Path

from schemas import SCHEMA_VERSION, Timeline


def export_fcpxml(timeline: Timeline, job_dir: str) -> str:
    """Writes {job_dir}/export.fcpxml and returns its path."""
    _ = timeline
    # STUB: no file is produced yet.
    return str(Path(job_dir) / "export.fcpxml")


def export_json_bundle(timeline: Timeline, job_dir: str) -> str:
    """Writes {job_dir}/export.json and returns its path."""
    # STUB: minimal version so the download button works; extend as needed.
    path = Path(job_dir) / "export.json"
    bundle = {"schema_version": SCHEMA_VERSION, "timeline": timeline.model_dump(mode="json")}
    path.write_text(json.dumps(bundle, indent=2))
    return str(path)
