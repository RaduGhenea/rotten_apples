"""Contact-sheet packing + Gemini Vision tagging + composite scoring. Owner: Dev 2.

TODO(Dev 2):
  - Pillow: 4x4 grids (16 tiles, 1280x720) with a red shot_id label top-left of each tile
  - google-genai, config.GEMINI_MODEL, response_mime_type="application/json", <= 4 calls
  - per shot: tags (schemas.ShotTag), visual_energy 1-10, subject_x_center 0-1
  - composite_score = 0.40*(visual_energy/10) + 0.30*sharpness_norm + 0.30*motion_norm
  - try/except + 1 retry; on failure fall back to sharpness+motion ranking only
  - caller saves the sorted result to {job_dir}/shots.json
"""

import fixtures
from schemas import RawShot, ShotsResult


def rank_shots(shots: list[RawShot], job_dir: str, user_focus: str = "") -> ShotsResult:
    _ = (shots, job_dir, user_focus)
    # STUB: returns mock data from backend/fixtures/shots.json.
    return fixtures.load_shots()
