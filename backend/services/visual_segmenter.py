"""Shot segmentation + sharpness/motion filter. Owner: Dev 2.

TODO(Dev 2):
  - PySceneDetect ContentDetector(threshold=27.0) on proxy.mp4 (never source.mp4)
  - scenes > 4.0 s are split into 2.0 s sub-windows
  - middle keyframe via cv2.VideoCapture -> Laplacian variance (sharpness), frame-diff (motion)
  - drop the bottom 40% blurriest/static shots
  - save survivors to {job_dir}/keyframes/{shot_id}.jpg
"""

import fixtures
from schemas import RawShot


def segment_video(proxy_path: str, job_dir: str) -> list[RawShot]:
    _ = (proxy_path, job_dir)
    # STUB: returns mock data from backend/fixtures/shots.json.
    return [RawShot.model_validate(s.model_dump()) for s in fixtures.load_shots().shots]
