"""Mock JSON fixtures so every dev can build against the contracts from Hour 1."""

import json

from config import FIXTURES_DIR
from schemas import AudioAnalysis, ShotsResult, Timeline


def load_audio_analysis() -> AudioAnalysis:
    return AudioAnalysis.model_validate_json((FIXTURES_DIR / "audio_analysis.json").read_text())


def load_shots() -> ShotsResult:
    return ShotsResult.model_validate_json((FIXTURES_DIR / "shots.json").read_text())


def load_timeline(job_id: str = "mock") -> Timeline:
    data = json.loads((FIXTURES_DIR / "timeline.json").read_text())
    data["job_id"] = job_id
    return Timeline.model_validate(data)
