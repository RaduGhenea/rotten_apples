"""Gemini EDL generator + prompt re-edit mutator. Owner: Dev 3.

TODO(Dev 3):
  - generate_timeline: beats inside best_window -> cut intervals (2 or 4 beats, 0.8-1.8 s);
    top 25 shots (metadata only) + intervals + template -> Gemini, JSON schema = Timeline
  - mutate_timeline: current timeline + shots + edit prompt -> Gemini -> new Timeline (< 3 s)
  - try/except + 1 retry; deterministic fallback = top shots in score order on the beat grid
"""

import fixtures
from schemas import AudioAnalysis, ShotsResult, TemplateName, Timeline


def generate_timeline(
    audio: AudioAnalysis,
    shots: ShotsResult,
    template: TemplateName,
    user_prompt: str = "",
    job_id: str = "mock",
) -> Timeline:
    _ = (audio, shots, user_prompt)
    # STUB: returns mock data from backend/fixtures/timeline.json.
    timeline = fixtures.load_timeline(job_id)
    timeline.template = template
    return timeline


def mutate_timeline(current_timeline: Timeline, shots: ShotsResult, edit_prompt: str) -> Timeline:
    _ = (shots, edit_prompt)
    # STUB: returns the timeline unchanged.
    return current_timeline.model_copy(deep=True)
