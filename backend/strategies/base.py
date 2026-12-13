"""What a video type (strategy) defines. See strategies/__init__.py for how they are found."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from services.engine import Span


class Strategy:
    """One type of video the engine can make.

    To add a type: create a module in backend/strategies/ that defines `STRATEGY = MyStrategy()`
    (a subclass of this). It is picked up automatically: every candidate segment of the song
    gets a score from it in the shared scoring pass, and it gets its own clips and UI tab.
    """

    id: str = ""  # stable key, e.g. "kinetic_lyrics"
    label: str = ""  # tab name in the app
    order: int = 100  # tab order
    template: str = "kinetic_lyric"  # schemas.TemplateName used for its timelines
    presets: tuple[str, ...] = ("cyan_pop",)  # text styles, alternated across its clips
    recipe: str = ""  # editing brief given to the planner (LLM)
    # Segment kinds this type scores (services/engine.py): "span" = 7-15 s runs of lines,
    # "anchor" = the 1-2 lines a short edit shows on screen.
    segment_kinds: tuple[str, ...] = ("span",)

    def score(self, segment: Span) -> float:
        """0..1: how good this segment of the song is for this type of video."""
        raise NotImplementedError

    def plan_clip(self, **ctx):
        """Timeline hook. Return (Timeline, EnginePlan) to build this type's clips with its own
        structure, or None (default) for the engine's beat-grid planner (services/engine.py).
        `ctx` holds everything engine.plan_clip received (ranked segments, song, shots,
        footage, quality, offset, avoid, ...). Raise ValueError when no clip can be made."""
        return None
