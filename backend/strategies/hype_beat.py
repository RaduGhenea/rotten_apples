"""Hype beat: a short 3-part concert edit around one chorus hook.

0.2 s Wide / Three-Quarter build-up -> close-up on the chorus with word-by-word lyrics ->
3 s three-quarter (cowboy) hold. The timeline is built by services/hype_engine.py.
"""

from __future__ import annotations

from strategies.base import Strategy

CHORUS_WEIGHT = 0.60
ENERGY_WEIGHT = 0.25
CONFIDENCE_WEIGHT = 0.15
VERSE_PENALTY = 0.25  # verse-only anchors keep a quarter of their score: any chorus outranks them


class HypeBeat(Strategy):
    id = "hype_beat"
    label = "Hype Beat"
    order = 20
    template = "kinetic_lyric"
    presets = ("red_impact", "cyan_pop")
    segment_kinds = ("anchor",)
    recipe = """Recipe: HYPE BEAT. A ~7-9 s 9:16 clip around one chorus hook: a burst of 0.2 s cuts
alternating wide and three-quarter shots of the artist, then a close-up on the chorus with the
words appearing one by one, then a 3 s three-quarter hold of the artist with no text."""

    def score(self, segment) -> float:
        """Scores the chorus anchor (first 1-2 lines) of the segment: chorus first, then the
        energy and alignment confidence of those lines."""
        f = segment.features
        if "anchor_chorus" not in f:
            return 0.0
        chorus = f["anchor_chorus"]
        score = (CHORUS_WEIGHT * chorus + ENERGY_WEIGHT * f["anchor_energy"]
                 + CONFIDENCE_WEIGHT * max(0.0, 1 + f["anchor_confidence"] / 3))
        return score if chorus > 0 else score * VERSE_PENALTY

    def plan_clip(self, **ctx):
        from services import hype_engine

        return hype_engine.plan_hype_clip(template=self.template, **ctx)


STRATEGY = HypeBeat()
