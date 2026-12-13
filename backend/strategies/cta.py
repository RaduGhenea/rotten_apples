"""Call to Action: a 7-8 s beat-cut montage over the loudest chorus with one CTA caption.

Wide stage / three-quarter / crowd shots alternate on the beat, the caption (an approved
CTA line, a different one per clip) stays on screen the whole time, and no lyrics are shown.
The timeline is built by services/cta_engine.py.
"""

from __future__ import annotations

from strategies.base import Strategy

CHORUS_WEIGHT = 0.45
ENERGY_WEIGHT = 0.45
CONFIDENCE_WEIGHT = 0.10
VERSE_PENALTY = 0.25  # verse-only stanzas keep a quarter of their score: any chorus outranks them


class CallToAction(Strategy):
    id = "cta"
    label = "Call to Action"
    order = 30
    template = "pov_concert_cut"  # not a kinetic template: lyrics never render on these clips
    presets = ("cta_center",)
    segment_kinds = ("anchor",)
    recipe = """Recipe: CALL TO ACTION. A 7-8 s 9:16 montage over the loudest chorus: wide stage,
three-quarter and crowd shots cut on the beat, one call-to-action caption on screen, no lyrics."""

    def score(self, segment) -> float:
        """The chorus stanza's share of chorus lines and loudness first, alignment second;
        verse-only stanzas are heavily penalised so the biggest chorus wins."""
        f = segment.features
        if "anchor_chorus" not in f:
            return 0.0
        chorus = f["anchor_chorus"]
        score = (CHORUS_WEIGHT * chorus + ENERGY_WEIGHT * f["anchor_energy"]
                 + CONFIDENCE_WEIGHT * max(0.0, 1 + f["anchor_confidence"] / 3))
        return score if chorus > 0 else score * VERSE_PENALTY

    def plan_clip(self, **ctx):
        from services import cta_engine

        return cta_engine.plan_cta_clip(template=self.template, **ctx)


STRATEGY = CallToAction()
