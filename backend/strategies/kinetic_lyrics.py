"""Kinetic lyrics: the sung words appear word by word over the edit."""

from __future__ import annotations

from strategies.base import Strategy


class KineticLyrics(Strategy):
    id = "kinetic_lyrics"
    label = "Kinetic Lyrics"
    order = 10
    template = "kinetic_lyric"
    presets = ("cyan_pop", "gold_center")
    recipe = """Recipe: KINETIC LYRICS. A 9:16 vertical clip where the sung lyrics appear word by word.
The lyrics are the star: pick a memorable, sing-along part of the song (usually the chorus),
made of complete lines. Visuals follow the words and the music: emotional or personal lines
-> close, intimate shots; big, loud lines -> crowd and stage energy. Show the singer in sync
on key lines (people love seeing the artist sing the line), and use montage shots in between.
Keep variety: don't repeat the same kind of shot back to back."""

    def score(self, segment) -> float:
        f = segment.features
        return (0.4 * f["chorus_share"] + 0.3 * f["energy"] + 0.2 * max(0.0, 1 + f["confidence"] / 3)
                + 0.1 * f["starts_section"])


STRATEGY = KineticLyrics()
