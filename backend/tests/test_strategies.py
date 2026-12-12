"""Strategy discovery, the shared scoring pass, vision provider choice, fonts and text style."""

import json

import pytest

import config
from services import engine, footage_map, system_fonts, text_overlay
from services.song_map import SongLine, SongMap, SongWord
from strategies import all_strategies, get
from strategies.base import Strategy


def line(idx, text, start, dur, section="chorus", conf=-0.5):
    words = text.split()
    step = dur / len(words)
    return SongLine(idx, text, section, start, start + dur, conf,
                    [SongWord(w, start + i * step, start + (i + 1) * step - 0.05) for i, w in enumerate(words)])


def song():
    lines = [line(0, "one two three", 2, 3, "verse"), line(1, "four five six", 5.5, 3, "verse"),
             line(2, "la la la", 20, 3), line(3, "la la lo", 23.5, 3), line(4, "lo lo", 27, 2.5)]
    return SongMap(duration=60, lines=lines, beats=[0.5 * i for i in range(120)], energy=[0.5] * 120)


def test_kinetic_lyrics_is_discovered():
    ids = [s.id for s in all_strategies()]
    assert "kinetic_lyrics" in ids
    assert get("kinetic_lyrics").label == "Kinetic Lyrics"


def test_one_scoring_pass_scores_every_segment_for_every_strategy():
    class Echo(Strategy):
        id = "echo"

        def score(self, segment):
            return segment.features["energy"]

    segments = engine.candidate_segments(song())
    engine.score_segments(segments, [get("kinetic_lyrics"), Echo()])
    assert segments and all(set(s.scores) == {"kinetic_lyrics", "echo"} for s in segments)


def test_kinetic_ranking_is_unchanged():
    """Same formula as before the strategy refactor: chorus, energy, confidence, section start."""
    ranked = engine.candidate_spans(song())
    best = ranked[0]
    f = best.features
    expected = 0.4 * f["chorus_share"] + 0.3 * f["energy"] + 0.2 * max(0, 1 + f["confidence"] / 3) + 0.1 * f["starts_section"]
    assert best.score == pytest.approx(expected, abs=1e-3)
    assert all(ln.section == "chorus" for ln in best.lines)


def test_vision_provider_follows_config_and_memory(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "k")
    monkeypatch.setattr(config, "VISION_PROVIDER", "gemini")
    assert footage_map.provider_chain() == ["gemini"]
    monkeypatch.setattr(config, "VISION_PROVIDER", "auto")
    monkeypatch.setattr(footage_map, "qwen_can_run", lambda: (True, ""))
    assert footage_map.provider_chain() == ["qwen", "gemini"]
    monkeypatch.setattr(footage_map, "qwen_can_run", lambda: (False, "low memory"))
    assert footage_map.provider_chain() == ["gemini"]
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    assert footage_map.provider_chain() == []


def test_qwen_needs_enough_free_memory(monkeypatch):
    monkeypatch.setattr(footage_map, "free_memory_gb", lambda: 1.0)
    monkeypatch.setattr(config, "QWEN_MIN_FREE_GB", 5)
    ok, why = footage_map.qwen_can_run()
    assert not ok


def test_bundled_font_is_listed_first():
    fonts = system_fonts.list_fonts()
    assert fonts[0][0] == system_fonts.DEFAULT_FAMILY
    assert system_fonts.font_path(system_fonts.DEFAULT_FAMILY) == ""
    assert system_fonts.font_path("No Such Font 123") is None


def test_text_style_overrides_size_and_colour(tmp_path):
    (tmp_path / "text_style.json").write_text(json.dumps({"font_path": "", "size": 60, "color": "#ff0000"}))
    style = text_overlay.load_style(tmp_path)
    assert style.rgb() == (255, 0, 0)
    assert text_overlay.lyric_size("cyan_pop", style) == 60
    assert text_overlay.lyric_size("cyan_pop", text_overlay.TextStyle()) == text_overlay.LYRIC_SIZE


def test_planner_order_follows_config(monkeypatch):
    monkeypatch.setattr(footage_map, "qwen_can_run", lambda: (True, ""))
    monkeypatch.setattr(config, "GEMINI_API_KEY", "k")
    monkeypatch.setattr(config, "PLANNER_PROVIDER", "auto")
    assert engine.planner_chain() == ["qwen", "gemini"]
    monkeypatch.setattr(config, "PLANNER_PROVIDER", "gemini")
    assert engine.planner_chain() == ["gemini", "qwen"]
    monkeypatch.setattr(footage_map, "qwen_can_run", lambda: (False, "low memory"))
    monkeypatch.setattr(config, "PLANNER_PROVIDER", "qwen")
    assert engine.planner_chain() == ["gemini"]


def test_qwen_planner_answer_is_parsed_and_validated(monkeypatch):
    monkeypatch.setattr(footage_map, "qwen_can_run", lambda: (True, ""))
    monkeypatch.setattr(config, "PLANNER_PROVIDER", "qwen")
    monkeypatch.setattr(footage_map, "qwen_generate",
                        lambda prompt, max_tokens=600: 'Sure: {"span_id": 2, "reason": "chorus"} done')
    answer, provider = engine._ask("prompt", engine.SpanPick, 1000)
    assert provider == "qwen" and answer.span_id == 2


def test_tags_from_vision_description():
    info = footage_map.ShotInfo("s", 0, 1, "Crowd cheering under blue spotlights", "crowd", False,
                                "medium", "excited", "blue spotlights", 8, "qwen")
    assert set(footage_map.tags_for(info)) == {"crowd", "stage_lights"}
    singer = footage_map.ShotInfo("s", 0, 1, "Male singer at the mic", "singer", True, "close", "", "", 6, "qwen")
    assert footage_map.tags_for(singer) == ["artist_closeup"]


def test_loaded_qwen_stays_usable_when_memory_drops(monkeypatch):
    monkeypatch.setattr(footage_map, "_MODEL", object())  # model already loaded
    monkeypatch.setattr(footage_map, "free_memory_gb", lambda: 0.5)
    assert footage_map.qwen_can_run()[0]
