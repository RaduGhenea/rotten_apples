"""hype_beat: chorus repeat heuristic, chorus-first scoring, the 3-phase timeline, red_impact text."""

import pytest

from schemas import Shot, ShotsResult
from services import engine, footage_map, hype_engine, song_map, text_overlay
from services.footage_map import ShotInfo
from services.moment_picker import Sample
from services.song_map import SongLine, SongMap, SongWord
from strategies import all_strategies, get

# --- chorus detection ----------------------------------------------------------------


def test_consecutive_two_line_repeat_flags_unlabelled_chorus():
    sheet = song_map.parse_sheet(
        "Walking down the street\nNothing on my mind\nHold me, hold me tight\nNever let me go\n"
        "Another verse line\nSomething else again\nHold me hold me tight!\nNEVER let me go\n")
    flags = {ln.text: ln.repeats for ln in sheet}
    assert flags["Hold me hold me tight"] and flags["Never let me go"]
    assert not flags["Walking down the street"] and not flags["Another verse line"]


def test_repeat_heuristic_ignores_diacritics_and_respects_explicit_headers():
    sheet = song_map.parse_sheet(
        "[Partea 1]\nToate nopțile vinul\nInsomniile\n[Strofa 1]\nIartă-mă dragă\n"
        "[Pre-refren]\nPentru tot ce nu mi-ai spus\nPentru ce n-ai auzit\n[Partea 2]\nToate noptile, vinul\nInsomniile\n"
        "[Pre-refren]\nPentru tot ce nu mi-ai spus\nPentru ce n-ai auzit\n")
    hooks = [ln for ln in sheet if ln.repeats]
    assert {ln.text for ln in hooks} == {"Toate nopțile vinul", "Toate noptile vinul", "Insomniile"}
    assert all(ln.section == "pre_chorus" and not ln.repeats for ln in sheet if ln.text.startswith("Pentru"))


def test_single_line_needs_three_occurrences_and_one_repeated_line_is_not_a_pair():
    sheet = song_map.parse_sheet("oh yeah\nline a\noh yeah\nline b\n")
    assert not any(ln.repeats for ln in sheet)
    sheet = song_map.parse_sheet("oh yeah\nline a\noh yeah\nline b\noh yeah\n")
    assert [ln.repeats for ln in sheet] == [True, False, True, False, True]


# --- song + footage fixtures ------------------------------------------------------------


def line(idx, text, start, dur, section="verse", conf=-0.5, repeats=False):
    words = text.split()
    step = dur / len(words)
    return SongLine(idx, text, section, start, start + dur, conf,
                    [SongWord(w, start + i * step, start + (i + 1) * step - 0.05) for i, w in enumerate(words)],
                    repeats=repeats)


def song():
    lines = [line(0, "walking down the street", 4, 2.6), line(1, "nothing on my mind", 7, 2.6),
             line(2, "hold me hold me tight", 12, 2.2, "unknown", repeats=True),
             line(3, "never let me go", 14.6, 1.0, "unknown", repeats=True),
             line(4, "another verse line here", 18, 2.6), line(5, "something else again now", 21, 2.6)]
    energy = [0.4] * 24 + [0.9] * 16 + [0.4] * 80  # chorus is loudest
    return SongMap(duration=60, lines=lines, beats=[0.4 * i for i in range(150)], energy=energy)


def shot(sid, start, end, score=0.5, tags=("artist_entry",)):
    return Shot(shot_id=sid, start=start, end=end, sharpness=1, motion=1, keyframe_path="", tags=list(tags),
                composite_score=score)


def info(s, size, artist=True, singing=False, subject="singer"):
    return ShotInfo(s.shot_id, s.start, s.end, "x", subject, singing, size, "", "", 5, "gemini", artist)


def bright(s, luma=90.0):
    t, out = s.start, []
    while t < s.end:
        out.append(Sample(round(t, 3), luma, 0.8))
        t += 0.25
    return out


def footage_world(payoff_len=6.0, with_close=True):
    """Video 100-160 s (song offset 0 maps to nothing; all montage)."""
    shots, footage, quality = [], {}, {}

    def add(sid, start, end, size, artist=True, luma=90.0, singing=False, score=0.5, subject="singer"):
        s = shot(sid, start, end, score)
        shots.append(s)
        footage[sid] = info(s, size, artist, singing, subject)
        quality[sid] = bright(s, luma)

    for k in range(5):
        add(f"w{k}", 100 + 2 * k, 101.5 + 2 * k, "wide", score=0.6 - 0.01 * k)
        add(f"t{k}", 112 + 2 * k, 113.5 + 2 * k, "three_quarter", score=0.6 - 0.01 * k)
    add("crowd", 124, 130, "wide", artist=False, score=0.99, subject="crowd")  # best score, no artist
    add("dark", 130, 134, "wide", luma=5.0, score=0.98)  # artist, but black
    if with_close:
        add("close_sing", 134, 140, "close", singing=True, score=0.9)
        add("close_quiet", 140, 146, "close", score=0.7)
    add("cowboy", 146, 146 + payoff_len, "three_quarter", score=0.8)
    return shots, footage, quality


def plan(shots, footage, quality, preset="red_impact"):
    sm = song()
    segs = engine.all_segments(sm)
    engine.score_segments(segs, all_strategies())
    ranked = engine.rank_segments(segs, "hype_beat")
    return engine.plan_clip(strategy=get("hype_beat"), ranked=ranked, song=sm,
                            shots_result=ShotsResult(video_width=1920, video_height=1080, fps=30, shots=shots),
                            footage=footage, quality=quality, offset=200.0, video_dur=300.0, job_id="j",
                            audio_source="source.mp4", style_preset=preset)


# --- scoring ---------------------------------------------------------------------------


def test_hype_beat_is_discovered_next_to_kinetic_lyrics():
    assert [s.id for s in all_strategies()][:2] == ["kinetic_lyrics", "hype_beat"]
    assert get("hype_beat").label == "Hype Beat"


def test_chorus_anchors_score_far_above_verses():
    segs = engine.anchor_segments(song())
    engine.score_segments(segs, [get("hype_beat")])
    chorus = [s.scores["hype_beat"] for s in segs if s.features["anchor_chorus"] > 0]
    verse = [s.scores["hype_beat"] for s in segs if s.features["anchor_chorus"] == 0]
    assert chorus and verse and min(chorus) > 0.6 > 3 * max(verse)
    ranked = engine.rank_segments(segs, "hype_beat")
    assert ranked[0].lines[0].text == "hold me hold me tight"


def test_kinetic_lyrics_never_scores_anchor_segments():
    segs = engine.all_segments(song())
    engine.score_segments(segs, all_strategies())
    assert all(("kinetic_lyrics" in s.scores) == (s.kind == "span") for s in segs)
    assert all(("hype_beat" in s.scores) == (s.kind == "anchor") for s in segs)


# --- timeline structure ----------------------------------------------------------------


def test_three_phase_timeline_structure():
    shots, footage, quality = footage_world()
    tl, p = plan(shots, footage, quality)
    rows = p.slots
    build = [r for r in rows if r["phase"] == "build_up"]
    close = [r for r in rows if r["phase"] == "close_up"]
    payoff = [r for r in rows if r["phase"] == "payoff"]
    assert [r["phase"] for r in rows] == ["build_up"] * len(build) + ["close_up"] * len(close) + ["payoff"]

    # Phase 1: 6-8 cuts of ~0.2 s, strictly Wide / Three-Quarter, artist in every one, no repeats
    assert len(build) in (6, 8)
    assert [r["shot_size"] for r in build] == ["wide", "three_quarter"] * (len(build) // 2)
    assert all(0.18 <= r["duration"] <= 0.24 and r["artist_visible"] for r in build)
    assert len({r["shot_id"] for r in build}) == len(build)
    assert not {"crowd", "dark"} & {r["shot_id"] for r in rows}

    # Phase 2: starts exactly on the chorus, close-up, silent close-up preferred over singing
    t0 = tl.audio.start
    assert t0 + close[0]["start"] == pytest.approx(12.0, abs=1e-3)
    assert [r["shot_size"] for r in close] == ["close"] and close[0]["shot_id"] == "close_quiet"
    assert all(r["has_lyrics"] for r in close) and not any(r["has_lyrics"] for r in build + payoff)

    # Phase 3: 3.0 s three-quarter hold
    assert payoff[0]["shot_size"] == "three_quarter" and payoff[0]["duration"] == pytest.approx(3.0)

    # one continuous audio slice covering the three phases
    assert tl.audio.end - tl.audio.start == pytest.approx(sum(r["duration"] for r in rows), abs=1e-3)
    assert tl.clips[-1].timeline_end == pytest.approx(tl.audio.end - tl.audio.start, abs=1e-3)

    # lyrics only inside the close-up phase
    c0 = close[0]["start"]
    c1 = c0 + sum(r["duration"] for r in close)
    assert tl.lyrics and all(c0 - 1e-3 <= ln.start and ln.end <= c1 + 1e-3 for ln in tl.lyrics)


def test_lyric_blocks_clear_at_the_end_of_the_close_up():
    shots, footage, quality = footage_world()
    tl, p = plan(shots, footage, quality)
    close = [r for r in p.slots if r["phase"] == "close_up"]
    c0, c1 = close[0]["start"], close[-1]["start"] + close[-1]["duration"]
    words = text_overlay.kinetic_words(tl, __import__("pathlib").Path("/nonexistent"))
    blocks = text_overlay.layout_blocks(words, tl.audio.end - tl.audio.start, "red_impact")
    assert blocks
    for b in blocks:
        assert b.words[0].word.start >= c0 - 1e-3 and b.end <= c1 + 1e-3
        assert all(pw.word.text.isupper() for pw in b.words)


def test_payoff_falls_back_to_two_seconds_and_close_up_to_punch_in():
    shots, footage, quality = footage_world(payoff_len=2.5, with_close=False)  # no 3 s three-quarter
    # a long three-quarter shot that can carry the close-up when punched in
    s = shot("tq_long", 160, 166, 0.7)
    shots.append(s)
    footage["tq_long"] = info(s, "three_quarter")
    quality["tq_long"] = bright(s)
    _, p = plan(shots, footage, quality)
    close = [r for r in p.slots if r["phase"] == "close_up"]
    payoff = [r for r in p.slots if r["phase"] == "payoff"][0]
    assert payoff["duration"] == pytest.approx(2.0) and payoff["shot_size"] == "three_quarter"
    assert close[0]["zoom"] == pytest.approx(1.18) and close[0]["clip_id"].endswith("_punch118")
    from services import renderer

    assert renderer.punch_in_zoom(close[0]["clip_id"]) == pytest.approx(1.18)
    assert renderer.punch_in_zoom("c_01") == 1.0


def test_sync_close_up_when_live_footage_is_a_clean_close_up():
    shots, footage, quality = footage_world()
    s = shot("live", 200 + 11.0, 200 + 18.0, 0.4)  # the moment of the chorus (offset 200)
    shots.append(s)
    footage["live"] = info(s, "close", singing=True)
    quality["live"] = bright(s)
    tl, p = plan(shots, footage, quality)
    close = [r for r in p.slots if r["phase"] == "close_up"]
    assert [r["shot_id"] for r in close] == ["live"] and close[0]["sync"]
    clip = next(c for c in tl.clips if c.shot_id == "live")
    assert clip.in_sec == pytest.approx(212.0, abs=1e-3)


def test_intro_cut_snaps_to_beat_subdivision_and_whole_frames():
    assert hype_engine.intro_cut_length([0.45 * i for i in range(40)], 10) == pytest.approx(7 / 30)  # 0.225 -> 7 fr
    assert hype_engine.intro_cut_length([1.0 * i for i in range(40)], 10) == pytest.approx(0.2)  # 0.25: no snap
    assert hype_engine.intro_cut_length([], 10) == pytest.approx(0.2)
    assert hype_engine.intro_cut_count(0.2, 10) == 8
    assert hype_engine.intro_cut_count(7 / 30, 10) == 6
    assert hype_engine.intro_cut_count(0.2, 1.3) == 6


# --- shot taxonomy ------------------------------------------------------------------------


def test_legacy_cached_footage_gets_new_fields():
    old = {"shot_id": "s", "start": 0, "end": 2, "description": "singer on stage", "subject": "singer",
           "singing_visible": True, "shot_size": "medium", "mood": "", "lighting": "", "energy": 5, "source": "qwen"}
    i = ShotInfo(**old)
    assert i.shot_size == "three_quarter" and i.artist_visible is True and i.lip_sync
    crowd = ShotInfo(**{**old, "subject": "crowd", "description": "crowd with phones", "shot_size": "wide"})
    assert crowd.artist_visible is False
    far = ShotInfo(**{**old, "subject": "stage", "description": "a performer far away on a big stage",
                      "shot_size": "Wide shot"})
    assert far.shot_size == "wide" and far.artist_visible is True


def test_tag_fallback_taxonomy():
    def tagged(*tags):
        return footage_map._from_tags(shot("s", 0, 2, tags=tags))

    assert (tagged("artist_closeup").shot_size, tagged("artist_closeup").artist_visible) == ("close", True)
    assert (tagged("artist_entry").shot_size, tagged("artist_entry").artist_visible) == ("three_quarter", True)
    assert not tagged("artist_entry").singing_visible
    assert (tagged("wide_stage", "crowd").shot_size, tagged("wide_stage", "crowd").artist_visible) == ("wide", True)
    assert tagged("crowd").artist_visible is False
    assert tagged().artist_visible is False
