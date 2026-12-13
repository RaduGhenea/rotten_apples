"""Whole-stanza hype close-ups, ad-lib-insensitive chorus detection, face-centred crops,
the active-word highlight toggle, the hype cut sound effect, fast re-style."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

import config
from schemas import Clip, ShotsResult, Timeline, TimelineAudio
from services import engine, face_center, gemini_ranker, hype_engine, renderer, song_map, text_overlay
from services.song_map import SongMap
from strategies import all_strategies, get
from tests.test_hype_beat import bright, info, line, shot

# --- chorus detection with ad-libs -----------------------------------------------------

LYRICS = (
    "Uuh, uh\nYeah\nCobor din Benz, târfa, belly dance\nAre talent, se mișcă bine, orient (skrr, skrr)\n"
    "Crede c-o visez\nIese fum (skrr)\nSare clubu', n-ai cum\nȚiganu' e parfum\n"
    "Cobor din Benz, târfa, belly dance\nAre talent, se mișcă bine, orient\nCrede c-o visez\n"
)


def test_parenthetical_ad_libs_do_not_break_chorus_repeats():
    sheet = song_map.parse_sheet(LYRICS)
    by_text = {}
    for ln in sheet:
        by_text.setdefault(ln.text, ln)
    # both chorus lines, with and without the "(skrr, skrr)" ad-lib, are the same chorus line
    assert by_text["Are talent se mișcă bine orient skrr skrr"].section == "chorus"
    assert by_text["Are talent se mișcă bine orient"].section == "chorus"
    assert all(ln.repeats for ln in sheet if ln.text.startswith(("Cobor", "Are talent", "Crede")))
    # the ad-lib words stay in the sung text (aligned if heard)
    assert "skrr" in by_text["Are talent se mișcă bine orient skrr skrr"].words
    assert song_map.line_key("orient (skrr, skrr)") == song_map.line_key("orient") == "orient"
    assert song_map.line_key("(yeah)") == "yeah"  # a line made only of an ad-lib keeps it
    assert by_text["Iese fum skrr"].section == "verse"


# --- whole-stanza anchors -----------------------------------------------------------------


def rap_song():
    """A 2-line chorus sung back to back (lines even overlap, like forced alignment of rap)."""
    lines = [line(0, "walking down the street", 4, 2.6),
             line(1, "cobor din benz tarfa belly dance", 12.0, 4.5, "chorus", repeats=True),
             line(2, "are talent se misca bine orient", 16.3, 3.6, "chorus", repeats=True),
             line(3, "another verse line here", 24, 2.6)]
    return SongMap(duration=60, lines=lines, beats=[0.4 * i for i in range(150)], energy=[0.5] * 120)


def test_anchor_keeps_every_line_whole_and_spans_the_stanza():
    sm = rap_song()
    anchor = engine.chorus_anchor(sm.lines[1:])
    assert [ln.text for ln in anchor.lines] == ["cobor din benz tarfa belly dance", "are talent se misca bine orient"]
    assert [len(ln.words) for ln in anchor.lines] == [6, 6]  # no word cut off
    last = sm.lines[2]
    assert anchor.words_end == pytest.approx(max(last.end, last.words[-1].end))
    assert anchor.end == pytest.approx(anchor.words_end + engine.ANCHOR_HOLD)
    # a verse right after (pause > 1.5 s, other section) is not part of it
    assert engine.chorus_anchor(sm.lines[1:]).lines[-1].text.startswith("are talent")


def test_anchor_stops_at_a_real_pause_and_a_section_change():
    a = line(0, "one two three", 10, 2.0, "chorus")
    b = line(1, "four five six", 13.6, 2.0, "chorus")  # 1.6 s pause
    assert len(engine.chorus_anchor([a, b]).lines) == 1
    c = line(2, "seven eight", 12.2, 1.5, "verse")
    assert len(engine.chorus_anchor([a, c]).lines) == 1
    many = [line(k, f"w{k} x y", 10 + 2.2 * k, 2.0, "chorus") for k in range(6)]
    assert len(engine.chorus_anchor(many).lines) == engine.ANCHOR_MAX_LINES


def test_anchor_segments_start_where_stanzas_start():
    segs = engine.anchor_segments(rap_song())
    starts = [s.lines[0].text for s in segs]
    assert "are talent se misca bine orient" not in starts  # no anchor starting mid-stanza
    assert "cobor din benz tarfa belly dance" in starts


def close_world(close_len=3.4, n_close=3):
    shots, footage, quality = [], {}, {}

    def add(sid, start, end, size, score=0.5):
        s = shot(sid, start, end, score)
        shots.append(s)
        footage[sid] = info(s, size)
        quality[sid] = bright(s)

    for k in range(5):
        add(f"w{k}", 100 + 2 * k, 101.5 + 2 * k, "wide", 0.6 - 0.01 * k)
        add(f"t{k}", 112 + 2 * k, 113.5 + 2 * k, "three_quarter", 0.6 - 0.01 * k)
    for k in range(n_close):
        add(f"c{k}", 130 + 5 * k, 130 + 5 * k + close_len, "close", 0.7 - 0.01 * k)
    add("cowboy", 150, 156, "three_quarter", 0.8)
    return shots, footage, quality


def plan_rap(shots, footage, quality):
    sm = rap_song()
    segs = engine.all_segments(sm)
    engine.score_segments(segs, all_strategies())
    ranked = engine.rank_segments(segs, "hype_beat")
    return engine.plan_clip(strategy=get("hype_beat"), ranked=ranked, song=sm,
                            shots_result=ShotsResult(video_width=1920, video_height=1080, fps=30, shots=shots),
                            footage=footage, quality=quality, offset=200.0, video_dur=300.0, job_id="j",
                            audio_source="source.mp4", style_preset="red_impact")


def test_close_up_chains_close_shots_for_the_whole_stanza_never_mid_word():
    tl, p = plan_rap(*close_world())
    sm = rap_song()
    close = [r for r in p.slots if r["phase"] == "close_up"]
    assert len(close) >= 2 and all(r["shot_size"] == "close" for r in close)
    assert all(a["shot_id"] != b["shot_id"] for a, b in zip(close, close[1:]))  # a cut changes shot
    t0 = tl.audio.start
    start = t0 + close[0]["start"]
    end = start + sum(r["duration"] for r in close)
    assert start == pytest.approx(12.0, abs=1e-3)
    last = sm.lines[2]
    assert end == pytest.approx(max(last.end, last.words[-1].end) + engine.ANCHOR_HOLD, abs=0.04)
    words = [w for ln in sm.lines[1:3] for w in ln.words]
    for r in close[1:]:  # every cut inside the close-up falls between words
        t = t0 + r["start"]
        assert not any(w.start + 0.02 < t < w.end - 0.02 for w in words), t
    assert [ln.text for ln in tl.lyrics] == ["cobor din benz tarfa belly dance", "are talent se misca bine orient"]
    assert any("chained" in f for f in p.fixes)


def test_cut_points_prefer_line_boundaries_then_beats_then_word_ends():
    sm = rap_song()
    anchor = engine.chorus_anchor(sm.lines[1:])
    lines, beats, word_ends = hype_engine.cut_points(anchor, sm.beats)
    words = [w for ln in anchor.lines for w in ln.words]
    for t in lines + beats + word_ends:
        assert not hype_engine._inside_word(anchor.start + t, words)
        assert hype_engine.MIN_PIECE - 1e-6 <= t <= anchor.end - anchor.start - hype_engine.MIN_PIECE + 1e-6
    assert word_ends and not set(lines) & set(word_ends)


def test_sfx_on_every_build_up_cut_and_the_drop():
    tl, p = plan_rap(*close_world())
    build = [r for r in p.slots if r["phase"] == "build_up"]
    close = [r for r in p.slots if r["phase"] == "close_up"]
    assert tl.sfx_timestamps == [r["start"] for r in build] + [close[0]["start"]]
    assert tl.sfx_timestamps[0] == 0.0 and len(tl.sfx_timestamps) == len(build) + 1


def test_timeline_json_without_sfx_field_still_loads():
    raw = json.loads((Path(config.FIXTURES_DIR) / "timeline.json").read_text())
    raw.pop("sfx_timestamps", None)
    assert Timeline.model_validate(raw).sfx_timestamps == []


# --- face-centred crops --------------------------------------------------------------------


def test_two_performers_are_never_averaged_into_the_gap():
    faces = [(0.25, 9000.0, 0.9), (0.75, 8000.0, 0.9)]
    x = face_center.pick_primary(faces, None)
    assert x == 0.25  # the larger face, not 0.5
    assert face_center.pick_primary(faces, 0.7) == 0.75  # follows the performer picked before
    # a small crowd face never wins over the performer
    assert face_center.pick_primary([(0.5, 9000.0, 0.9), (0.9, 900.0, 0.95)], 0.9) == 0.5


def test_window_center_is_the_median_of_the_sampled_frames(monkeypatch):
    seq = iter([[(0.40, 5000.0, 0.9)], [(0.52, 5000.0, 0.9)], [(0.55, 5000.0, 0.9), (0.1, 4000.0, 0.9)]])
    monkeypatch.setattr(face_center, "faces", lambda frame, min_score=0.6: next(seq))
    x, method = face_center.window_center([np.zeros((4, 4, 3), np.uint8)] * 3, "close")
    assert method == "face" and x == pytest.approx(0.52)


def test_center_timeline_only_touches_close_and_three_quarter_artist_clips(monkeypatch, tmp_path):
    proxy = tmp_path / "proxy.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=15:duration=3",
                    "-pix_fmt", "yuv420p", str(proxy)], check=True)
    monkeypatch.setattr(face_center, "_detector", lambda: object())
    monkeypatch.setattr(face_center, "faces", lambda frame, min_score=0.6: [(0.31, 5000.0, 0.9)])
    s = [shot(f"s{k}", k, k + 1) for k in range(3)]
    footage = {"s0": info(s[0], "close"), "s1": info(s[1], "wide"), "s2": info(s[2], "three_quarter", artist=False)}
    clips = [Clip(clip_id=f"c{k}", shot_id=f"s{k}", source_file="source.mp4", in_sec=k, out_sec=k + 0.9,
                  timeline_start=k, timeline_end=k + 0.9, crop_x=0.82) for k in range(3)]
    tl = Timeline(job_id="j", template="kinetic_lyric", audio=TimelineAudio(source_file="a", start=0, end=2.7),
                  clips=clips)
    out = face_center.center_timeline(tl, proxy, footage)
    assert [c.crop_x for c in out.clips] == [0.31, 0.82, 0.82]


def test_sheet_wide_x_from_gemini_is_converted_back_to_tile_x():
    # a centred face in column 3 answered as 0.82 (sheet-wide) instead of 0.5
    xs = {"s_003": 0.82, "s_007": 0.87, "s_001": 0.38, "s_002": 0.62, "s_000": 0.12, "s_004": 0.5}
    cols = {"s_000": 0, "s_001": 1, "s_002": 2, "s_003": 3, "s_004": 0, "s_007": 3}
    assert gemini_ranker.sheet_global_x(xs, cols)
    sheet = {"boxes": {}, "cols": cols, "tile_w": 512, "sheet_path": "x", "label_to_shot_id": {},
             "shot_ids": list(cols)}
    items = [{"tile_id": sid, "tags": [], "visual_energy": 5, "subject_x_center": x} for sid, x in xs.items()]
    parsed = gemini_ranker._parse_items(items, sheet)
    assert parsed["s_003"]["subject_x_center"] == pytest.approx(0.28)
    assert parsed["s_000"]["subject_x_center"] == pytest.approx(0.48)
    assert parsed["s_004"]["subject_x_center"] == 0.5  # ~0.5 says nothing: kept
    # tile-relative answers (spread over the whole tile in every column) are left alone
    local = {"s_000": 0.7, "s_001": 0.2, "s_002": 0.9, "s_003": 0.3}
    assert not gemini_ranker.sheet_global_x(local, cols)


# --- active-word highlight -------------------------------------------------------------------


def _colours(tmp_path, style: dict | None, preset="cyan_pop"):
    if style is not None:
        (tmp_path / "text_style.json").write_text(json.dumps(style))
    lyrics = [{"text": "hold me tight", "start": 0.2, "end": 1.8}]
    tl = Timeline(job_id="j", template="kinetic_lyric", style_preset=preset, audio=TimelineAudio(
        source_file="a", start=0, end=2), lyrics=lyrics, ai_disclosure_badge=False,
        clips=[Clip(clip_id="c", shot_id="s", source_file="x", in_sec=0, out_sec=2, timeline_start=0,
                    timeline_end=2, crop_x=0.5)])
    from PIL import Image

    text_overlay.build_overlay_stream(tl, tmp_path, 2.0)
    found = set()
    for png in (tmp_path / "overlay").glob("*.png"):
        a = np.asarray(Image.open(png).convert("RGBA"))
        found |= {tuple(px[:3]) for px in a[a[..., 3] == 255]}
    return found


def test_highlight_is_off_by_default_every_word_white(tmp_path):
    assert _colours(tmp_path, None) == {(255, 255, 255)}
    assert text_overlay.TextStyle().highlight_enabled is False


def test_highlight_on_colours_only_the_active_word(tmp_path):
    got = _colours(tmp_path, {"highlight_enabled": True, "highlight_color": "#ff00aa"})
    assert (255, 0, 170) in got and (255, 255, 255) in got
    preset_colour = _colours(tmp_path, {"highlight_enabled": True}, "gold_center")  # no colour: the preset's
    assert text_overlay.GOLD[:3] in preset_colour


def test_style_api_model_is_backward_compatible():
    from clips_api import TextStyleOut

    old = TextStyleOut.model_validate({"font_family": "Arial", "size": 100, "color": "#ffffff"})
    assert old.highlight_enabled is False and old.highlight_color == "#ffffff"
    with pytest.raises(ValueError):
        TextStyleOut.model_validate({"font_family": "Arial", "size": 100, "color": "#fff", "highlight_color": "red"})


# --- cut sound effect + fast re-style --------------------------------------------------------------


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    d = tmp_path_factory.mktemp("sfx")
    video = d / "source.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=4",
                    "-f", "lavfi", "-i", "sine=frequency=220:duration=4:sample_rate=48000", "-af", "volume=0.25",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(video)], check=True)
    sfx = d / "WhatsApp Image.jpeg"  # an MP3 saved with an image extension, like the repo's file
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    "sine=frequency=3000:duration=0.15:sample_rate=48000", "-af", "volume=0.5", "-c:a", "libmp3lame",
                    "-f", "mp3", str(sfx)], check=True)
    return d, video, sfx


def _pcm(path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", "48000", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


def _timeline(video, sfx_times):
    clips, cur = [], 0.0
    for k, dur in enumerate((0.2, 0.2, 0.2, 0.2, 2.0)):
        clips.append(Clip(clip_id=f"c_{k:02d}", shot_id="s", source_file=str(video), in_sec=0.3 * k,
                          out_sec=0.3 * k + dur, timeline_start=cur, timeline_end=cur + dur, crop_x=0.5))
        cur += dur
    return Timeline(job_id="j", template="kinetic_lyric", style_preset="red_impact",
                    audio=TimelineAudio(source_file=str(video), start=1.0, end=1.0 + cur), clips=clips,
                    lyrics=[{"text": "hold me tight", "start": 0.9, "end": 2.4}], sfx_timestamps=sfx_times)


def test_sfx_is_found_by_content_and_mixed_without_lowering_the_song(media, tmp_path, monkeypatch):
    d, video, sfx = media
    monkeypatch.setenv("HYPE_CUT_SFX", str(sfx))
    assert renderer.find_cut_sfx() == (sfx, "mp3")
    hits = [0.0, 0.2, 0.4, 0.6, 0.8]
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    renderer.render_timeline(_timeline(video, hits), str(tmp_path / "a"))
    renderer.render_timeline(_timeline(video, []), str(tmp_path / "b"))
    with_sfx, without = _pcm(tmp_path / "a" / "output.mp4"), _pcm(tmp_path / "b" / "output.mp4")
    n = min(len(with_sfx), len(without))
    with_sfx, without = with_sfx[:n], without[:n]
    after = slice(int(1.2 * 48000), n - 4800)  # past the last hit: the song alone
    rms = lambda x: float(np.sqrt(np.mean(np.square(x))))  # noqa: E731
    assert 20 * np.log10(rms(with_sfx[after]) / rms(without[after])) == pytest.approx(0.0, abs=0.2)
    diff = with_sfx - without
    for t in hits:  # a burst of added energy at every hit
        a = int((t + 0.01) * 48000)
        assert rms(diff[a : a + 4800]) > 10 * rms(diff[after])
    assert np.abs(with_sfx).max() <= renderer.SFX_LIMIT + 0.02
    # zero dropouts
    win = 960
    e = np.sqrt(np.mean(with_sfx[: n // win * win].reshape(-1, win) ** 2, axis=1))
    assert (e > 1e-3).all()


def test_missing_sound_effects_folder_renders_without_crashing(media, tmp_path, monkeypatch):
    d, video, _ = media
    monkeypatch.delenv("HYPE_CUT_SFX", raising=False)
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)  # no sound_effects/ here
    assert renderer.find_cut_sfx() is None
    renderer.render_timeline(_timeline(video, [0.0, 0.2]), str(tmp_path))
    assert (tmp_path / "output.mp4").stat().st_size > 0


def test_folder_discovery_prefers_audio_extensions(tmp_path, monkeypatch, media):
    _, _, sfx = media
    monkeypatch.delenv("HYPE_CUT_SFX", raising=False)
    (tmp_path / "sound_effects").mkdir()
    (tmp_path / "sound_effects" / "a_photo.jpeg").write_bytes(sfx.read_bytes())
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    assert renderer.find_cut_sfx() == (tmp_path / "sound_effects" / "a_photo.jpeg", "mp3")
    (tmp_path / "sound_effects" / "z_hit.wav").write_bytes(b"RIFF0000WAVE")
    assert renderer.find_cut_sfx() == (tmp_path / "sound_effects" / "z_hit.wav", None)


def test_restyle_reuses_the_clean_base_and_keeps_the_audio(media, tmp_path, monkeypatch):
    d, video, sfx = media
    monkeypatch.setenv("HYPE_CUT_SFX", str(sfx))
    tl = _timeline(video, [0.0, 0.2, 0.4])
    renderer.render_timeline(tl, str(tmp_path))
    assert (tmp_path / "base_clean.mp4").is_file()
    audio_before = _pcm(tmp_path / "output.mp4")
    calls = []
    real = renderer.render_timeline
    monkeypatch.setattr(renderer, "render_timeline", lambda *a, **k: calls.append(1) or real(*a, **k))
    (tmp_path / "text_style.json").write_text(json.dumps({"highlight_enabled": True, "highlight_color": "#00ff00"}))
    renderer.restyle_timeline(tl, str(tmp_path))
    assert not calls  # no full render: the base was reused
    assert np.array_equal(_pcm(tmp_path / "output.mp4"), audio_before)  # audio copied untouched
    tags = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags=comment", "-of", "csv=p=0",
                           str(tmp_path / "output.mp4")], capture_output=True, text=True).stdout
    assert "AI-Assisted Edit" in tags
    # another edit (different cuts): the base no longer matches -> full render
    moved = tl.model_copy(update={"clips": [c.model_copy(update={"crop_x": 0.3}) for c in tl.clips]})
    renderer.restyle_timeline(moved, str(tmp_path))
    assert calls == [1]


# --- FCPXML export of desktop clips -----------------------------------------------------------


def test_punch_in_zoom_scales_the_nle_transform_too():
    from services import exporters

    plain, _ = exporters._crop_transform(1920, 1080, 0.5)
    zoomed, _ = exporters._crop_transform(1920, 1080, 0.5, 1.18)
    assert zoomed == pytest.approx(plain * 1.18)


def test_clip_fcpxml_has_media_sfx_lane_zoom_and_text_style(media, tmp_path, monkeypatch):
    import xml.etree.ElementTree as ET

    from services import exporters

    d, video, sfx = media
    monkeypatch.setenv("HYPE_CUT_SFX", str(sfx))
    job = tmp_path / "job"
    c_dir = job / "clips" / "hype_beat_01"
    c_dir.mkdir(parents=True)
    (job / "source.mp4").write_bytes(video.read_bytes())
    tl = _timeline("source.mp4", [0.0, 0.2, 0.4, 0.6, 0.8])
    tl.clips[-1] = tl.clips[-1].model_copy(update={"clip_id": "c_04_punch118"})
    (c_dir / "text_style.json").write_text(json.dumps({"font_path": "", "size": 104, "color": "#ff0000"}))
    root = ET.parse(exporters.export_fcpxml(tl, str(c_dir))).getroot()
    assets = [a for a in root.iter("asset")]
    srcs = [a.find("media-rep").get("src") for a in assets]
    assert any(s.endswith("/job/source.mp4") for s in srcs)  # found in the job folder above clips/
    assert any(s.endswith("cut_sfx.mp3") for s in srcs)  # a real audio extension for the editor
    hits = [e for e in root.iter("asset-clip") if e.get("lane") == "-2"]
    assert len(hits) == 5 and all(e.get("srcEnable") == "audio" for e in hits)
    scales = [float(e.get("scale").split()[0]) for e in root.iter("adjust-transform")]
    assert scales[-1] == pytest.approx(scales[0] * 1.18, abs=1e-3)
    lyric = next(t for t in root.iter("title") if t.get("name", "").startswith("Lyric"))
    style = lyric.find("text-style-def/text-style")
    assert style.get("fontColor") == "1.000 0.000 0.000 1" and style.get("fontSize") == "70"
    assert any(t.get("name") == "AI-Assisted Edit" for t in root.iter("title"))
