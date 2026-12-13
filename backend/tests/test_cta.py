"""Call to Action clips: discovery, chorus scoring, the 7-8 s beat-cut montage, caption-only
overlay with the clip's text style, and caption editing through the fast re-style path."""

import itertools
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import config
from schemas import ShotsResult, Timeline
from services import cta_engine, engine, renderer, system_fonts, text_overlay
from services.song_map import SongMap
from strategies import all_strategies, get
from tests.test_hype_beat import bright, info, line, shot
from tests.test_upgrades import _timeline, media  # noqa: F401  (module fixture)

BEAT = 0.5


def song():
    """Quiet verses, a loud chorus at 20 s and again at 50 s (120 bpm)."""
    lines = [line(0, "walking down the street today", 4, 3.0), line(1, "nothing on my mind at all", 8, 3.0),
             line(2, "hold me hold me tight tonight", 20.2, 3.0, "chorus", repeats=True),
             line(3, "never ever let me go now", 23.4, 3.0, "chorus", repeats=True),
             line(4, "another verse line here", 32, 3.0), line(5, "something else again now", 36, 3.0),
             line(6, "hold me hold me tight tonight", 50.2, 3.0, "chorus", repeats=True),
             line(7, "never ever let me go now", 53.4, 3.0, "chorus", repeats=True)]
    energy = [0.3] * 40 + [0.9] * 16 + [0.3] * 44 + [0.85] * 16 + [0.3] * 44
    return SongMap(duration=80, lines=lines, beats=[BEAT * i for i in range(160)], energy=energy)


def world(singer_live=False):
    """Montage shots of every kind in video 100-190 s; a loud, high-scoring singing close-up
    that must never be used out of sync."""
    shots, footage, quality = [], {}, {}

    def add(sid, start, end, size, subject="singer", artist=True, singing=False, score=0.5):
        s = shot(sid, start, end, score, tags=("crowd",) if subject == "crowd" else ("artist_entry",))
        shots.append(s)
        footage[sid] = info(s, size, artist=artist, singing=singing, subject=subject)
        quality[sid] = bright(s)

    for k in range(4):
        add(f"wide{k}", 100 + 4 * k, 103.5 + 4 * k, "wide", subject="stage", score=0.6 - 0.01 * k)
        add(f"tq{k}", 120 + 4 * k, 123.5 + 4 * k, "three_quarter", score=0.6 - 0.01 * k)
        add(f"crowd{k}", 140 + 4 * k, 143.5 + 4 * k, "wide", subject="crowd", artist=False, score=0.55)
    add("singer", 160, 175, "close", singing=True, score=0.99)
    if singer_live:  # a singing three-quarter shot that IS the footage of the chorus (offset 0)
        add("live", 19.0, 29.0, "three_quarter", singing=True, score=0.4)
    return shots, footage, quality


def plan(n=2, singer_live=False, user_prompt=""):
    sm = song()
    shots, footage, quality = world(singer_live)
    segs = engine.all_segments(sm)
    engine.score_segments(segs, all_strategies())
    ranked = engine.rank_segments(segs, "cta")
    out, used = [], []
    for i in range(n):
        tl, p = engine.plan_clip(
            strategy=get("cta"), ranked=ranked, song=sm,
            shots_result=ShotsResult(video_width=1920, video_height=1080, fps=30, shots=shots),
            footage=footage, quality=quality, offset=0.0 if singer_live else 300.0, video_dur=400.0, job_id="j",
            audio_source="source.mp4", style_preset="cta_center", avoid=used, name=f"cta_{i + 1:02d}",
            user_prompt=user_prompt)
        used.append((tl.audio.start, tl.audio.end))
        out.append((tl, p))
    return out, footage


def test_cta_is_discovered_after_kinetic_and_hype():
    ids = [s.id for s in all_strategies()]
    assert ids[:3] == ["kinetic_lyrics", "hype_beat", "cta"]
    cta = get("cta")
    assert cta.label == "Call to Action" and cta.order == 30 and cta.presets == ("cta_center",)
    assert not text_overlay._is_kinetic(cta.template)  # lyrics can never render on CTA clips


def test_loud_chorus_scores_strictly_above_quiet_verses():
    segs = [s for s in engine.anchor_segments(song())]
    cta = get("cta")
    chorus = [cta.score(s) for s in segs if s.features["anchor_chorus"] > 0]
    verse = [cta.score(s) for s in segs if s.features["anchor_chorus"] == 0]
    assert chorus and verse and min(chorus) > max(verse)
    assert cta.score(engine.candidate_segments(song())[0]) == 0.0  # only chorus anchors


def test_cta_clips_are_short_beat_cut_montages_with_one_caption_and_no_lyrics():
    clips, _footage = plan(n=2)
    captions = []
    for tl, p in clips:
        dur = tl.audio.end - tl.audio.start
        assert 7.0 - 1e-6 <= dur <= 8.0 + 1e-6
        assert tl.audio.start in [BEAT * i for i in range(160)]  # starts on a beat
        assert 3 <= len(tl.clips) <= 5
        assert tl.clips[-1].timeline_end == pytest.approx(dur, abs=1e-3)
        assert all(1.5 - 0.05 <= c.timeline_end - c.timeline_start <= 2.5 + 0.05 for c in tl.clips)
        assert tl.lyrics == [] and tl.sfx_timestamps == []
        assert tl.overlay_hook.start == 0.0 and tl.overlay_hook.end == pytest.approx(dur)
        assert tl.overlay_hook.y_pos == cta_engine.CAPTION_Y
        assert all(a.shot_id != b.shot_id for a, b in zip(tl.clips, tl.clips[1:]))
        kinds = [r["kind"] for r in p.slots]
        assert all(a != b for a, b in itertools.pairwise(kinds))  # framings alternate
        assert "singer" not in {c.shot_id for c in tl.clips}  # singing shot never out of sync
        captions.append(tl.overlay_hook.text)
    assert captions == list(cta_engine.CTA_CAPTIONS[:2])  # distinct, in rotation order
    # two different chorus occurrences
    (a, _), (b, _) = clips
    assert abs(a.audio.start - b.audio.start) > 20


def test_caption_rotation_wraps_and_prompt_overrides():
    n = len(cta_engine.CTA_CAPTIONS)
    assert len(set(cta_engine.CTA_CAPTIONS)) == n == 20
    assert cta_engine.pick_caption(n + 1) == cta_engine.CTA_CAPTIONS[1]
    assert cta_engine.clip_index("cta_03") == 2
    assert cta_engine.pick_caption(0, "caption: Vino la concert!") == "Vino la concert!"
    assert cta_engine.pick_caption(0, '"Ne vedem acolo"') == "Ne vedem acolo"
    assert cta_engine.pick_caption(4, "faster cuts please") == cta_engine.CTA_CAPTIONS[4]
    tl, _ = plan(n=1, user_prompt="caption: Hai la festival")[0][0]
    assert tl.overlay_hook.text == "Hai la festival"


def test_a_singing_shot_is_used_only_in_sync():
    tl, p = plan(n=1, singer_live=True)[0][0]
    live = [(c, r) for c, r in zip(tl.clips, p.slots) if c.shot_id == "live"]
    assert live, "the live singing three-quarter shot should be used where it is in sync"
    for c, r in live:
        assert r["sync"] and c.in_sec == pytest.approx(tl.audio.start + c.timeline_start, abs=1e-3)


def test_window_is_capped_at_8s_and_snapped_to_beats():
    beats = [0.48 * i for i in range(400)]
    t0, t1 = cta_engine.cta_window(20.1, beats, 200)
    assert t0 in beats or t0 == pytest.approx(min(beats, key=lambda b: abs(b - t0)), abs=1 / 30)
    assert 7.0 <= t1 - t0 <= 8.0
    assert cta_engine.cta_window(195, beats, 200) is None  # no room before the song ends
    lengths = cta_engine.cut_lengths(t0, t1, beats)
    assert 3 <= len(lengths) <= 5 and sum(lengths) == pytest.approx(t1 - t0, abs=1e-3)


# --- caption rendering + editing ----------------------------------------------------------------


def _caption_png(tmp_path, style=None, text="Cine vine sigur? Scrie jos.") -> np.ndarray:
    if style is not None:
        (tmp_path / "text_style.json").write_text(json.dumps(style))
    tl = Timeline.model_validate({
        "job_id": "j", "template": "pov_concert_cut", "style_preset": "cta_center",
        "audio": {"source_file": "x.wav", "start": 0, "end": 7.5}, "lyrics": [], "ai_disclosure_badge": False,
        "overlay_hook": {"text": text, "start": 0, "end": 7.5, "y_pos": 0.38},
        "clips": [{"clip_id": "c", "shot_id": "s", "source_file": "x", "in_sec": 0, "out_sec": 7.5,
                   "timeline_start": 0, "timeline_end": 7.5}]})
    playlist = text_overlay.build_overlay_stream(tl, tmp_path, 7.5)
    pngs = sorted(playlist.parent.glob("state_*.png"))
    assert len(pngs) == 1  # one static caption the whole clip
    return np.asarray(Image.open(pngs[0]).convert("RGBA"))


def test_caption_uses_the_clip_text_style(tmp_path):
    (tmp_path / "a").mkdir()
    default = _caption_png(tmp_path / "a")
    ys = np.nonzero(default[..., 3] > 200)[0]
    assert 0.36 * 1920 < ys.min() < 0.42 * 1920  # upper-middle safe zone
    solid = default[default[..., 3] > 250][:, :3]
    assert (solid.min(axis=1) > 200).mean() > 0.5  # white by default
    (tmp_path / "b").mkdir()
    styled = _caption_png(tmp_path / "b", {"size": 110, "color": "#ff0000"})
    red = styled[styled[..., 3] > 250][:, :3]
    assert ((red[:, 0] > 200) & (red[:, 1] < 60)).mean() > 0.5
    height = lambda a: np.ptp(np.nonzero(a[..., 3] > 200)[0])
    assert height(styled) > height(default)  # bigger size -> taller block


def test_style_endpoint_edits_the_caption_via_the_clean_base(media, tmp_path, monkeypatch):  # noqa: F811
    from clips_api import ClipOut, ClipsOut, TextStyleOut, TypeOut
    from main import app

    _d, video, _ = media
    monkeypatch.delenv("HYPE_CUT_SFX", raising=False)
    monkeypatch.setattr(config, "WORKSPACE_DIR", tmp_path)
    c_dir = tmp_path / "job1" / "clips" / "cta_01"
    c_dir.mkdir(parents=True)
    tl = _timeline(video, []).model_copy(update={
        "template": "pov_concert_cut", "style_preset": "cta_center", "lyrics": [],
        "overlay_hook": {"text": cta_engine.CTA_CAPTIONS[0], "start": 0.0, "end": 2.8, "y_pos": 0.38}})
    tl = Timeline.model_validate(tl.model_dump())
    (c_dir / "timeline.json").write_text(tl.model_dump_json())
    renderer.render_timeline(tl, str(c_dir))
    before = (c_dir / "overlay" / "state_000.png").read_bytes()
    clip = ClipOut(clip_id="cta_01", type="cta", video_url="/x", start=1, end=3.8, duration=2.8, style="cta_center",
                   text_style=TextStyleOut(font_family=system_fonts.DEFAULT_FAMILY, size=72, color="#ffffff"),
                   description="d", lyrics=[], caption=cta_engine.CTA_CAPTIONS[0])
    (tmp_path / "job1" / "clips.json").write_text(
        ClipsOut(job_id="job1", types=[TypeOut(id="cta", label="Call to Action")], clips=[clip]).model_dump_json())

    calls = []
    real = renderer.render_timeline
    monkeypatch.setattr(renderer, "render_timeline", lambda *a, **k: calls.append(1) or real(*a, **k))
    r = TestClient(app).post("/api/jobs/job1/clips/cta_01/style", json={
        "font_family": system_fonts.DEFAULT_FAMILY, "size": 90, "color": "#ffcc00", "caption": "Ne vedem la vară!"})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["caption"] == "Ne vedem la vară!" and out["version"] == 2 and out["text_style"]["size"] == 90
    assert not calls  # re-styled over base_clean.mp4, no full render
    saved = Timeline.model_validate_json((c_dir / "timeline.json").read_text())
    assert saved.overlay_hook.text == "Ne vedem la vară!" and saved.lyrics == []
    assert (c_dir / "overlay" / "state_000.png").read_bytes() != before
    assert json.loads((c_dir / "text_style.json").read_text())["color"] == "#ffcc00"
    # empty caption is refused; omitting it keeps the current one
    assert TestClient(app).post("/api/jobs/job1/clips/cta_01/style", json={
        "font_family": system_fonts.DEFAULT_FAMILY, "size": 90, "color": "#ffcc00", "caption": "  "}).status_code == 400
    r = TestClient(app).post("/api/jobs/job1/clips/cta_01/style", json={
        "font_family": system_fonts.DEFAULT_FAMILY, "size": 80, "color": "#ffffff"})
    assert r.json()["caption"] == "Ne vedem la vară!"
