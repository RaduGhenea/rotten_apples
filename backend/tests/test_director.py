import pytest

import config
import fixtures
from schemas import AudioAnalysis, EnergyWindow, Timeline
from services import director
from services.director import DirectorPick, EditPlan


@pytest.fixture(autouse=True)
def no_gemini(monkeypatch):
    """Default: no API key, so every test exercises the deterministic fallback."""
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")


@pytest.fixture
def audio():
    return fixtures.load_audio_analysis()


@pytest.fixture
def shots():
    return fixtures.load_shots()


def assert_valid(tl: Timeline, shots, lo=0.8, hi=1.8):
    by_id = {s.shot_id: s for s in shots.shots}
    assert tl.clips, "timeline has no clips"
    assert tl.clips[0].timeline_start == 0
    for prev, cur in zip(tl.clips, tl.clips[1:]):
        assert cur.timeline_start == prev.timeline_end, "slots must be contiguous"
        assert cur.shot_id != prev.shot_id, "no identical consecutive shots"
    for c in tl.clips:
        dur = c.timeline_end - c.timeline_start
        assert lo <= dur <= hi, dur
        assert c.out_sec - c.in_sec == pytest.approx(dur, abs=1e-3)
        shot = by_id[c.shot_id]
        assert shot.start - 1e-3 <= c.in_sec and c.out_sec <= shot.end + 1e-3
        assert c.crop_x == shot.subject_x_center
    assert tl.audio.end - tl.audio.start == pytest.approx(tl.clips[-1].timeline_end, abs=1e-3)


def test_generate_fallback(audio, shots):
    tl = director.generate_timeline(audio, shots, "pov_concert_cut", job_id="j1")
    assert_valid(tl, shots)
    assert tl.job_id == "j1"
    assert tl.audio.start == audio.beats[0]  # snapped to the first beat
    assert tl.overlay_hook and tl.overlay_hook.text
    assert tl.lyrics == []
    assert tl.ai_disclosure_badge


def test_generate_kinetic_lyrics_are_timeline_relative(audio, shots):
    tl = director.generate_timeline(audio, shots, "kinetic_lyrics")
    assert tl.lyrics
    assert tl.lyrics[0].text.startswith("came")  # word starting just before the first beat is kept
    assert all(0 <= l.start < l.end <= tl.audio.end - tl.audio.start for l in tl.lyrics)


def test_generate_uses_master_audio(audio, shots):
    tl = director.generate_timeline(audio, shots, "pov_concert_cut", audio_source="master_audio.wav")
    assert tl.audio.source_file == "master_audio.wav"
    assert all(c.source_file == "source.mp4" for c in tl.clips)


def test_generate_with_gemini_repairs_bad_picks(monkeypatch, audio, shots):
    pick = DirectorPick(shot_ids=["s_002", "s_002", "nope", "s_003"], hook_text="  front row energy  ")
    monkeypatch.setattr(director, "_ask_gemini", lambda *a, **k: pick)
    tl = director.generate_timeline(audio, shots, "pov_concert_cut")
    assert_valid(tl, shots)
    assert tl.clips[0].shot_id == "s_002"
    assert tl.overlay_hook.text == "front row energy"


def test_generate_without_beats_uses_uniform_grid(shots):
    audio = AudioAnalysis(duration=60, bpm=0, beats=[], best_window=EnergyWindow(start=10, end=22, energy_score=0.5))
    tl = director.generate_timeline(audio, shots, "pov_concert_cut")
    assert_valid(tl, shots)
    assert tl.audio.start == 10


def test_mutate_fallback_faster_and_crowd(audio, shots):
    tl = director.generate_timeline(audio, shots, "pov_concert_cut")
    new = director.mutate_timeline(tl, shots, "faster cuts, more crowd shots", audio=audio)
    assert_valid(new, shots, lo=0.4, hi=2.5)
    assert len(new.clips) > len(tl.clips)
    crowd = sum("crowd" in c.tags for c in new.clips)
    assert crowd > sum("crowd" in c.tags for c in tl.clips)
    assert new.overlay_hook == tl.overlay_hook


def test_mutate_fallback_slower(audio, shots):
    tl = director.generate_timeline(audio, shots, "pov_concert_cut")
    new = director.mutate_timeline(tl, shots, "slow it down", audio=audio)
    assert_valid(new, shots, lo=0.4, hi=2.5)
    assert len(new.clips) < len(tl.clips)


def test_mutate_fallback_hook_text(audio, shots):
    tl = director.generate_timeline(audio, shots, "pov_concert_cut")
    new = director.mutate_timeline(tl, shots, 'change caption to "best night ever"', audio=audio)
    assert new.overlay_hook.text == "best night ever"
    removed = director.mutate_timeline(tl, shots, "remove the caption", audio=audio)
    assert removed.overlay_hook is None
    assert [c.shot_id for c in removed.clips] == [c.shot_id for c in tl.clips]


def test_mutate_with_gemini_plan(monkeypatch, audio, shots):
    tl = director.generate_timeline(audio, shots, "pov_concert_cut")
    plan = EditPlan(pace="slower", shot_ids=["s_003", "s_001"], hook_action="replace", hook_text="new hook")
    monkeypatch.setattr(director, "_ask_gemini", lambda *a, **k: plan)
    new = director.mutate_timeline(tl, shots, "whatever", audio=audio)
    assert_valid(new, shots, lo=0.4, hi=2.5)
    assert [c.shot_id for c in new.clips][:2] == ["s_003", "s_001"]
    assert new.overlay_hook.text == "new hook"
    assert new.template == tl.template


def test_mutate_without_audio_is_noop(shots):
    tl = fixtures.load_timeline()
    assert director.mutate_timeline(tl, shots, "faster") == tl


def test_reused_long_shot_uses_different_moments(audio):
    from schemas import Shot, ShotsResult

    one_take = ShotsResult(
        video_width=1920, video_height=1080, fps=30,
        shots=[
            Shot(shot_id="s_000", start=0, end=60, sharpness=1, motion=1, keyframe_path="k.jpg", composite_score=0.9),
            Shot(shot_id="s_001", start=60, end=62, sharpness=1, motion=1, keyframe_path="k.jpg", composite_score=0.5),
        ],
    )
    tl = director.generate_timeline(audio, one_take, "pov_concert_cut")
    long_take = [c.in_sec for c in tl.clips if c.shot_id == "s_000"]
    assert len(long_take) > 1
    assert len(set(long_take)) == len(long_take), "each reuse of a long take shows a different moment"


def test_thinking_config_matches_model(monkeypatch):
    from google.genai import types

    monkeypatch.setattr(config, "GEMINI_MODEL", "gemini-2.5-flash")
    assert director._thinking_off(types).thinking_budget == 0
    monkeypatch.setattr(config, "GEMINI_MODEL", "gemini-3.5-flash-lite")
    assert director._thinking_off(types).thinking_level is not None


def test_no_shots_raises_instead_of_looping(audio):
    from schemas import ShotsResult

    empty = ShotsResult(video_width=1920, video_height=1080, fps=30, shots=[])
    with pytest.raises(ValueError, match="No usable shots"):
        director.generate_timeline(audio, empty, "pov_concert_cut")
    with pytest.raises(ValueError, match="No usable shots"):
        director._fit_sequence(["s_001"], [], 5)


def test_cuts_never_run_past_their_shot(audio):
    from schemas import Shot, ShotsResult

    # Shots shorter than a slot, the last one ending exactly at the end of the video.
    short = ShotsResult(
        video_width=1920, video_height=1080, fps=30,
        shots=[
            Shot(shot_id=f"s_{i:03d}", start=i * 0.5, end=i * 0.5 + 0.5, sharpness=1, motion=1,
                 keyframe_path="k.jpg", composite_score=1 - i / 10)
            for i in range(6)
        ],
    )
    tl = director.generate_timeline(audio, short, "pov_concert_cut")
    by_id = {s.shot_id: s for s in short.shots}
    for c in tl.clips:
        assert c.in_sec >= 0
        assert c.out_sec <= max(by_id[c.shot_id].end, c.out_sec - c.in_sec) + 1e-3
        assert c.out_sec <= 3.0 + 1e-3, "never past the end of the video (last shot ends at 3.0)"


def test_duplicate_beats_do_not_create_zero_length_cuts(shots):
    beats = [10 + 0.5 * i for i in range(20)]
    audio = AudioAnalysis(duration=60, bpm=120, beats=sorted(beats + beats[:10]),
                          best_window=EnergyWindow(start=10, end=20, energy_score=0.5))
    tl = director.generate_timeline(audio, shots, "pov_concert_cut")
    assert all(c.timeline_end - c.timeline_start > 0.1 for c in tl.clips)


def test_fallback_caption_with_colon(audio, shots):
    tl = director.generate_timeline(audio, shots, "pov_concert_cut")
    new = director.mutate_timeline(tl, shots, "caption: best night ever", audio=audio)
    assert new.overlay_hook.text == "best night ever"
