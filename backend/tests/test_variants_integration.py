"""Integration tests for 5-variant generation, kinetic ASS, missing-dep resilience, and stage errors."""

from __future__ import annotations

import builtins
import io
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import config
import fixtures
import main
from schemas import AudioAnalysis, EnergyWindow, RawShot, Shot, ShotsResult, VideoMeta
from services import audio_analyzer, director, gemini_ranker, ingest, renderer, visual_segmenter


def _shots_with_long_take() -> ShotsResult:
    base = fixtures.load_shots()
    long_shot = Shot(
        shot_id="s_long",
        start=100.0,
        end=109.5,  # 9.5s native take -> eligible for 7-8s long_take_pov
        sharpness=0.88,
        motion=0.79,
        tags=["artist_closeup", "stage_lights"],
        visual_energy=9.1,
        subject_x_center=0.48,
        composite_score=0.91,
        keyframe_path="keyframes/s_001.jpg",
    )
    return ShotsResult(
        video_width=base.video_width,
        video_height=base.video_height,
        fps=base.fps,
        shots=[long_shot, *base.shots],
    )


def test_five_variants_structure_and_distinctness(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    audio = fixtures.load_audio_analysis()
    shots = _shots_with_long_take()

    specs = director.generate_variants(audio=audio, shots=shots, user_prompt="crowd and fire", job_id="j5")
    assert len(specs) == 5

    types = [s.variant_type for s in specs]
    assert types == ["beat_cut", "beat_cut", "kinetic_lyric", "kinetic_lyric", "long_take_pov"]

    b1, b2, k1, k2, lt = specs
    # Beat-cut variants must have distinct shot sequences and distinct hooks
    assert [c.shot_id for c in b1.timeline.clips] != [c.shot_id for c in b2.timeline.clips]
    assert b1.timeline.overlay_hook and b2.timeline.overlay_hook
    assert b1.timeline.overlay_hook.text != b2.timeline.overlay_hook.text

    # Kinetic variants must have lyrics, distinct style presets, and distinct shot sequences
    assert k1.style_preset != k2.style_preset
    assert k1.timeline.lyrics and k2.timeline.lyrics
    assert [c.shot_id for c in k1.timeline.clips] != [c.shot_id for c in k2.timeline.clips]

    # Long-take POV must be strictly 1 continuous uncut clip of 7.0..8.0s
    assert len(lt.timeline.clips) == 1
    dur = lt.timeline.clips[0].out_sec - lt.timeline.clips[0].in_sec
    assert 7.0 <= dur <= 8.0
    assert lt.warning is None
    assert lt.timeline.overlay_hook and lt.timeline.overlay_hook.text


def test_long_take_fallback_when_no_7s_shot_exists(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    audio = fixtures.load_audio_analysis()
    short_shots = fixtures.load_shots()  # all fixture shots are 2.0s

    specs = director.generate_variants(audio=audio, shots=short_shots, job_id="short")
    lt = specs[4]
    assert lt.variant_type == "long_take_pov"
    assert len(lt.timeline.clips) == 1  # still strictly 1 uncut shot
    assert lt.warning and "7.0s" in lt.warning


def test_kinetic_instrumental_fallback_and_overlay_presets(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    instrumental_audio = AudioAnalysis(
        duration=90.0,
        bpm=125.0,
        beats=[round(0.48 * i, 3) for i in range(180)],
        best_window=EnergyWindow(start=20.0, end=32.5, energy_score=0.85),
        words=[],  # empty Whisper result / instrumental
    )
    shots = _shots_with_long_take()
    specs = director.generate_variants(audio=instrumental_audio, shots=shots, job_id="inst")
    k1, k2 = specs[2], specs[3]
    assert k1.timeline.lyrics and k2.timeline.lyrics
    assert k1.warning and "beat-synced kinetic phrases" in k1.warning

    # Text is drawn as PNG overlays (services/text_overlay.py). The word being sung is only
    # coloured when the highlight is on: then electric cyan in the cyan_pop variant and gold in
    # the gold_center variant (their own colours); off (the default) every word is white.
    import json

    from PIL import Image

    from services import text_overlay

    def accent_pixels(spec, out_dir: Path, colour, highlight: bool = True) -> int:
        out_dir.mkdir()
        if highlight:
            (out_dir / "text_style.json").write_text(json.dumps({"highlight_enabled": True}))
        total = spec.timeline.clips[-1].timeline_end
        assert text_overlay.build_overlay_stream(spec.timeline, out_dir, total) is not None
        count = 0
        for png in (out_dir / "overlay").glob("*.png"):
            img = Image.open(png).convert("RGBA")
            count += sum(1 for px in img.getdata() if px[3] == 255 and all(abs(px[i] - colour[i]) < 30 for i in range(3)))
        return count

    assert accent_pixels(k1, tmp_path / "k1", text_overlay.CYAN) > 0
    assert accent_pixels(k2, tmp_path / "k2", text_overlay.GOLD) > 0
    assert accent_pixels(k1, tmp_path / "k1b", text_overlay.GOLD) == 0
    assert accent_pixels(k1, tmp_path / "k1_off", text_overlay.CYAN, highlight=False) == 0
    assert accent_pixels(k2, tmp_path / "k2_off", text_overlay.GOLD, highlight=False) == 0


def test_whisper_missing_import_graceful_fallback(monkeypatch, tmp_path: Path):
    import numpy as np
    import wave

    wav_path = tmp_path / "sample.wav"
    sr = 22050
    t = np.linspace(0.0, 4.0, sr * 4, endpoint=False)
    pcm = (0.35 * np.sin(2 * np.pi * 220.0 * t) * 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    monkeypatch.setattr(audio_analyzer, "_WHISPER_MODEL", None)
    monkeypatch.setattr(audio_analyzer, "_WHISPER_UNAVAILABLE", False)

    real_import = builtins.__import__

    def _block_whisper(name, *args, **kwargs):
        if name == "faster_whisper" or name.startswith("faster_whisper."):
            raise ImportError("No module named 'faster_whisper'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_whisper)
    res = audio_analyzer.analyze_audio(str(wav_path), extract_lyrics=True)
    assert res.words == []
    assert any("faster-whisper not installed" in w for w in res.warnings)


def test_api_five_variants_and_failure_reporting(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    shots = _shots_with_long_take()

    monkeypatch.setattr(
        ingest,
        "make_proxy",
        lambda *_a, **_k: VideoMeta(width=1920, height=1080, fps=30.0, duration=120.0),
    )
    monkeypatch.setattr(ingest, "extract_audio", lambda *_a, **_k: None)
    monkeypatch.setattr(audio_analyzer, "analyze_audio", lambda *_a, **_k: fixtures.load_audio_analysis())
    monkeypatch.setattr(
        visual_segmenter,
        "segment_video",
        lambda *_a, **_k: [RawShot.model_validate(s.model_dump()) for s in shots.shots],
    )
    monkeypatch.setattr(gemini_ranker, "rank_shots", lambda *_a, **_k: shots)

    def _fake_render(_timeline, job_dir: str) -> str:
        out = Path(job_dir) / "output.mp4"
        out.write_bytes(b"fake_mp4")
        return str(out)

    monkeypatch.setattr(renderer, "render_timeline", _fake_render)
    client = TestClient(main.app)

    r = client.post(
        "/api/jobs",
        files={"video": ("x.mp4", io.BytesIO(b"fake"), "video/mp4")},
        data={"template": "pov_concert_cut", "artist_prompt": "crowd"},
    )
    assert r.status_code == 200
    job_id = r.json()["job_id"]
    try:
        st = client.get(f"/api/jobs/{job_id}/status").json()
        assert st["stage"] == "done"
        res = client.get(f"/api/jobs/{job_id}/result").json()
        assert len(res["variants"]) == 5

        # Per-variant export & re-edit
        for v in res["variants"]:
            vid = v["variant_id"]
            assert client.get(f"/api/jobs/{job_id}/export/fcpxml?variant_id={vid}").status_code == 200
            assert client.get(f"/api/jobs/{job_id}/export/json?variant_id={vid}").status_code == 200
            assert client.get(f"/api/jobs/{job_id}/export/mp4?variant_id={vid}").status_code == 200

        re_res = client.post(
            f"/api/jobs/{job_id}/reedit",
            json={"prompt": 'change quote to "unforgettable night"', "variant_id": "v5_long_take_pov"},
        )
        assert re_res.status_code == 200
        v5 = next(v for v in re_res.json()["variants"] if v["variant_id"] == "v5_long_take_pov")
        assert len(v5["timeline"]["clips"]) == 1
        assert v5["timeline"]["overlay_hook"]["text"] == "unforgettable night"
    finally:
        shutil.rmtree(config.job_dir(job_id), ignore_errors=True)

    # Now verify structured stage failure reporting when audio step throws
    def _boom(*_a, **_k):
        raise RuntimeError("Simulated audio decode failure")

    monkeypatch.setattr(audio_analyzer, "analyze_audio", _boom)
    r2 = client.post(
        "/api/jobs",
        files={"video": ("x.mp4", io.BytesIO(b"fake"), "video/mp4")},
        data={"template": "pov_concert_cut"},
    )
    job_id_2 = r2.json()["job_id"]
    try:
        st2 = client.get(f"/api/jobs/{job_id_2}/status").json()
        assert st2["stage"] == "failed"
        assert st2["error_stage"] == "audio"
        assert "Simulated audio decode failure" in st2["error_message"]
    finally:
        shutil.rmtree(config.job_dir(job_id_2), ignore_errors=True)
