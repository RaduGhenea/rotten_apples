import io
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import config
import fixtures
import main
from schemas import RawShot, VideoMeta
from services import audio_analyzer, gemini_ranker, ingest, renderer, visual_segmenter


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    # Mock heavy media stages so API contract tests run fast without committing video files.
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
        lambda *_a, **_k: [RawShot.model_validate(s.model_dump()) for s in fixtures.load_shots().shots],
    )
    monkeypatch.setattr(gemini_ranker, "rank_shots", lambda *_a, **_k: fixtures.load_shots())

    def _fake_render(_timeline, job_dir: str) -> str:
        out = Path(job_dir) / "output.mp4"
        out.write_bytes(b"")
        return str(out)

    monkeypatch.setattr(renderer, "render_timeline", _fake_render)
    return TestClient(main.app)


@pytest.fixture
def job(client):
    r = client.post(
        "/api/jobs",
        files={"video": ("x.mp4", io.BytesIO(b"fake"), "video/mp4")},
        data={"template": "pov_concert_cut", "artist_prompt": "crowd"},
    )
    assert r.status_code == 200
    job_id = r.json()["job_id"]
    yield job_id
    shutil.rmtree(config.job_dir(job_id), ignore_errors=True)


def test_full_flow(client, job):
    assert client.get(f"/api/jobs/{job}/status").json()["stage"] == "done"
    res = client.get(f"/api/jobs/{job}/result").json()
    assert res["timeline"]["job_id"] == job
    assert res["video_url"] == f"/static/{job}/output.mp4"

    r = client.post(f"/api/jobs/{job}/reedit", json={"prompt": "faster cuts"})
    assert r.status_code == 200
    assert len(r.json()["timeline"]["clips"]) > len(res["timeline"]["clips"])
    assert client.get(f"/api/jobs/{job}/export/json").status_code == 200


def test_reedit_blocked_until_done(client, job):
    (config.job_dir(job) / "status.json").write_text('{"stage": "vision", "progress": 40}')
    assert client.post(f"/api/jobs/{job}/reedit", json={"prompt": "x"}).status_code == 409
    assert client.get(f"/api/jobs/{job}/result").status_code == 409


def test_unknown_job(client):
    assert client.get("/api/jobs/nope/status").status_code == 404
