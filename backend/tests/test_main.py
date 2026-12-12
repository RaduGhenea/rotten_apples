"""Orchestrator robustness (Dev 3): atomic state files, restart recovery, guards."""

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import config
import main
from schemas import JobStatus


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WORKSPACE_DIR", tmp_path)
    return tmp_path


def make_job(workspace, job_id, stage):
    d = workspace / job_id
    d.mkdir()
    main._set_status(job_id, stage, 50)
    return d


def test_set_status_is_atomic_and_leaves_no_temp_files(workspace):
    d = make_job(workspace, "job1", "vision")
    main._set_status("job1", "director", 65)
    assert JobStatus.model_validate_json((d / "status.json").read_text()).stage == "director"
    assert [p.name for p in d.iterdir()] == ["status.json"]


def test_restart_marks_unfinished_jobs_as_error(workspace):
    make_job(workspace, "running", "audio")
    make_job(workspace, "finished", "done")
    main._recover_interrupted_jobs()
    running = JobStatus.model_validate_json((workspace / "running" / "status.json").read_text())
    assert running.stage == "error" and "restart" in running.error
    finished = JobStatus.model_validate_json((workspace / "finished" / "status.json").read_text())
    assert finished.stage == "done"


def test_export_blocked_until_done(workspace):
    make_job(workspace, "job2", "render")
    client = TestClient(main.app)
    assert client.get("/api/jobs/job2/export/json").status_code == 409


@pytest.mark.parametrize("bad_id", ["..", ".", "a/b", "x" * 65])
def test_job_id_cannot_escape_workspace(workspace, bad_id):
    with pytest.raises(HTTPException) as exc:
        main._job_dir(bad_id)
    assert exc.value.status_code == 404
