"""Lossless speedups: same frames / audio / renders as before, just faster or bounded."""

import hashlib
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from schemas import Clip, Shot, Timeline, TimelineAudio
from services import audio_io, footage_map, frame_reader, moment_picker, renderer, system_resources, timing


@pytest.fixture(scope="module")
def video(tmp_path_factory) -> Path:
    """6 s, 15 fps test pattern with a moving frame counter + a tone (keyframe every 2 s)."""
    path = tmp_path_factory.mktemp("media") / "clip.mp4"
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
           "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=15:duration=6",
           "-f", "lavfi", "-i", "sine=frequency=440:duration=6",
           "-c:v", "libx264", "-g", "30", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)]
    subprocess.run(cmd, check=True)
    return path


def _md5(frame) -> str | None:
    return None if frame is None else hashlib.md5(frame.tobytes()).hexdigest()


def test_forward_reader_returns_the_frames_a_seek_returns(video):
    rng = np.random.default_rng(1)
    times = list(rng.uniform(0, 6.5, 60)) + [0.0, 0.0333, 2.0, 5.99, 7.5]  # unsorted, repeats, past the end
    cap = cv2.VideoCapture(str(video))
    expected = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        expected.append(_md5(frame) if ok else None)
    cap.release()
    got = [None] * len(times)
    order = []
    for i, frame in frame_reader.read_frames(str(video), times):
        got[i] = _md5(frame)
        order.append(times[i])
    assert got == expected
    assert order == sorted(order)


def test_shot_quality_samples_match_seek_based_sampling(video):
    shots = [Shot(shot_id=f"s{k}", start=k * 1.5, end=k * 1.5 + 1.5, sharpness=1, motion=1, keyframe_path="")
             for k in range(4)]
    got = moment_picker.sample_shots(video, shots)

    cap = cv2.VideoCapture(str(video))  # the previous implementation, inline
    for shot in shots:
        prev, samples = None, []
        for t in np.arange(shot.start, shot.end, 1.0 / moment_picker.SAMPLE_FPS):
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            small = cv2.resize(frame, (moment_picker.ANALYSIS_WIDTH, max(1, round(h * moment_picker.ANALYSIS_WIDTH / w))))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            luma, score = moment_picker._frame_score(gray, prev)
            samples.append(moment_picker.Sample(round(float(t), 3), round(luma, 1), round(score, 4)))
            prev = gray
        assert got[shot.shot_id] == samples
    cap.release()


def test_audio_is_decoded_once_and_matches_librosa(video, tmp_path):
    import librosa

    wav = tmp_path / "audio.wav"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-ac", "1", "-ar", "22050", str(wav)],
                   check=True)
    audio_io.clear()
    for sr, mono in ((22050, True), (16000, True), (11025, True), (44100, False)):
        a, sr_a = audio_io.load(wav, sr=sr, mono=mono)
        b, sr_b = librosa.load(str(wav), sr=sr, mono=mono)
        assert sr_a == sr_b and np.array_equal(a, b)
    calls = []
    real = librosa.load
    try:
        librosa.load = lambda *a, **k: calls.append(1) or real(*a, **k)
        audio_io.load(wav, sr=16000)
        audio_io.load(wav, sr=22050)
    finally:
        librosa.load = real
    assert calls == []  # served from memory


def test_two_stage_render_gives_identical_frames(video, tmp_path, monkeypatch):
    clips, cursor = [], 0.0
    for k in range(10):  # ten rapid 0.2 s cuts, one with a punch-in
        dur = 0.2
        cid = f"c_{k:02d}" + ("_punch118" if k == 4 else "")
        clips.append(Clip(clip_id=cid, shot_id="s", source_file=str(video), in_sec=0.37 * k, out_sec=0.37 * k + dur,
                          timeline_start=cursor, timeline_end=cursor + dur, crop_x=0.3))
        cursor += dur
    tl = Timeline(job_id="j", template="kinetic_lyric", audio=TimelineAudio(source_file=str(video), start=1.0,
                  end=1.0 + cursor), clips=clips)
    frames = {}
    for name, limit in (("direct", 99), ("two_stage", 4)):
        out = tmp_path / name
        out.mkdir()
        monkeypatch.setattr(renderer, "MAX_DIRECT_INPUTS", limit)
        monkeypatch.setattr(renderer, "_direct_input_limit", lambda sources, limit=limit: limit)
        renderer.render_timeline(tl, str(out))
        md5 = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out / "output.mp4"), "-map", "0:v", "-f", "framemd5",
                              "-"], capture_output=True, text=True, check=True).stdout
        frames[name] = [ln.rsplit(",", 1)[-1].strip() for ln in md5.splitlines() if not ln.startswith("#")]
        assert not list(out.glob(".segments.*"))  # scratch cleaned up
    assert len(frames["direct"]) == 60
    assert frames["direct"] == frames["two_stage"]


def test_render_workers_follow_memory():
    assert system_resources.render_workers(8, 8) == 1
    assert system_resources.render_workers(16, 10) == 1
    assert system_resources.render_workers(18, 10) == 1
    assert system_resources.render_workers(32, 10) == 2
    assert system_resources.render_workers(64, 2) == 1
    assert system_resources.render_workers(None, 10) == 1 or system_resources.total_memory_gb() is not None


def test_torch_device_prefers_cuda_then_mps(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert system_resources.torch_device() == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert system_resources.torch_device() == "mps"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert system_resources.torch_device() == "cpu"
    assert system_resources.is_device_failure(RuntimeError("CUDA out of memory. Tried to allocate 2 GiB"))
    assert not system_resources.is_device_failure(ValueError("bad lyrics"))


def test_gemini_vision_batches_run_concurrently(monkeypatch, tmp_path):
    from google import genai

    import config

    in_flight, peak, lock = [0], [0], threading.Lock()

    class FakeModels:
        def generate_content(self, model, contents, config):
            with lock:
                in_flight[0] += 1
                peak[0] = max(peak[0], in_flight[0])
            time.sleep(0.2)
            with lock:
                in_flight[0] -= 1
            ids = [c.split(": ", 1)[1] for c in contents if isinstance(c, str) and c.startswith("shot_id: ")]
            batch = footage_map._GeminiBatch(shots=[footage_map._GeminiShot(
                shot_id=i, description="singer", subject="singer", singing_visible=False, shot_size="wide",
                artist_visible=True, mood="", lighting="", energy=5) for i in ids])
            return type("R", (), {"parsed": batch, "text": ""})()

    class FakeClient:
        def __init__(self, **kw):
            self.models = FakeModels()

    monkeypatch.setattr(genai, "Client", FakeClient)
    monkeypatch.setattr(config, "GEMINI_API_KEY", "k")
    img = tmp_path / "f.jpg"
    cv2.imwrite(str(img), np.zeros((10, 10, 3), np.uint8))
    items = [(Shot(shot_id=f"s{k}", start=k, end=k + 1, sharpness=1, motion=1, keyframe_path=""), img)
             for k in range(32)]
    t0 = time.perf_counter()
    out = footage_map._describe_gemini(items)
    elapsed = time.perf_counter() - t0
    assert len(out) == 32 and all(i.artist_visible and i.shot_size == "wide" for i in out.values())
    assert peak[0] == footage_map.GEMINI_WORKERS and elapsed < 0.6  # 4 batches at once, not 0.8 s in a row


def test_stage_timings_accumulate(tmp_path):
    with timing.stage(tmp_path, "render"):
        pass
    timing.add(tmp_path, "render", 1.5)
    timing.add(tmp_path, "audio", 2.0)
    stages = timing.load(tmp_path)
    assert stages["render"] >= 1.5 and stages["audio"] == 2.0
    assert "sum" in timing.format_table(stages)
    timing.set_wall(tmp_path, 3.0)
    timing.add(tmp_path, "audio", 1.0)  # later stages keep the recorded wall time
    assert timing.wall(tmp_path) == 3.0 and timing.load(tmp_path)["audio"] == 3.0
    assert "wall" in timing.format_table(timing.load(tmp_path), timing.wall(tmp_path))
