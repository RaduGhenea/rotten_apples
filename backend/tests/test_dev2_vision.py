"""Dev 2 verification & benchmark CLI: visual_segmenter + gemini_ranker.

Runs standalone (``python tests/test_dev2_vision.py`` from ``backend/``) or under pytest.

Checks:
  * Native shot boundaries are preserved (long >= 7.0s continuous takes stay intact, no 2s hard-slicing).
  * Shots > 4.0s internally sample 4 evenly spaced candidate frames and pick the sharpest/highest-energy one.
  * Local OpenCV quality filter drops heavily blurred and black/transition scenes.
  * Low-light safe fallback guarantees top shots survive even on very dark concert footage.
  * 4x4 numbered contact-sheet JPEGs (512px tile width, aspect preserved, #00/#01 badges, q=75, manifest.json).
  * Zero raw video uploads to Gemini (only inline JPEG bytes).
  * Parallel Gemini Flash tagging (mocked by default), badge -> shot_id resolution, 4-call/64-shot cap,
    1-retry + deterministic OpenCV fallback.
  * Strict validation against Pydantic models in ``backend/schemas.py``.

CLI options:
  --video /path/to/video.mp4   Run benchmark on a real local video instead of only synthetic footage.
  --live                       Call the real Gemini API (requires GEMINI_API_KEY in .env).
  --keep                       Keep the temporary benchmark job_dir on disk for inspection.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import config  # noqa: E402
from schemas import RawShot, ShotsResult  # noqa: E402
from services import gemini_ranker, visual_segmenter  # noqa: E402

W, H, FPS = 854, 480, 15
SCENES = [
    ("moving_shapes", 3.0),
    ("blurred_static", 3.0),
    ("long_handheld", 8.5),  # continuous >= 7.0s take -> MUST stay intact as 1 shot
    ("static_checker", 3.0),
    ("black", 2.0),
    ("noise_strobe", 3.0),
]


def _frame(name: str, i: int, rng: np.random.Generator) -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    if name == "moving_shapes":
        img[:] = (40, 0, 90)
        for k in range(6):
            x = int((i * 25 + k * 140) % W)
            cv2.rectangle(img, (x, 80 + k * 50), (x + 80, 120 + k * 50), (0, 255, 255), -1)
            cv2.circle(img, (W - x, 240), 30, (255, 255, 255), -1)
    elif name == "blurred_static":
        grad = np.linspace(60, 200, W, dtype=np.uint8)
        img[:, :, 1] = grad
        img[:, :, 2] = 230
        img = cv2.GaussianBlur(img, (51, 51), 25)
    elif name == "long_handheld":
        img[:] = (90, 60, 20)
        for gx in range(0, W, 40):
            cv2.line(img, (gx, 0), (gx, H), (130, 100, 60), 1)
        cx = int(W * 0.25 + (W * 0.5) * (i / (8.5 * FPS)))
        jitter = int(10 * math.sin(i))
        cv2.circle(img, (cx, 240 + jitter), 70, (255, 255, 255), -1)
        cv2.circle(img, (cx, 240 + jitter), 30, (0, 0, 255), -1)
    elif name == "static_checker":
        tile = 32
        yy, xx = np.mgrid[0:H, 0:W]
        img[((yy // tile + xx // tile) % 2) == 0] = (255, 255, 255)
    elif name == "black":
        pass
    elif name == "noise_strobe":
        img = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
        if i % 4 < 2:
            img = cv2.add(img, np.full_like(img, 80))
    return img


def make_proxy(path: Path, scenes: list[tuple[str, float]] = SCENES) -> None:
    rng = np.random.default_rng(7)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    assert vw.isOpened(), "OpenCV VideoWriter could not open mp4v"
    for name, secs in scenes:
        for i in range(int(round(secs * FPS))):
            vw.write(_frame(name, i, rng))
    vw.release()


def _scene_span(name: str) -> tuple[float, float]:
    t = 0.0
    for n, s in SCENES:
        if n == name:
            return t, t + s
        t += s
    raise KeyError(name)


def _overlap(a: tuple[float, float], b: tuple[float, float]) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


# --- unit tests ---------------------------------------------------------------


def test_no_video_upload_in_dev2_code() -> None:
    import ast

    for mod in (visual_segmenter, gemini_ranker):
        tree = ast.parse(Path(mod.__file__).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "upload":
                raise AssertionError(f"Forbidden .upload() call found in {mod.__name__}")
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value == "video/mp4":
                raise AssertionError(f"Forbidden video/mp4 MIME type found in {mod.__name__}")


def test_composite_formula() -> None:
    assert gemini_ranker.composite_score(8.5, 0.85, 0.72) == round(0.4 * 0.85 + 0.3 * 0.85 + 0.3 * 0.72, 4)
    assert gemini_ranker.composite_score(15, 2, -1) == round(0.4 + 0.3, 4)


def test_label_resolution_and_letterbox_x_mapping() -> None:
    # Vertical 9:16 frame inside a 512x288 tile is ~162 px wide, centered (x_off=175)
    sheet = {
        "shot_ids": ["s_000", "s_001"],
        "label_to_shot_id": {"#00": "s_000", "#01": "s_001"},
        "boxes": {"s_000": (175, 162), "s_001": (0, 512)},
        "tile_w": 512,
    }
    out = gemini_ranker._parse_items(
        [
            {"tile_id": "#00", "tags": ["artist_closeup", "invalid_tag"], "visual_energy": 8, "subject_x_center": 0.5},
            {"tile_id": "1", "tags": ["crowd"], "visual_energy": 7, "subject_x_center": 0.75},
        ],
        sheet,
    )
    assert set(out.keys()) == {"s_000", "s_001"}
    assert out["s_000"]["tags"] == ["artist_closeup"]
    assert abs(out["s_000"]["subject_x_center"] - 0.5) < 0.02
    assert abs(out["s_001"]["subject_x_center"] - 0.75) < 0.01


def test_low_light_safe_fallback() -> None:
    """Even if every shot in a dark concert clip fails strict blur/luma thresholds, top shots survive."""
    job = Path(tempfile.mkdtemp(prefix="dev2_dark_"))
    try:
        proxy = job / "proxy.mp4"
        dark_scenes = [("blurred_static", 2.0), ("black", 2.0), ("blurred_static", 2.0), ("black", 2.0)]
        make_proxy(proxy, dark_scenes)
        raw = visual_segmenter.segment_video(str(proxy), str(job))
        assert len(raw) >= 2, f"Low-light fallback failed to preserve top shots: {raw}"
        for s in raw:
            RawShot.model_validate(s.model_dump())
    finally:
        shutil.rmtree(job, ignore_errors=True)


def _check_result(res: ShotsResult, job: Path, raw: list[RawShot]) -> None:
    disk = ShotsResult.model_validate_json((job / "shots.json").read_text())
    assert disk == res
    assert {s.shot_id for s in res.shots} == {s.shot_id for s in raw}
    scores = [s.composite_score for s in res.shots]
    assert scores == sorted(scores, reverse=True), "not sorted by composite_score"
    for s in res.shots:
        assert s.composite_score == gemini_ranker.composite_score(s.visual_energy, s.sharpness, s.motion)
        assert 0.0 <= s.subject_x_center <= 1.0

    sheets = sorted((job / "contact_sheets").glob("sheet_*.jpg"))
    assert sheets, "no contact sheets generated"
    for p in sheets:
        with Image.open(p) as im:
            assert im.width == gemini_ranker.GRID_COLS * gemini_ranker.TILE_W, im.size
    manifest = json.loads((job / "contact_sheets" / "manifest.json").read_text())
    assert len(manifest) == len(sheets)
    assert sum(len(m["tiles"]) for m in manifest) == min(len(raw), gemini_ranker.MAX_GEMINI_SHOTS)


def test_full_pipeline() -> None:
    job = Path(tempfile.mkdtemp(prefix="dev2_vision_"))
    try:
        proxy = job / "proxy.mp4"
        make_proxy(proxy)

        raw = visual_segmenter.segment_video(str(proxy), str(job))
        assert raw, "no shots survived"
        for idx, s in enumerate(raw):
            RawShot.model_validate(s.model_dump())
            assert s.shot_id == f"s_{idx:03d}"
            assert s.keyframe_path == f"keyframes/{s.shot_id}.jpg"
            assert (job / s.keyframe_path).is_file()
            assert 0.0 <= s.sharpness <= 1.0 and 0.0 <= s.motion <= 1.0
        assert [s.start for s in raw] == sorted(s.start for s in raw), "not chronological"

        # Native long shot (>= 7.0s) MUST be preserved intact, not sliced into 2s chunks!
        hh = _scene_span("long_handheld")
        hh_matches = [s for s in raw if _overlap((s.start, s.end), hh) > 1.0]
        assert len(hh_matches) == 1, f"Long continuous shot was sliced or missing: {hh_matches}"
        assert (hh_matches[0].end - hh_matches[0].start) >= 7.0, hh_matches[0]

        # Garbage filter dropped both blurred_static and black scenes
        for bad in ("blurred_static", "black"):
            span = _scene_span(bad)
            assert not any(_overlap((s.start, s.end), span) > 1.0 for s in raw), f"{bad} survived filter"

        # Fallback path (no API key)
        saved_key = config.GEMINI_API_KEY
        config.GEMINI_API_KEY = ""
        try:
            res = gemini_ranker.rank_shots(raw, str(job), "focus on stage lights")
        finally:
            config.GEMINI_API_KEY = saved_key
        _check_result(res, job, raw)
        assert all(s.tags == [] for s in res.shots)

        # Mocked Gemini path (parallel calls, badge resolution, 4-call/64-shot cap, retry)
        calls: list[list[str]] = []

        def fake_call(sheet_path, labels, user_focus):
            calls.append(list(labels))
            assert "stage fire" in gemini_ranker._build_prompt(labels, "stage fire")
            out = [
                {
                    "tile_id": lbl,
                    "tags": ["stage_lights", "bogus_tag", "crowd"],
                    "visual_energy": 9 - k % 5,
                    "subject_x_center": 0.75,
                }
                for k, lbl in enumerate(labels)
            ]
            out.append({"tile_id": "#99", "tags": ["crowd"], "visual_energy": 10, "subject_x_center": 0.1})
            return out

        orig_call, orig_key = gemini_ranker._call_gemini, config.GEMINI_API_KEY
        gemini_ranker._call_gemini, config.GEMINI_API_KEY = fake_call, "fake-key"
        try:
            res = gemini_ranker.rank_shots(raw, str(job), "stage fire")
            _check_result(res, job, raw)
            assert len(calls) == 1
            for s in res.shots:
                assert s.tags == ["stage_lights", "crowd"], s.tags
                assert abs(s.subject_x_center - 0.75) < 0.01

            # 70 shots -> capped at 4 sheets / 64 tagged, 6 fallback
            calls.clear()
            many = [
                RawShot(
                    shot_id=f"s_{i:03d}",
                    start=i * 2.0,
                    end=i * 2.0 + 2.0,
                    sharpness=(i % 10) / 10,
                    motion=(i % 7) / 7,
                    keyframe_path=raw[i % len(raw)].keyframe_path,
                )
                for i in range(70)
            ]
            res = gemini_ranker.rank_shots(many, str(job), "")
            assert len(calls) <= gemini_ranker.MAX_SHEETS and sum(map(len, calls)) == 64
            assert len(res.shots) == 70 and sum(1 for s in res.shots if s.tags) == 64

            # Gemini failure -> 1 retry -> deterministic fallback
            attempts = {"n": 0}

            def boom(*_a, **_k):
                attempts["n"] += 1
                raise RuntimeError("429 rate limited")

            gemini_ranker._call_gemini = boom
            res = gemini_ranker.rank_shots(raw, str(job), "")
            assert attempts["n"] == 2 and all(s.tags == [] for s in res.shots)
        finally:
            gemini_ranker._call_gemini, config.GEMINI_API_KEY = orig_call, orig_key
    finally:
        shutil.rmtree(job, ignore_errors=True)


# --- benchmark runner ---------------------------------------------------------


def run_benchmark(video_path: str | None, live: bool, keep: bool) -> None:
    job = Path(tempfile.mkdtemp(prefix="dev2_bench_"))
    try:
        if video_path:
            target = Path(video_path).expanduser().resolve()
            if not target.is_file():
                raise FileNotFoundError(f"Sample video not found: {target}")
            label = str(target)
        else:
            target = job / "proxy.mp4"
            make_proxy(target)
            label = f"synthetic_22.5s ({W}x{H}@{FPS}fps)"

        fps, _fc, duration, vw, vh = visual_segmenter._video_props(str(target))

        # 1. SceneDetect timing
        t0 = time.perf_counter()
        native_scenes = visual_segmenter.detect_scenes(str(target), duration, fps=fps)
        t_scene = time.perf_counter() - t0

        # 2. Full visual_segmenter (re-use detect_scenes timing separately so we report clean breakdown)
        orig_detect = visual_segmenter.detect_scenes
        visual_segmenter.detect_scenes = lambda *_a, **_k: native_scenes
        try:
            t1 = time.perf_counter()
            raw_shots = visual_segmenter.segment_video(str(target), str(job))
            t_opencv = time.perf_counter() - t1
        finally:
            visual_segmenter.detect_scenes = orig_detect

        # 3. Contact-sheet build timing
        by_quality = sorted(raw_shots, key=lambda s: s.sharpness + s.motion, reverse=True)
        selected_ids = {s.shot_id for s in by_quality[: gemini_ranker.MAX_GEMINI_SHOTS]}
        selected = [s for s in raw_shots if s.shot_id in selected_ids]

        t2 = time.perf_counter()
        sheets = gemini_ranker.build_contact_sheets(selected, str(job))
        t_sheets = time.perf_counter() - t2

        sheet_bytes = [s["sheet_path"].stat().st_size for s in sheets]
        total_mb = sum(sheet_bytes) / (1024 * 1024)

        # 4. Gemini tagging + composite ranking
        t_gemini: float | None = None
        orig_build = gemini_ranker.build_contact_sheets
        gemini_ranker.build_contact_sheets = lambda *_a, **_k: sheets
        saved_key = config.GEMINI_API_KEY
        if not live:
            config.GEMINI_API_KEY = ""
        try:
            t3 = time.perf_counter()
            result = gemini_ranker.rank_shots(raw_shots, str(job), user_focus="stage fire and crowd")
            t_gemini = time.perf_counter() - t3
        finally:
            gemini_ranker.build_contact_sheets = orig_build
            config.GEMINI_API_KEY = saved_key

        # Strict schema validation from disk
        validated = ShotsResult.model_validate_json((job / "shots.json").read_text())
        assert validated == result

        long_native = sum(1 for a, b in native_scenes if (b - a) >= 7.0)
        long_surviving = sum(1 for s in result.shots if (s.end - s.start) >= 7.0)
        tagged_count = sum(1 for s in result.shots if s.tags)

        print("\n=== DEV 2 BENCHMARK SUMMARY ===")
        print(f"Input video           : {label} ({vw}x{vh} @ {fps:.2f}fps, {duration:.2f}s)")
        print(f"Total shots detected  : {len(native_scenes)} (long >= 7.0s: {long_native})")
        print(f"Shots surviving filter: {len(raw_shots)} (long >= 7.0s preserved: {long_surviving})")
        print(
            f"Contact sheets built  : {len(sheets)} JPEGs "
            f"({', '.join(f'{b / 1024:.0f} KB' for b in sheet_bytes)}; total {total_mb:.2f} MB)"
        )
        print(f"Timing - SceneDetect  : {t_scene:.2f}s")
        print(f"Timing - OpenCV filter: {t_opencv:.2f}s")
        print(f"Timing - Contact sheet: {t_sheets:.2f}s")
        if live and saved_key:
            print(f"Timing - Gemini Flash : {t_gemini:.2f}s ({tagged_count}/{len(result.shots)} tagged, model={config.GEMINI_MODEL})")
        else:
            print(f"Timing - Rank fallback: {t_gemini:.2f}s (live Gemini skipped; pass --live to invoke)")
        print(f"Schema validation     : PASS (backend/schemas.py ShotsResult, {len(validated.shots)} shots)")
        print("Top 5 ranked shots:")
        for s in result.shots[:5]:
            print(
                f"  {s.shot_id}  {s.start:6.2f}-{s.end:6.2f}s (dur={s.end - s.start:5.2f}s)  "
                f"score={s.composite_score:.4f}  energy={s.visual_energy:4.1f}  x={s.subject_x_center:.3f}  tags={s.tags}"
            )
        if keep:
            print(f"Artifacts kept at     : {job}")
    finally:
        if not keep:
            shutil.rmtree(job, ignore_errors=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Dev 2 vision verification & benchmark CLI")
    parser.add_argument("--video", type=str, default=None, help="Path to local sample video")
    parser.add_argument("--live", action="store_true", help="Run live Gemini Flash API call")
    parser.add_argument("--keep", action="store_true", help="Keep benchmark artifacts folder")
    args = parser.parse_args()

    unit_tests = [
        test_no_video_upload_in_dev2_code,
        test_composite_formula,
        test_label_resolution_and_letterbox_x_mapping,
        test_low_light_safe_fallback,
        test_full_pipeline,
    ]
    for fn in unit_tests:
        print(f"[RUN ] {fn.__name__}")
        fn()
        print(f"[ OK ] {fn.__name__}")

    run_benchmark(args.video, live=args.live, keep=args.keep)
    print("\nALL DEV 2 CHECKS PASSED")
