"""Footage map: a short description of the shots the engine can use, from a vision model.

Shot boundaries still come from scene detection (visual_segmenter); this module only looks
at each shot. Three frames (start, middle, end) are placed side by side in one image and
the model answers a few questions in JSON: what is visible, whether someone is visibly
singing (that decides the lip-sync rule), shot size, mood, lighting, energy.

Providers (config.VISION_PROVIDER):
  - qwen:   Qwen3-VL-4B (4-bit MLX) locally on Apple silicon; no quota, ~3 s/shot
  - gemini: Gemini API, 8 shots per request
  - auto:   qwen when it can run here (Apple silicon, mlx-vlm installed, enough free
            memory), otherwise gemini
Fallback chain: qwen -> gemini -> descriptions derived from the shot's tags.
Cached per shot in {job_dir}/footage_map.json.
"""

from __future__ import annotations

import json
import logging
import platform
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from pydantic import BaseModel

import config
from schemas import Shot
from services import frame_reader
from services.system_resources import free_memory_gb

log = logging.getLogger("clipper.footage_map")

QWEN_MODEL_ID = "mlx-community/Qwen3-VL-4B-Instruct-4bit"
FRAME_W, FRAME_H = 352, 198
MAX_TOKENS = 150
GEMINI_BATCH = 8
GEMINI_WORKERS = 4  # batches in flight at once
GEMINI_TIMEOUT_MS = 30_000

QUESTIONS = """{"description": "<max 12 words: who or what is visible and what they are doing>",
 "subject": "<singer | band | crowd | stage | other>",
 "singing_visible": <true if a person is clearly singing into a microphone with their mouth visible, else false>,
 "shot_size": "<close (bust / chest-up or tighter) | three_quarter (cowboy: knees, hips or waist up) | wide (full stage or wide view)>",
 "artist_visible": <true if the performing artist is visible anywhere in the frame, even small and far away on a wide stage shot; false for crowd-only, empty or dark stage, or b-roll without the artist>,
 "mood": "<2-3 words>",
 "lighting": "<2-3 words incl. main colours>",
 "energy": <1-10>}"""

PROMPT = ("These are 3 frames from ONE shot of a concert video, left to right in time order.\n"
          "Answer with JSON only, no other text:\n" + QUESTIONS)


@dataclass
class ShotInfo:
    shot_id: str
    start: float  # video seconds
    end: float
    description: str
    subject: str
    singing_visible: bool
    shot_size: str
    mood: str
    lighting: str
    energy: int
    source: str  # "qwen", "gemini" or "tags"
    # None in caches written before the field existed: inferred from subject / description.
    artist_visible: bool | None = None

    def __post_init__(self):
        self.shot_size = normalize_size(self.shot_size)
        if self.artist_visible is None:
            self.artist_visible = _infer_artist_visible(self.subject, self.description)

    @property
    def lip_sync(self) -> bool:
        """Someone is visibly singing close enough to read their lips: in-sync use only."""
        return self.singing_visible and self.shot_size != "wide"


SHOT_SIZES = ("close", "three_quarter", "wide")
_SIZE_WORDS = {
    "close": ("close", "closeup", "close-up", "close up", "bust", "extreme close", "tight"),
    "three_quarter": ("three_quarter", "three quarter", "three-quarter", "cowboy", "medium", "mid", "waist",
                      "american"),
    "wide": ("wide", "full", "long", "establishing"),
}
_ARTIST_WORDS = re.compile(r"\b(singer|singers|vocalist|performer|performers|artist|rapper|band|guitarist|"
                           r"drummer|musician|musicians|frontman|frontwoman|man|woman|person|he|she)\b")


def normalize_size(size: str) -> str:
    """Shot size as one of SHOT_SIZES. Legacy "medium" (and cowboy / waist-up) is three_quarter."""
    s = (size or "").strip().lower().replace("_", " ")
    if s.replace(" ", "_") in SHOT_SIZES:
        return s.replace(" ", "_")
    for name in ("close", "three_quarter", "wide"):
        if any(w.replace("_", " ") in s for w in _SIZE_WORDS[name]):
            return name
    return "three_quarter"


def _infer_artist_visible(subject: str, description: str) -> bool:
    if subject in ("singer", "band"):
        return True
    if subject == "crowd":
        return False
    return bool(_ARTIST_WORDS.search((description or "").lower()))


TRIPTYCH_FRACS = (0.15, 0.5, 0.85)


def _triptychs(proxy: Path, shots: list[Shot]) -> dict[str, np.ndarray]:
    """Start / middle / end frames of every shot side by side, read in one forward pass over
    the proxy (services/frame_reader.py: the same frames as seeking to each time)."""
    times = [(shot, k, shot.start + frac * (shot.end - shot.start))
             for shot in shots for k, frac in enumerate(TRIPTYCH_FRACS)]
    parts: dict[str, list] = {shot.shot_id: [None] * len(TRIPTYCH_FRACS) for shot in shots}
    failed: set[str] = set()
    for i, frame in frame_reader.read_frames(str(proxy), [t for _, _, t in times]):
        shot, k, _ = times[i]
        if frame is None:
            failed.add(shot.shot_id)
        elif shot.shot_id not in failed:
            parts[shot.shot_id][k] = cv2.resize(frame, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
    return {sid: np.hstack(fr) for sid, fr in parts.items() if sid not in failed and all(f is not None for f in fr)}


def _from_tags(shot: Shot) -> ShotInfo:
    """Shot info without a vision model, from Gemini's tags: close = artist_closeup,
    three_quarter = artist_entry, wide = wide_stage. The artist counts as visible when an
    artist tag is present or the crowd is not the only thing tagged."""
    tags = set(shot.tags)
    if "artist_closeup" in tags:
        subject, size = "singer", "close"
    elif "artist_entry" in tags:
        subject, size = "singer", "three_quarter"
    elif "wide_stage" in tags:
        subject, size = "stage", "wide"
    elif "crowd" in tags:
        subject, size = "crowd", "three_quarter"
    else:
        subject, size = "other", "three_quarter"
    artist = bool(tags & {"artist_closeup", "artist_entry"}) or bool(tags - {"crowd", "unusable"})
    return ShotInfo(
        shot_id=shot.shot_id, start=shot.start, end=shot.end,
        description=", ".join(shot.tags) or "live footage", subject=subject,
        # Without a vision model we can't tell; close-ups of the artist are assumed singing.
        singing_visible="artist_closeup" in tags, shot_size=size, mood="", lighting="",
        energy=int(round(shot.visual_energy)), source="tags", artist_visible=artist,
    )


def _parse(text: str, shot: Shot) -> ShotInfo | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return _info_from_dict(json.loads(m.group(0)), shot, "qwen")
    except ValueError:
        return None


def _info_from_dict(raw: dict, shot: Shot, source: str) -> ShotInfo:
    def s(key: str, default: str = "") -> str:
        return str(raw.get(key, default) or default).strip()[:160]

    try:
        energy = int(float(raw.get("energy", 5)))
    except (TypeError, ValueError):
        energy = 5
    def flag(key: str):
        v = raw.get(key)
        if isinstance(v, str):
            return v.strip().lower() == "true"
        return None if v is None else bool(v)

    singing = flag("singing_visible") or False
    return ShotInfo(
        shot_id=shot.shot_id, start=shot.start, end=shot.end,
        description=s("description"), subject=s("subject", "other").lower(),
        singing_visible=bool(singing), shot_size=s("shot_size", "medium").lower(),
        mood=s("mood"), lighting=s("lighting"), energy=max(1, min(10, energy)), source=source,
        artist_visible=flag("artist_visible"),
    )


# --- provider choice ----------------------------------------------------------------


def qwen_can_run() -> tuple[bool, str]:
    if _MODEL is not None:  # already loaded: its own memory use must not count against it
        return True, ""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return False, "Qwen (MLX) needs Apple silicon"
    try:
        import mlx_vlm  # noqa: F401
    except ImportError:
        return False, "mlx-vlm is not installed"
    free = free_memory_gb()
    if free is not None and free < config.QWEN_MIN_FREE_GB:
        return False, f"only {free:.1f} GB free memory (need {config.QWEN_MIN_FREE_GB:g} GB)"
    return True, ""


def provider_chain() -> list[str]:
    """Vision providers to try, in order, from config.VISION_PROVIDER."""
    chain = ["gemini"]
    if config.VISION_PROVIDER != "gemini":  # auto / qwen
        ok, why = qwen_can_run()
        if ok:
            chain = ["qwen", "gemini"]
        else:
            log.warning("Not using Qwen for shot descriptions (%s); using Gemini", why)
    return chain if config.GEMINI_API_KEY else [p for p in chain if p != "gemini"]


# --- Qwen (local) -------------------------------------------------------------------


_MODEL = None
_MODEL_LOCK = threading.Lock()


def _load_qwen():
    global _MODEL
    with _MODEL_LOCK:
        if _MODEL is None:
            from mlx_vlm import load
            from mlx_vlm.utils import load_config

            model, processor = load(QWEN_MODEL_ID)
            _MODEL = (model, processor, load_config(QWEN_MODEL_ID))
    return _MODEL


def _describe(image_path: Path) -> str:
    from mlx_vlm import generate
    from mlx_vlm.prompt_utils import apply_chat_template

    model, processor, cfg = _load_qwen()
    prompt = apply_chat_template(processor, cfg, PROMPT, num_images=1)
    out = generate(model, processor, prompt, image=[str(image_path)], max_tokens=MAX_TOKENS,
                   temperature=0.0, verbose=False)
    return out.text if hasattr(out, "text") else str(out)


def qwen_generate(prompt: str, max_tokens: int = 600) -> str:
    """Text-only generation with the same local Qwen model (used by the engine's planner)."""
    from mlx_vlm import generate
    from mlx_vlm.prompt_utils import apply_chat_template

    model, processor, cfg = _load_qwen()
    with _MODEL_LOCK:  # one generation at a time on the shared model
        formatted = apply_chat_template(processor, cfg, prompt, num_images=0)
        out = generate(model, processor, formatted, max_tokens=max_tokens, temperature=0.0, verbose=False)
    return out.text if hasattr(out, "text") else str(out)


def tags_for(info: ShotInfo) -> list[str]:
    """Shot tags (schemas.ShotTag) derived from a vision description, for shots that were
    never tagged by Gemini (VISION_PROVIDER=qwen skips Gemini tagging)."""
    tags: list[str] = []
    text = f"{info.description} {info.lighting}".lower()
    if info.subject == "crowd" or "crowd" in text or "audience" in text:
        tags.append("crowd")
    if info.subject in ("singer", "band") and info.shot_size in ("close", "three_quarter"):
        tags.append("artist_closeup")
    if info.shot_size == "wide" and info.subject in ("stage", "band", "singer"):
        tags.append("wide_stage")
    if any(w in text for w in ("light", "spotlight", "laser", "beam")):
        tags.append("stage_lights")
    if any(w in text for w in ("fire", "pyro", "flame", "sparks")):
        tags.append("stage_fire")
    if "silhouette" in text:
        tags.append("silhouette")
    return tags


def _describe_qwen(items: list[tuple[Shot, Path]]) -> dict[str, ShotInfo]:
    out = {}
    for shot, path in items:
        info = _parse(_describe(path), shot)
        if info:
            out[shot.shot_id] = info
    return out


# --- Gemini (API) -------------------------------------------------------------------


class _GeminiShot(BaseModel):
    shot_id: str
    description: str
    subject: str
    singing_visible: bool
    shot_size: str
    artist_visible: bool
    mood: str
    lighting: str
    energy: int


class _GeminiBatch(BaseModel):
    shots: list[_GeminiShot]


def _describe_gemini(items: list[tuple[Shot, Path]]) -> dict[str, ShotInfo]:
    from google import genai
    from google.genai import types

    from services.director import _thinking_off

    client = genai.Client(api_key=config.GEMINI_API_KEY, http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_MS))
    cfg = types.GenerateContentConfig(response_mime_type="application/json", response_schema=_GeminiBatch,
                                      temperature=0.2, thinking_config=_thinking_off(types))
    by_id = {shot.shot_id: shot for shot, _ in items}

    def one_batch(batch: list[tuple[Shot, Path]]) -> dict[str, ShotInfo]:
        contents: list = [
            "Each image below is 3 frames from ONE shot of a concert video, left to right in time order. "
            "For every shot return its shot_id and:\n" + QUESTIONS
        ]
        for shot, path in batch:
            contents += [f"shot_id: {shot.shot_id}", types.Part.from_bytes(data=path.read_bytes(), mime_type="image/jpeg")]
        last: Exception | None = None
        for _ in range(2):  # one retry
            try:
                resp = client.models.generate_content(model=config.GEMINI_MODEL, contents=contents, config=cfg)
                parsed = resp.parsed if isinstance(resp.parsed, _GeminiBatch) else _GeminiBatch.model_validate_json(resp.text or "")
                return {g.shot_id: _info_from_dict(g.model_dump(), by_id[g.shot_id], "gemini")
                        for g in parsed.shots if g.shot_id in by_id}
            except Exception as exc:  # noqa: BLE001
                last = exc
        raise RuntimeError(f"Gemini vision failed: {last}")

    # The batches are independent requests: send GEMINI_WORKERS at a time. A failed batch
    # leaves its shots undescribed (the next provider / tag fallback covers them).
    batches = [items[i : i + GEMINI_BATCH] for i in range(0, len(items), GEMINI_BATCH)]
    out: dict[str, ShotInfo] = {}
    errors: list[Exception] = []
    with ThreadPoolExecutor(max_workers=min(GEMINI_WORKERS, max(1, len(batches)))) as pool:
        for fut in [pool.submit(one_batch, b) for b in batches]:
            try:
                out.update(fut.result())
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)
    if errors and not out:
        raise errors[0]
    if errors:
        log.warning("%d of %d Gemini vision batches failed: %s", len(errors), len(batches), errors[0])
    return out


_PROVIDERS = {"qwen": _describe_qwen, "gemini": _describe_gemini}


# --- public -------------------------------------------------------------------------


def build_footage_map(job_dir: str, shots: list[Shot], describe_ids: set[str] | None = None) -> dict[str, ShotInfo]:
    """Describe shots with the configured vision provider (cached in {job_dir}/footage_map.json).

    `describe_ids` limits the vision model to the shots the engine can actually use; every
    other shot gets a description derived from its tags. None = describe all."""
    job = Path(job_dir)
    cache_path = job / "footage_map.json"
    cache: dict[str, ShotInfo] = {}
    if cache_path.is_file():
        try:
            cache = {k: ShotInfo(**v) for k, v in json.loads(cache_path.read_text()).items()}
        except (ValueError, TypeError):
            cache = {}

    wanted = [s for s in shots if describe_ids is None or s.shot_id in describe_ids]
    todo = [s for s in wanted if s.shot_id not in cache or cache[s.shot_id].source == "tags"]
    if todo:
        frames_dir = job / "footage_frames"
        frames_dir.mkdir(exist_ok=True)
        images = _triptychs(job / "proxy.mp4", todo)
        items: list[tuple[Shot, Path]] = []
        for shot in todo:
            img = images.get(shot.shot_id)
            if img is not None:
                path = frames_dir / f"{shot.shot_id}.jpg"
                cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
                items.append((shot, path))
        for provider in provider_chain():
            if not items:
                break
            try:
                described = _PROVIDERS[provider](items)
            except Exception as exc:  # noqa: BLE001 - try the next provider
                log.warning("Shot descriptions via %s failed (%s)", provider, exc)
                continue
            cache.update(described)
            items = [(s, p) for s, p in items if s.shot_id not in described]
            log.info("Described %d shots with %s", len(described), provider)
        for s in todo:
            cache[s.shot_id] = cache.get(s.shot_id) or _from_tags(s)
        for s in shots:
            cache.setdefault(s.shot_id, _from_tags(s))
        tmp = cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({k: asdict(v) for k, v in cache.items()}, ensure_ascii=False, indent=1))
        tmp.replace(cache_path)
    return {s.shot_id: cache.get(s.shot_id) or _from_tags(s) for s in shots}
