"""Environment configuration. Owner: Dev 3."""

import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")

GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# Lyrics (faster-whisper). "base" handles non-English far better than "tiny".
WHISPER_MODEL: str = os.getenv("WHISPER_MODEL", "base")
# Force the sung language (e.g. "ro"); empty = let Whisper detect it.
WHISPER_LANGUAGE: str = os.getenv("WHISPER_LANGUAGE", "")

# Shot descriptions for the lyrics x footage engine (services/footage_map.py):
#   auto   - Qwen3-VL locally when possible (Apple silicon + mlx-vlm + enough free memory), else Gemini
#   qwen   - Qwen3-VL locally (falls back to Gemini, then to tags, if it can't run)
#   gemini - Gemini API (needs GEMINI_API_KEY; falls back to tags)
VISION_PROVIDER: str = os.getenv("VISION_PROVIDER", "auto").strip().lower()
# Who plans the edits (lyric segment + shot per beat), same choices as VISION_PROVIDER:
#   auto - Qwen3-VL locally when it can run here, else Gemini; qwen / gemini - prefer that one.
# Any failure falls through to the other, then to the rule-based plan.
PLANNER_PROVIDER: str = os.getenv("PLANNER_PROVIDER", "auto").strip().lower()
# Free memory (GB) required before loading Qwen (the 4-bit 4B model needs ~3-4 GB while running).
QWEN_MIN_FREE_GB: float = float(os.getenv("QWEN_MIN_FREE_GB", "5"))
# Clips rendered per video type (desktop app / POST /api/clips).
CLIPS_PER_TYPE: int = int(os.getenv("CLIPS_PER_TYPE", "3"))

WORKSPACE_DIR: Path = Path(os.getenv("WORKSPACE_DIR", REPO_ROOT / "workspace")).resolve()
WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)

CORS_ORIGINS: list[str] = os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")

FIXTURES_DIR: Path = Path(__file__).resolve().parent / "fixtures"


def job_dir(job_id: str) -> Path:
    return WORKSPACE_DIR / job_id
