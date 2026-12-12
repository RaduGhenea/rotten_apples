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

WORKSPACE_DIR: Path = Path(os.getenv("WORKSPACE_DIR", REPO_ROOT / "workspace")).resolve()
WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)

CORS_ORIGINS: list[str] = os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")

FIXTURES_DIR: Path = Path(__file__).resolve().parent / "fixtures"


def job_dir(job_id: str) -> Path:
    return WORKSPACE_DIR / job_id
