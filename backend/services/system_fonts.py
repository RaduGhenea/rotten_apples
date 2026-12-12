"""Fonts installed on this computer, for the text editor in the desktop app.

Scans the OS font folders (nothing is installed) and reads each file's family name.
One file per family is kept, preferring the regular style. The bundled default font is
always listed first.
"""

from __future__ import annotations

import logging
import os
import sys
from functools import cache
from pathlib import Path

from PIL import ImageFont

from services.text_overlay import FONT_PATH

log = logging.getLogger("clipper.fonts")

DEFAULT_FAMILY = "Roboto Condensed"
_REGULAR = ("regular", "book", "roman", "normal", "medium", "")
_EXTS = {".ttf", ".otf", ".ttc"}


def _font_dirs() -> list[Path]:
    home = Path.home()
    if sys.platform == "darwin":
        dirs = ["/System/Library/Fonts", "/System/Library/Fonts/Supplemental", "/Library/Fonts",
                home / "Library/Fonts"]
    elif sys.platform == "win32":
        dirs = [Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
                home / "AppData/Local/Microsoft/Windows/Fonts"]
    else:
        dirs = ["/usr/share/fonts", "/usr/local/share/fonts", home / ".fonts", home / ".local/share/fonts"]
    return [Path(d) for d in dirs if Path(d).is_dir()]


@cache
def list_fonts() -> tuple[tuple[str, str], ...]:
    """(family, font file) for every installed family, sorted; bundled default first."""
    best: dict[str, tuple[int, str]] = {}
    for root in _font_dirs():
        for path in root.rglob("*"):
            if path.suffix.lower() not in _EXTS:
                continue
            try:
                family, style = ImageFont.truetype(str(path), 12).getname()
            except Exception:  # noqa: BLE001 - unreadable/odd font files are skipped
                continue
            if not family or family.startswith("."):
                continue
            style = (style or "").lower()
            rank = _REGULAR.index(style) if style in _REGULAR else len(_REGULAR)
            if family not in best or rank < best[family][0]:
                best[family] = (rank, str(path))
    fonts = sorted(((f, p) for f, (_, p) in best.items()), key=lambda fp: fp[0].lower())
    return ((DEFAULT_FAMILY, str(FONT_PATH)),) + tuple(fp for fp in fonts if fp[0] != DEFAULT_FAMILY)


def font_path(family: str) -> str | None:
    """File of an installed family ('' for the bundled default), None if unknown."""
    for f, p in list_fonts():
        if f == family:
            return "" if f == DEFAULT_FAMILY else p
    return None
