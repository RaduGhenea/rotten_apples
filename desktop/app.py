"""Afterglow desktop app.

Starts the backend (FastAPI) on a free local port in the background and opens a native
window (pywebview: WebKit on macOS, WebView2 on Windows, GTK/Qt WebKit on Linux).

    backend/.venv/bin/python desktop/app.py        (macOS / Linux)
    backend\\.venv\\Scripts\\python desktop\\app.py   (Windows)

Optional: pass a job id (desktop/app.py <job_id>) to reopen the clips of a finished job.
"""

from __future__ import annotations

import logging
import re
import socket
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))  # backend modules import flat (import config, ...)

import uvicorn  # noqa: E402
import webview  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

import main  # noqa: E402  (the backend app)

UI_DIR = Path(__file__).resolve().parent / "ui"
_SAFE_ID = re.compile(r"[A-Za-z0-9_-]+")  # clip / job ids from the UI: no path parts

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
# Print the scoring pass table (every song segment and its score per video type) after each run.
logging.getLogger("clipper.kinetic_engine").setLevel(logging.INFO)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start_backend(port: int) -> None:
    main.app.mount("/app", StaticFiles(directory=UI_DIR, html=True), name="desktop-ui")
    server = uvicorn.Server(uvicorn.Config(main.app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    deadline = time.time() + 30
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    if not server.started:
        raise RuntimeError("Backend did not start")


class Api:
    """Called from the UI (window.pywebview.api): native dialogs."""

    def save_export(self, job_id: str, clip_id: str, fmt: str = "fcpxml") -> str:
        """Write the clip's FCPXML / JSON and save a copy where the user picks.
        Returns the saved path, or "" when the dialog was cancelled."""
        import shutil

        import clips_api

        src = clips_api.export_clip(job_id, clip_id, fmt)
        window = webview.windows[0]
        picked = window.create_file_dialog(webview.FileDialog.SAVE, save_filename=f"{clip_id}.{fmt}")
        if not picked:
            return ""
        dest = Path(picked if isinstance(picked, str) else picked[0])
        shutil.copyfile(src, dest)  # media is referenced by absolute path: the copy works anywhere here
        return str(dest)


    def save_mp4s(self, job_id: str, clip_ids: list[str]) -> list[str]:
        """Save the clips' rendered MP4s: a save dialog for one clip, a folder dialog for
        several (saved as <clip_id>.mp4). Returns the saved paths ([] when cancelled)."""
        import shutil

        import config

        if not _SAFE_ID.fullmatch(job_id):
            raise ValueError("Unknown job")
        clips = config.job_dir(job_id) / "clips"
        sources = [(cid, clips / cid / "output.mp4") for cid in clip_ids if _SAFE_ID.fullmatch(cid)]
        sources = [(cid, src) for cid, src in sources if src.is_file()]
        if not sources:
            raise ValueError("No rendered clip to save")
        window = webview.windows[0]
        if len(sources) == 1:
            cid, src = sources[0]
            picked = window.create_file_dialog(webview.FileDialog.SAVE, save_filename=f"{cid}.mp4")
            if not picked:
                return []
            targets = [(src, Path(picked if isinstance(picked, str) else picked[0]))]
        else:
            picked = window.create_file_dialog(webview.FileDialog.FOLDER)
            if not picked:
                return []
            folder = Path(picked if isinstance(picked, str) else picked[0])
            targets = [(src, folder / f"{cid}.mp4") for cid, src in sources]
        for src, dest in targets:
            shutil.copyfile(src, dest)
        return [str(dest) for _, dest in targets]


def run() -> None:
    port = _free_port()
    _start_backend(port)
    job = sys.argv[1] if len(sys.argv) > 1 else ""
    webview.create_window(
        "Afterglow",
        f"http://127.0.0.1:{port}/app/" + (f"#job={job}" if job else ""),
        width=1440,
        height=880,
        min_size=(1000, 620),
        background_color="#0b0b0b",
        js_api=Api(),
    )
    webview.start()


if __name__ == "__main__":
    run()
