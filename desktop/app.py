"""Afterglow desktop app.

Starts the backend (FastAPI) on a free local port in the background and opens a native
window (pywebview: WebKit on macOS, WebView2 on Windows, GTK/Qt WebKit on Linux).

    backend/.venv/bin/python desktop/app.py        (macOS / Linux)
    backend\\.venv\\Scripts\\python desktop\\app.py   (Windows)

Optional: pass a job id (desktop/app.py <job_id>) to reopen the clips of a finished job.
"""

from __future__ import annotations

import logging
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
