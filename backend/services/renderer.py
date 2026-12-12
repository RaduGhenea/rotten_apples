"""FFmpeg 9:16 vertical renderer. Owner: Dev 4.

TODO(Dev 4):
  - trim each clip from source.mp4 (in_sec/out_sec), then concat
  - crop=ih*9/16:ih:max(0\\,min(iw-ih*9/16\\,iw*CROP_X-ih*9/32)):0,scale=1080:1920
  - audio slice timeline.audio.start -> timeline.audio.end
  - pov_concert_cut: drawtext hook (white bold, borderw=3, y=h*0.25, wrap 28 chars/line)
  - kinetic_lyrics: .ass subtitles with word-by-word reveal, burned via ass=
  - ai_disclosure_badge: bottom-right "AI-Assisted Edit" (fontsize=20, fontcolor=white@0.6)
    and also set a container metadata tag (EU AI Act requirement)
  - -preset veryfast -crf 23; list[str] args, never shell=True; always -y
"""

from pathlib import Path

from schemas import Timeline


def render_timeline(timeline: Timeline, job_dir: str) -> str:
    """Renders {job_dir}/output.mp4 and returns its path."""
    _ = timeline
    # STUB: no file is produced yet.
    return str(Path(job_dir) / "output.mp4")
