import { useEffect, useRef } from "react";
import type { Clip, Timeline } from "../api/types";

function formatTime(seconds: number) {
  const safeSeconds = Math.max(0, Math.floor(seconds));
  return `${Math.floor(safeSeconds / 60)}:${String(safeSeconds % 60).padStart(2, "0")}`;
}

export default function VideoPreview({
  videoUrl,
  version,
  timeline,
  activeClip,
}: {
  videoUrl: string;
  version: number;
  timeline: Timeline;
  activeClip: Clip | null;
}) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const src = `${videoUrl}${videoUrl.includes("?") ? "&" : "?"}v=${version}`;

  useEffect(() => {
    if (!activeClip || !videoRef.current) return;
    const video = videoRef.current;
    const seek = () => {
      if (Number.isFinite(video.duration)) video.currentTime = activeClip.timeline_start;
    };
    if (video.readyState >= 1) seek();
    else video.addEventListener("loadedmetadata", seek, { once: true });
    return () => video.removeEventListener("loadedmetadata", seek);
  }, [activeClip?.clip_id, activeClip?.timeline_start, src]);

  return (
    <section className="panel preview-panel" aria-labelledby="preview-title">
      <div className="panel-heading preview-heading">
        <div>
          <p className="eyebrow">03 / RENDER PREVIEW</p>
          <h2 id="preview-title">Vertical cut</h2>
        </div>
        <span className="aspect-stamp">9:16</span>
      </div>

      <div className="phone-stage">
        <div className="phone-frame">
          <div className="phone-camera" aria-hidden="true" />
          <video
            ref={videoRef}
            key={src}
            src={src}
            controls
            playsInline
            preload="metadata"
            aria-label="Rendered vertical concert edit"
          />
        </div>
      </div>

      <div className="preview-meta">
        <div>
          <span className="mono-label">CURRENT CLIP</span>
          <strong>{activeClip?.shot_id ?? "Full edit"}</strong>
        </div>
        <div className="preview-duration">
          <span className="mono-label">DURATION</span>
          <strong>{formatTime(timeline.audio.end - timeline.audio.start)}</strong>
        </div>
      </div>
      {timeline.ai_disclosure_badge && (
        <p className="disclosure-note"><span aria-hidden="true">✳</span> AI-assisted edit · disclosure included in render</p>
      )}
    </section>
  );
}
