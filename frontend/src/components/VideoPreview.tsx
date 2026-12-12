import { useEffect, useRef } from "react";
import type { Clip, Timeline } from "../api/types";

function formatTime(seconds: number) {
  const total = Math.max(0, Math.floor(seconds));
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, "0")}`;
}

export default function VideoPreview({
  videoUrl,
  version,
  timeline,
  activeClip,
  outputName,
  clipLabel,
}: {
  videoUrl: string | null;
  version: number;
  timeline: Timeline | null;
  activeClip: Clip | null;
  outputName: string;
  clipLabel?: string;
}) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const src = videoUrl
    ? `${videoUrl}${videoUrl.includes("?") ? "&" : "?"}v=${version}`
    : null;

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
    <div className="preview-region">
      <header className="panel-titlebar">
        <h2>PREVIEW</h2>
      </header>
      <div className="preview-canvas">
        <span className="output-name">{videoUrl ? outputName : "No rendered output"}</span>
        {src ? (
          <div className="preview-device">
            <span className="device-notch" aria-hidden="true" />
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
        ) : (
          <div className="preview-empty">
            <span className="preview-empty-mark" aria-hidden="true">▶</span>
            <span>Your render will appear here</span>
          </div>
        )}
      </div>
      {timeline && (
        <div className="preview-meta">
          <span>{clipLabel || activeClip?.shot_id || "Full edit"}</span>
          <span>{formatTime(timeline.audio.end - timeline.audio.start)} / {timeline.aspect_ratio}</span>
        </div>
      )}
    </div>
  );
}
