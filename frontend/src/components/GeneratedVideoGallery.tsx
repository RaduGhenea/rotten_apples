import { styleName } from "../api/styles";
import type { JobResult, JobStatus, StylePreset } from "../api/types";

interface GalleryJob {
  jobId: string;
  stylePreset: StylePreset;
  resultVersion: number;
  status: JobStatus | null;
  result: JobResult | null;
  connectionError: string | null;
  resultError: string | null;
}

export default function GeneratedVideoGallery({
  jobs,
  activeJobId,
  onSelect,
}: {
  jobs: GalleryJob[];
  activeJobId: string | null;
  onSelect: (jobId: string) => void;
}) {
  const readyCount = jobs.filter((job) => job.result).length;

  return (
    <section className="generated-gallery" aria-labelledby="generated-gallery-title">
      <header className="generated-gallery-heading">
        <h3 id="generated-gallery-title">Generated videos</h3>
        {jobs.length > 0 && <span>{readyCount}/{jobs.length}</span>}
      </header>
      {jobs.length === 0 ? (
        <p className="generated-gallery-empty">Generated videos will appear here.</p>
      ) : (
        <div className="generated-video-grid">
          {jobs.map((job, index) => {
            const selected = job.jobId === activeJobId;
            const style = job.result?.timeline.style_preset ?? job.stylePreset;
            const title = job.result?.timeline.label?.trim()
              || `Clip ${index + 1} · ${styleName(style)}`;
            const progress = job.status?.stage === "done"
              ? 100
              : job.status?.stage === "error"
                ? 0
                : Math.max(0, Math.min(100, job.status?.progress ?? 0));
            const state = job.result
              ? "Ready"
              : job.status?.stage === "error"
                ? "Failed"
                : job.resultError
                  ? "Result unavailable"
                  : job.connectionError
                    ? "Reconnecting"
                    : job.status
                      ? `${progress}% · ${job.status.stage}`
                      : "Queued";
            const videoUrl = job.result?.video_url;
            const src = videoUrl
              ? `${videoUrl}${videoUrl.includes("?") ? "&" : "?"}v=${job.resultVersion}`
              : null;

            return (
              <button
                className={`generated-video-card${selected ? " is-selected" : ""}${job.status?.stage === "error" ? " has-error" : ""}`}
                key={job.jobId}
                type="button"
                aria-pressed={selected}
                aria-label={`${selected ? "Selected" : "Select"} ${title}. ${state}.`}
                onClick={() => onSelect(job.jobId)}
              >
                <span className="generated-video-thumb">
                  {src ? (
                    <video
                      key={src}
                      src={src}
                      muted
                      autoPlay
                      loop
                      playsInline
                      preload="metadata"
                      aria-hidden="true"
                    />
                  ) : (
                    <span className="generated-video-pending">
                      {job.status?.stage === "error" ? "!" : `${progress}%`}
                    </span>
                  )}
                  {selected && <span className="generated-video-selected">Selected</span>}
                </span>
                <span className="generated-video-title">{title}</span>
                <span className="generated-video-state">{state}</span>
              </button>
            );
          })}
        </div>
      )}
    </section>
  );
}
