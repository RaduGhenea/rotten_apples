import type { JobStatus } from "../api/types";

export default function PipelineProgress({
  status,
  connectionError,
  resultError,
  loadingResult,
  onRetryResult,
  onStartOver,
}: {
  status: JobStatus | null;
  connectionError: string | null;
  resultError: string | null;
  loadingResult: boolean;
  onRetryResult: () => void;
  onStartOver: () => void;
}) {
  const failed = status?.stage === "error";
  const completed = status?.stage === "done";
  const progress = failed ? 0 : completed ? 100 : Math.max(0, Math.min(100, status?.progress ?? 0));
  const stateLabel = failed ? "Failed" : completed ? "Complete" : status ? `${progress}%` : "Ready";

  return (
    <section className="status-block" aria-labelledby="status-title">
      <div className="section-title-row">
        <h3 id="status-title">Processing</h3>
        <span className={failed ? "status-value is-error" : "status-value"}>{stateLabel}</span>
      </div>
      <div
        className="status-progress"
        role="progressbar"
        aria-label="Pipeline progress"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={progress}
      >
        <span style={{ width: `${progress}%` }} />
      </div>
      <p className="status-caption">
        {failed
          ? status?.error ?? "The render stopped."
          : resultError
            ? "The result could not be loaded."
            : loadingResult
              ? "Loading rendered output…"
              : connectionError
                ? "Reconnecting…"
                : status
                  ? status.stage === "done" ? "Render complete." : `Working on ${status.stage}.`
                  : "Ready for video."}
      </p>
      {connectionError && <p className="inline-notice" role="status">{connectionError}</p>}
      {resultError && (
        <div className="inline-notice inline-notice--error" role="alert">
          <p>{resultError}</p>
          <button className="text-button" type="button" onClick={onRetryResult} disabled={loadingResult}>
            {loadingResult ? "Loading…" : "Retry loading"}
          </button>
        </div>
      )}
      {failed && (
        <button className="text-button status-restart" type="button" onClick={onStartOver}>
          Reset session
        </button>
      )}
    </section>
  );
}
