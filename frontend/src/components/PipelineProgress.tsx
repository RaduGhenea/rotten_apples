import type { JobStatus } from "../api/types";

const stages = [
  { id: "ingest", label: "Ingest" },
  { id: "audio", label: "Audio" },
  { id: "vision", label: "Vision" },
  { id: "director", label: "Director" },
  { id: "render", label: "Render" },
  { id: "done", label: "Done" },
] as const;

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
  const failed = status?.stage === "failed" || status?.stage === "error";
  const completed = status?.stage === "done";
  const failedStageId = status?.error_stage ?? null;
  const stageIndex = status
    ? stages.findIndex((stage) => stage.id === (failed && failedStageId ? failedStageId : status.stage))
    : -1;
  const progress = failed
    ? Math.max(0, Math.min(100, status?.progress ?? 0))
    : completed
      ? 100
      : Math.max(0, Math.min(100, status?.progress ?? 0));
  const stateLabel = failed ? "Failed" : completed ? "Complete" : status ? `${progress}%` : "Ready";
  const errorDetail = status?.error_message || status?.error || "The pipeline encountered an unexpected error.";
  const warnings = status?.warnings ?? [];

  return (
    <section className="status-block" aria-labelledby="status-title">
      <div className="section-title-row">
        <h3 id="status-title">STATUS</h3>
        <span className={failed ? "status-value is-error" : "status-value"}>{stateLabel}</span>
      </div>
      <ol className="pipeline-stages">
        {stages.map((stage, index) => {
          const isFailedStage = failed && stage.id === failedStageId;
          const isComplete = completed || (stageIndex >= 0 && index < stageIndex);
          const isCurrent = !failed && !completed && index === stageIndex;
          const percent = isComplete ? 100 : isCurrent ? progress : 0;
          return (
            <li
              className={`pipeline-stage${isComplete ? " is-complete" : ""}${isCurrent ? " is-current" : ""}${isFailedStage ? " is-failed" : ""}`}
              key={stage.id}
              aria-current={isCurrent || isFailedStage ? "step" : undefined}
            >
              <span className="stage-node" aria-hidden="true" />
              <strong>{stage.label}</strong>
              <small>{isFailedStage ? "ERR" : isComplete || isCurrent ? `${percent}%` : "—"}</small>
            </li>
          );
        })}
      </ol>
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
          ? `Stopped during ${failedStageId ?? "processing"} stage.`
          : resultError
            ? "Render complete. The result could not be loaded."
            : loadingResult
              ? "Loading 5 rendered variants…"
              : connectionError
                ? "Reconnecting to the render pipeline…"
                : status
                  ? `${progress}% — ${status.stage === "done" ? "5 variants ready" : `Working on ${status.stage}`}`
                  : "Upload footage to generate 5 vertical variants."}
      </p>
      {failed && (
        <div className="inline-notice inline-notice--error" role="alert">
          <p>
            <strong>Error in {failedStageId ? failedStageId.toUpperCase() : "PIPELINE"}:</strong> {errorDetail}
          </p>
        </div>
      )}
      {warnings.length > 0 && !failed && (
        <div className="inline-notice" role="status">
          {warnings.map((warn, idx) => (
            <p key={idx}>{warn}</p>
          ))}
        </div>
      )}
      {connectionError && !failed && <p className="inline-notice" role="status">{connectionError}</p>}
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
