import type { JobStatus } from "../api/types";

const stages = [
  { id: "ingest", label: "Prepare footage" },
  { id: "audio", label: "Read the music" },
  { id: "vision", label: "Find the moments" },
  { id: "director", label: "Compose the cut" },
  { id: "render", label: "Render the edit" },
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
  const stageIndex = status?.stage === "done"
    ? stages.length
    : stages.findIndex((stage) => stage.id === status?.stage);
  const failed = status?.stage === "error";
  const completed = status?.stage === "done";
  const progress = failed ? 0 : Math.max(0, Math.min(100, status?.progress ?? 0));

  return (
    <section className="panel progress-panel" aria-labelledby="progress-title">
      <div className="panel-heading">
        <div>
          <p className="eyebrow">The edit is in motion</p>
          <h2 id="progress-title">Building your cut</h2>
        </div>
        <span className={`status-pill ${failed ? "status-pill--error" : completed ? "status-pill--complete" : ""}`}>
          <span className="status-dot" aria-hidden="true" />
          {failed ? "Needs attention" : completed ? "Rendered" : "Working"}
        </span>
      </div>

      <p className="progress-intro">
        {failed
          ? "The pipeline stopped before the edit was ready."
          : completed
            ? loadingResult
              ? "The render is ready. Loading your edit…"
              : "Your edit is ready to review."
            : "We’re finding the strongest moments and shaping them to the beat."}
      </p>

      <div
        className="progress-track"
        role="progressbar"
        aria-label="Edit pipeline progress"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={progress}
        aria-valuetext={failed ? "Pipeline stopped" : `${progress}%`}
      >
        <span className="progress-fill" style={{ width: `${progress}%` }} />
      </div>
      <div className="progress-readout">
        <span>{status?.stage === "done" ? "All stages complete" : status?.stage === "error" ? "Pipeline stopped" : "Pipeline progress"}</span>
        <strong>{failed ? "—" : `${progress}%`}</strong>
      </div>

      <ol className="pipeline-steps">
        {stages.map((stage, index) => {
          const isComplete = completed || (!failed && stageIndex > index);
          const isCurrent = !failed && !completed && stageIndex === index;
          return (
            <li
              className={`pipeline-step${isComplete ? " is-complete" : ""}${isCurrent ? " is-current" : ""}`}
              key={stage.id}
            >
              <span className="pipeline-step-mark" aria-hidden="true">
                {isComplete ? "✓" : String(index + 1).padStart(2, "0")}
              </span>
              <span>{stage.label}</span>
            </li>
          );
        })}
      </ol>

      {connectionError && (
        <p className="inline-notice" role="status">
          {connectionError}
        </p>
      )}
      {failed && status.error && (
        <p className="inline-notice inline-notice--error" role="alert">
          {status.error}
        </p>
      )}
      {resultError && (
        <div className="inline-notice inline-notice--error" role="alert">
          <p>{resultError}</p>
          <button className="text-button" type="button" onClick={onRetryResult} disabled={loadingResult}>
            {loadingResult ? "Loading…" : "Try loading the result again"}
          </button>
        </div>
      )}

      <div className="progress-footer">
        <span className="mono-label">Keep this tab open while the edit renders.</span>
        {(failed || resultError) && (
          <button className="quiet-button" type="button" onClick={onStartOver}>
            Start a new edit
          </button>
        )}
      </div>
    </section>
  );
}
