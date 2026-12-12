import { useState, type FormEvent } from "react";
import { reedit } from "../api/client";
import type { JobResult, Timeline } from "../api/types";

export default function PromptEditor({
  jobId,
  timeline,
  onResult,
}: {
  jobId: string;
  timeline: Timeline;
  onResult: (r: JobResult) => void;
}) {
  const [prompt, setPrompt] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const instruction = prompt.trim();
    if (!instruction || submitting) return;

    setSubmitting(true);
    setError(null);
    try {
      onResult(await reedit(jobId, instruction));
      setPrompt("");
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "The edit could not be updated.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <form className="panel prompt-panel" onSubmit={submit}>
      <div className="panel-heading">
        <div>
          <p className="eyebrow">04 / HUMAN-IN-THE-LOOP</p>
          <h2>Direct the next pass.</h2>
        </div>
        <span className="step-stamp">{String(timeline.clips.length).padStart(2, "0")}</span>
      </div>
      <label className="field-label" htmlFor="reedit-prompt">YOUR EDIT NOTE</label>
      <textarea
        className="focus-input reedit-input"
        id="reedit-prompt"
        name="prompt"
        autoComplete="off"
        placeholder="Make the opening hit harder. Bring in more crowd…"
        rows={3}
        value={prompt}
        onChange={(event) => setPrompt(event.target.value)}
        disabled={submitting}
      />
      <div className="prompt-suggestions" aria-label="Example edit directions">
        <button type="button" onClick={() => setPrompt("Make the cuts faster and more energetic.")} disabled={submitting}>
          Faster cuts
        </button>
        <button type="button" onClick={() => setPrompt("Use more crowd shots and stage lights.")} disabled={submitting}>
          More crowd
        </button>
      </div>
      {error && <p className="inline-notice inline-notice--error" role="alert">{error}</p>}
      <div className="prompt-submit-row">
        <span className="mono-label" role="status">
          {submitting ? "Applying changes and rendering…" : "The analysis is reused for this pass."}
        </span>
        <button className="primary-button primary-button--compact" type="submit" disabled={!prompt.trim() || submitting}>
          {submitting ? "Rendering…" : "Apply direction"}
          <span className="button-arrow" aria-hidden="true">↗</span>
        </button>
      </div>
    </form>
  );
}
