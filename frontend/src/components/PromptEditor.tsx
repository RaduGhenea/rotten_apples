import { useState, type FormEvent } from "react";
import { reedit } from "../api/client";
import type { JobResult } from "../api/types";

export default function PromptEditor({
  jobId,
  onResult,
}: {
  jobId: string;
  onResult: (result: JobResult) => void;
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
    <form className="refine-section" onSubmit={submit}>
      <label className="section-title-row" htmlFor="reedit-prompt">
        <span className="subsection-title">REFINE</span>
      </label>
      <div className="refine-controls">
        <textarea
          className="refine-input"
          id="reedit-prompt"
          name="prompt"
          autoComplete="off"
          placeholder="Describe the changes you want in this cut."
          rows={2}
          value={prompt}
          onChange={(event) => setPrompt(event.target.value)}
          disabled={submitting}
        />
        <button className="apply-button" type="submit" disabled={!prompt.trim() || submitting}>
          <span aria-hidden="true">✓</span> {submitting ? "Applying…" : "Apply"}
        </button>
      </div>
      {error && <p className="inline-notice inline-notice--error" role="alert">{error}</p>}
      {submitting && <p className="refine-status" role="status">Applying changes and rendering…</p>}
    </form>
  );
}
