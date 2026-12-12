import { useState, type FormEvent } from "react";
import { reedit } from "../api/client";
import type { JobResult, VariantResult } from "../api/types";

export default function PromptEditor({
  jobId,
  variants,
  activeVariantId,
  onSelectVariant,
  onResult,
}: {
  jobId: string;
  variants: VariantResult[];
  activeVariantId: string | null;
  onSelectVariant: (variantId: string) => void;
  onResult: (result: JobResult, mutatedVariantId?: string | null) => void;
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
      const updated = await reedit(jobId, instruction, activeVariantId);
      onResult(updated, activeVariantId);
      setPrompt("");
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "The edit could not be updated.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <form className="refine-section" onSubmit={submit}>
      <div className="section-title-row refine-header-row">
        <label className="subsection-title" htmlFor="reedit-prompt">
          REFINE VARIANT
        </label>
        {variants.length > 0 && (
          <select
            className="variant-select"
            aria-label="Target variant for prompt re-edit"
            value={activeVariantId ?? variants[0]?.variant_id ?? ""}
            onChange={(e) => onSelectVariant(e.target.value)}
            disabled={submitting}
          >
            {variants.map((v) => (
              <option key={v.variant_id} value={v.variant_id}>
                {v.label}
              </option>
            ))}
          </select>
        )}
      </div>
      <div className="refine-controls">
        <textarea
          className="refine-input"
          id="reedit-prompt"
          name="prompt"
          autoComplete="off"
          placeholder='e.g. "faster cuts, more crowd shots" or "change caption to best night ever"'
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
      {submitting && <p className="refine-status" role="status">Mutating timeline and re-rendering variant…</p>}
    </form>
  );
}
