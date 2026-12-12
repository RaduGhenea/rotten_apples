import { useState } from "react";
import { reedit } from "../api/client";
import type { JobResult, Timeline } from "../api/types";

// TODO(Dev 5): loading state, clip list with timestamps/tags.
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
  return (
    <div className="space-y-2 rounded-lg border border-neutral-800 p-4">
      <h2 className="font-semibold">Re-edit ({timeline.clips.length} clips)</h2>
      <input
        className="block w-full bg-neutral-900 p-2"
        placeholder="Make cuts faster, swap opening for artist entry…"
        value={prompt}
        onChange={(e) => setPrompt(e.target.value)}
      />
      <button className="rounded bg-fuchsia-600 px-4 py-2" onClick={async () => onResult(await reedit(jobId, prompt))}>
        Apply
      </button>
    </div>
  );
}
