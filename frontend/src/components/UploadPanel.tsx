import { useState } from "react";
import { createJob, getResult, getStatus } from "../api/client";
import type { JobResult, JobStatus, TemplateName } from "../api/types";

// TODO(Dev 5): drag-and-drop, nicer progress UI, error states.
export default function UploadPanel({ onDone }: { onDone: (jobId: string, result: JobResult) => void }) {
  const [video, setVideo] = useState<File | null>(null);
  const [audio, setAudio] = useState<File | null>(null);
  const [template, setTemplate] = useState<TemplateName>("pov_concert_cut");
  const [prompt, setPrompt] = useState("");
  const [status, setStatus] = useState<JobStatus | null>(null);

  async function submit() {
    if (!video) return;
    const { job_id } = await createJob({ video, audio, template, artistPrompt: prompt });
    const timer = setInterval(async () => {
      const s = await getStatus(job_id);
      setStatus(s);
      if (s.stage === "done") {
        clearInterval(timer);
        onDone(job_id, await getResult(job_id));
      } else if (s.stage === "error") {
        clearInterval(timer);
      }
    }, 1500);
  }

  return (
    <div className="space-y-3 rounded-lg border border-neutral-800 p-4">
      <label className="block">
        Video <input type="file" accept="video/*" onChange={(e) => setVideo(e.target.files?.[0] ?? null)} />
      </label>
      <label className="block">
        Master audio (optional){" "}
        <input type="file" accept="audio/*" onChange={(e) => setAudio(e.target.files?.[0] ?? null)} />
      </label>
      <select
        className="bg-neutral-900"
        value={template}
        onChange={(e) => setTemplate(e.target.value as TemplateName)}
      >
        <option value="pov_concert_cut">POV Concert Cut</option>
        <option value="kinetic_lyrics">Kinetic Lyric Reveal</option>
      </select>
      <input
        className="block w-full bg-neutral-900 p-2"
        placeholder="focus on stage fire and crowd"
        value={prompt}
        onChange={(e) => setPrompt(e.target.value)}
      />
      <button className="rounded bg-fuchsia-600 px-4 py-2 disabled:opacity-50" disabled={!video} onClick={submit}>
        Generate
      </button>
      {status && (
        <p className="text-sm text-neutral-400">
          {status.stage} — {status.progress}% {status.error && `(${status.error})`}
        </p>
      )}
    </div>
  );
}
