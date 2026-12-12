import type { ExportFormat, JobResult, JobStatus, TemplateName } from "./types";

// Same-origin: Vite proxies /api and /static to the backend (see vite.config.ts).
const BASE = "";

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(detail ? `${res.status} ${detail}` : `Request failed (${res.status}).`);
  }
  return res.json() as Promise<T>;
}

export async function createJob(params: {
  video: File;
  audio?: File | null;
  template: TemplateName;
  artistPrompt?: string;
  lyrics?: string;
}): Promise<{ job_id: string }> {
  const form = new FormData();
  form.append("video", params.video);
  if (params.audio) form.append("audio", params.audio);
  form.append("template", params.template);
  form.append("artist_prompt", params.artistPrompt ?? "");
  form.append("lyrics", params.lyrics ?? "");
  return json(await fetch(`${BASE}/api/jobs`, { method: "POST", body: form }));
}

export async function getStatus(jobId: string): Promise<JobStatus> {
  return json(await fetch(`${BASE}/api/jobs/${jobId}/status`));
}

export async function getResult(jobId: string): Promise<JobResult> {
  return json(await fetch(`${BASE}/api/jobs/${jobId}/result`));
}

export async function reedit(jobId: string, prompt: string): Promise<JobResult> {
  return json(
    await fetch(`${BASE}/api/jobs/${jobId}/reedit`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt }),
    }),
  );
}

export function exportUrl(jobId: string, format: ExportFormat): string {
  return `${BASE}/api/jobs/${jobId}/export/${format}`;
}
