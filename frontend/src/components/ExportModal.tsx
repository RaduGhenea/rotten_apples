import { exportUrl } from "../api/client";

// TODO(Dev 5): modal styling.
export default function ExportModal({ jobId }: { jobId: string }) {
  return (
    <div className="flex flex-col gap-2">
      <a className="rounded bg-neutral-800 px-4 py-2" href={exportUrl(jobId, "mp4")}>
        Download MP4 (Ready to Post)
      </a>
      <a className="rounded bg-neutral-800 px-4 py-2" href={exportUrl(jobId, "fcpxml")}>
        Open in NLE — Export FCPXML
      </a>
      <a className="rounded bg-neutral-800 px-4 py-2" href={exportUrl(jobId, "json")}>
        Export Timeline JSON
      </a>
    </div>
  );
}
