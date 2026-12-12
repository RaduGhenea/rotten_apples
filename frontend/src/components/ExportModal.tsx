import { exportUrl } from "../api/client";

const exportOptions = [
  {
    format: "mp4" as const,
    index: "A",
    title: "Ready to post",
    detail: "Vertical MP4 · 9:16",
    action: "DOWNLOAD",
  },
  {
    format: "fcpxml" as const,
    index: "B",
    title: "Open in an editor",
    detail: "FCPXML · Premiere / Resolve / Final Cut",
    action: "EXPORT",
  },
  {
    format: "json" as const,
    index: "C",
    title: "Take the timeline",
    detail: "JSON · Universal edit decision list",
    action: "EXPORT",
  },
];

export default function ExportModal({
  jobId,
  aiDisclosure,
}: {
  jobId: string;
  aiDisclosure: boolean;
}) {
  return (
    <section className="panel export-panel" aria-labelledby="export-title">
      <div className="panel-heading">
        <div>
          <p className="eyebrow">05 / TAKE IT WITH YOU</p>
          <h2 id="export-title">Deliver the cut.</h2>
        </div>
        <span className="export-mark" aria-hidden="true">↗</span>
      </div>
      <div className="export-options">
        {exportOptions.map((option) => (
          <a
            className="export-option"
            href={exportUrl(jobId, option.format)}
            download
            key={option.format}
          >
            <span className="export-index">{option.index}</span>
            <span className="export-copy">
              <strong>{option.title}</strong>
              <small>{option.detail}</small>
            </span>
            <span className="export-action" aria-hidden="true">{option.action} ↗</span>
          </a>
        ))}
      </div>
      {aiDisclosure && (
        <p className="disclosure-note">
          <span aria-hidden="true">✳</span> AI-assistance disclosure is enabled for this edit.
        </p>
      )}
    </section>
  );
}
