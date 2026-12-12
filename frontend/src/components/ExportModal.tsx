import { exportUrl } from "../api/client";

const exportOptions = [
  { format: "mp4" as const, title: "Video" },
  { format: "fcpxml" as const, title: "FCPXML" },
  { format: "json" as const, title: "Timeline data" },
];

export default function ExportModal({ jobId, ready }: { jobId: string; ready: boolean }) {
  if (!ready) {
    return (
      <button className="header-button" type="button" disabled>
        <span aria-hidden="true">↓</span> Export
        <span className="button-caret" aria-hidden="true">⌄</span>
      </button>
    );
  }

  return (
    <details className="export-dropdown">
      <summary className="header-button">
        <span aria-hidden="true">↓</span> Export
        <span className="button-caret" aria-hidden="true">⌄</span>
      </summary>
      <div className="export-menu">
        {exportOptions.map((option) => (
          <a
            className="export-menu-option"
            href={exportUrl(jobId, option.format)}
            download
            key={option.format}
          >
            <span className="export-menu-format">{option.format.toUpperCase()}</span>
            <span className="export-menu-copy">
              <strong>{option.title}</strong>
            </span>
            <span aria-hidden="true">↗</span>
          </a>
        ))}
      </div>
    </details>
  );
}
