import { exportUrl } from "../api/client";

const exportOptions = [
  {
    format: "mp4" as const,
    title: "Ready to post",
    detail: "Vertical 9:16 video",
  },
  {
    format: "fcpxml" as const,
    title: "Continue in an editor",
    detail: "Final Cut, Resolve, Premiere",
  },
  {
    format: "json" as const,
    title: "Keep the timeline",
    detail: "Portable edit data",
  },
];

export default function ExportModal({
  jobId,
  variantId,
  ready,
}: {
  jobId: string;
  variantId?: string | null;
  ready: boolean;
}) {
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
            href={exportUrl(jobId, option.format, variantId)}
            download
            key={option.format}
          >
            <span className="export-menu-format">{option.format.toUpperCase()}</span>
            <span className="export-menu-copy">
              <strong>{option.title}</strong>
              <small>{option.detail}</small>
            </span>
            <span aria-hidden="true">↗</span>
          </a>
        ))}
      </div>
    </details>
  );
}
