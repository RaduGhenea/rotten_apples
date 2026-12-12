import type { ShotsResult, Timeline } from "../api/types";

function formatTime(seconds: number) {
  const total = Math.max(0, Math.floor(seconds));
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, "0")}`;
}

export default function DetailsPanel({
  timeline,
  shots,
  masterAudioSelected,
}: {
  timeline: Timeline | null;
  shots: ShotsResult | null;
  masterAudioSelected: boolean;
}) {
  const duration = timeline ? timeline.audio.end - timeline.audio.start : null;
  const peakScore = shots?.shots.length
    ? Math.max(...shots.shots.map((shot) => shot.composite_score)) * 100
    : null;
  const details = [
    { label: "Duration", value: duration === null ? "—" : formatTime(duration) },
    { label: "Cuts", value: timeline ? String(timeline.clips.length) : "—" },
    { label: "Peak", value: peakScore === null ? "—" : peakScore.toFixed(1) },
    { label: "Format", value: timeline?.aspect_ratio ?? "9:16" },
  ];
  const flags = [
    {
      label: "Burn-in captions",
      checked: Boolean(timeline && (timeline.overlay_hook?.text || timeline.lyrics.length)),
    },
    {
      label: "Export vision tags",
      checked: Boolean(shots?.shots.some((shot) => shot.tags.length > 0)),
    },
    { label: "Sync master audio", checked: masterAudioSelected },
  ];

  return (
    <section className="panel details-panel" aria-labelledby="details-title">
      <header className="panel-titlebar">
        <h2 id="details-title">DETAILS</h2>
      </header>
      <div className="details-body">
        <dl className="detail-metrics">
          {details.map((detail) => (
            <div className="detail-metric" key={detail.label}>
              <dt>{detail.label}</dt>
              <dd>{detail.value}</dd>
            </div>
          ))}
        </dl>
        <div className="detail-flags" aria-label="Render features">
          {flags.map((flag) => (
            <label className="detail-flag" key={flag.label}>
              <input type="checkbox" checked={flag.checked} disabled readOnly />
              <span>{flag.label}</span>
            </label>
          ))}
        </div>
      </div>
    </section>
  );
}
