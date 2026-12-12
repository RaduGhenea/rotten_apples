import { styleName } from "../api/styles";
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
    { label: "Style", value: timeline ? styleName(timeline.style_preset ?? "pov_front_row") : "—" },
    { label: "Clips", value: timeline ? String(timeline.clips.length) : "—" },
    { label: "Duration", value: duration === null ? "—" : formatTime(duration) },
    { label: "Peak score", value: peakScore === null ? "—" : peakScore.toFixed(1) },
    { label: "Format", value: timeline?.aspect_ratio ?? "9:16" },
    { label: "Audio", value: masterAudioSelected ? "Master" : "Source" },
  ];

  return (
    <section className="panel details-panel" aria-labelledby="details-title">
      <header className="panel-heading">
        <h2 id="details-title">Project summary</h2>
      </header>
      <dl className="summary-list">
        {details.map((detail) => (
          <div className="summary-line" key={detail.label}>
            <dt>{detail.label}</dt>
            <dd>{detail.value}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}
