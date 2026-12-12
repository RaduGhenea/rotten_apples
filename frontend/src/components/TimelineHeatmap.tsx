import type { ShotsResult, Timeline } from "../api/types";

// TODO(Dev 5): bar positioned by shot time, colored by composite_score, hover tooltips
// with tags/sharpness/energy, selected shots highlighted, clickable clip list.
export default function TimelineHeatmap({ shots, timeline }: { shots: ShotsResult; timeline: Timeline }) {
  const selected = new Set(timeline.clips.map((c) => c.shot_id));
  return (
    <div className="rounded-lg border border-neutral-800 p-4">
      <h2 className="mb-2 font-semibold">Shots</h2>
      <ul className="text-sm">
        {shots.shots.map((s) => (
          <li key={s.shot_id} className={selected.has(s.shot_id) ? "text-fuchsia-400" : ""}>
            {s.shot_id} · {s.composite_score.toFixed(2)} · {s.tags.join(", ")}
          </li>
        ))}
      </ul>
    </div>
  );
}
