import type { Clip, Shot } from "../api/types";

function formatTime(seconds: number) {
  const total = Math.max(0, Math.floor(seconds));
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, "0")}`;
}

function formatTag(value: string) {
  return value
    .split("_")
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(" ");
}

export default function ClipList({
  clips,
  shots,
  activeClipId,
  onSelect,
}: {
  clips: Clip[];
  shots: Shot[];
  activeClipId: string | null;
  onSelect: (clipId: string) => void;
}) {
  const orderedClips = [...clips].sort((a, b) => a.timeline_start - b.timeline_start);
  const shotsById = new Map(shots.map((shot) => [shot.shot_id, shot]));

  return (
    <section className="clip-list-section" aria-labelledby="clips-heading">
      <h3 className="subsection-title" id="clips-heading">CLIPS</h3>
      {orderedClips.length === 0 ? (
        <p className="empty-inline">Clips appear here after the first render.</p>
      ) : (
        <ol className="clip-list">
          {orderedClips.map((clip, index) => {
            const shot = shotsById.get(clip.shot_id);
            const active = clip.clip_id === activeClipId;
            const tags = clip.tags.length ? clip.tags : shot?.tags ?? [];
            return (
              <li key={clip.clip_id}>
                <button
                  className={`clip-row${active ? " is-active" : ""}`}
                  type="button"
                  aria-pressed={active}
                  onClick={() => onSelect(clip.clip_id)}
                  title={`${clip.shot_id}: ${tags.map(formatTag).join(", ") || "No visual tags"}`}
                >
                  <span className="clip-row-name">Cut {index + 1}</span>
                  <span className="clip-row-time">
                    {formatTime(clip.timeline_start)} – {formatTime(clip.timeline_end)}
                  </span>
                  <span className="clip-row-description">
                    {tags.length ? tags.slice(0, 3).map(formatTag).join(", ") : clip.shot_id}
                  </span>
                  <span className="clip-row-tags">
                    [{tags.length ? tags.join(", ") : "no_tags"}]
                  </span>
                  <span className="clip-row-score">
                    Score: {shot ? Math.round(shot.composite_score * 100) : "—"}
                  </span>
                  {active && <span className="clip-row-active">Selected / Active</span>}
                </button>
              </li>
            );
          })}
        </ol>
      )}
    </section>
  );
}
