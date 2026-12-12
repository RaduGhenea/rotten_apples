import type { ShotsResult, Timeline } from "../api/types";

function formatTime(seconds: number) {
  const safeSeconds = Math.max(0, Math.floor(seconds));
  return `${Math.floor(safeSeconds / 60)}:${String(safeSeconds % 60).padStart(2, "0")}`;
}

function readableTag(tag: string) {
  return tag.replaceAll("_", " ");
}

export default function TimelineHeatmap({
  shots,
  timeline,
  selectedShotId,
  activeClipId,
  onSelectShot,
  onSelectClip,
}: {
  shots: ShotsResult;
  timeline: Timeline;
  selectedShotId: string | null;
  activeClipId: string | null;
  onSelectShot: (shotId: string) => void;
  onSelectClip: (clipId: string) => void;
}) {
  const selected = new Set(timeline.clips.map((c) => c.shot_id));
  const totalTime = Math.max(1, ...shots.shots.map((shot) => shot.end));
  const orderedClips = [...timeline.clips].sort((a, b) => a.timeline_start - b.timeline_start);

  return (
    <section className="panel heatmap-panel" aria-labelledby="heatmap-title">
      <div className="panel-heading heatmap-heading">
        <div>
          <p className="eyebrow">02 / EDITORIAL TELEMETRY</p>
          <h2 id="heatmap-title">The moments that made the cut.</h2>
        </div>
        <div className="shot-count">
          <strong>{shots.shots.length.toString().padStart(2, "0")}</strong>
          <span>DETECTED<br />MOMENTS</span>
        </div>
      </div>

      <div className="heatmap-legend" aria-hidden="true">
        <span><i className="legend-score" /> Editorial score</span>
        <span><i className="legend-selected" /> Selected for edit</span>
      </div>
      <div className="heatmap-axis" aria-hidden="true">
        <span>00:00</span><span>{formatTime(totalTime / 2)}</span><span>{formatTime(totalTime)}</span>
      </div>
      <div className="heatmap-track" aria-hidden="true">
        {shots.shots.map((shot) => {
          const left = (shot.start / totalTime) * 100;
          const width = Math.max(((shot.end - shot.start) / totalTime) * 100, 0.2);
          const opacity = 0.28 + Math.max(0, Math.min(1, shot.composite_score)) * 0.7;
          return (
            <span
              className={`heatmap-segment${selected.has(shot.shot_id) ? " is-selected" : ""}`}
              key={shot.shot_id}
              style={{ left: `${left}%`, width: `${width}%`, opacity }}
            />
          );
        })}
      </div>

      <div className="moment-list-label">
        <span>DETECTED SHOTS</span>
        <span>SELECT A MOMENT TO INSPECT</span>
      </div>
      {shots.shots.length === 0 ? (
        <p className="empty-copy">No visual moments were returned for this edit.</p>
      ) : (
        <div className="shot-list" role="group" aria-label="Detected shots">
          {shots.shots.map((shot) => {
            const isUsed = selected.has(shot.shot_id);
            return (
              <button
                className={`shot-row${isUsed ? " is-used" : ""}${selectedShotId === shot.shot_id ? " is-focused" : ""}`}
                key={shot.shot_id}
                type="button"
                aria-pressed={selectedShotId === shot.shot_id}
                title={`${shot.shot_id} · ${shot.tags.map(readableTag).join(", ") || "No tags"} · sharpness ${shot.sharpness.toFixed(2)} · energy ${shot.visual_energy.toFixed(1)}`}
                onClick={() => onSelectShot(shot.shot_id)}
              >
                <span className="shot-row-score" style={{ opacity: 0.35 + shot.composite_score * 0.65 }} aria-hidden="true" />
                <span className="shot-row-id">{shot.shot_id}</span>
                <span className="shot-row-time">{formatTime(shot.start)}–{formatTime(shot.end)}</span>
                <span className="shot-row-tags">{shot.tags.length ? shot.tags.map(readableTag).join(" · ") : "Unclassified"}</span>
                <span className="shot-row-stats">
                  <span>ENERGY <b>{shot.visual_energy.toFixed(1)}</b></span>
                  <span>SHARP <b>{shot.sharpness.toFixed(2)}</b></span>
                </span>
                <span className="shot-row-score-value">{shot.composite_score.toFixed(2)}</span>
                <span className={`shot-selected-mark${isUsed ? " is-visible" : ""}`} aria-label={isUsed ? "Used in edit" : "Not used in edit"}>
                  {isUsed ? "IN CUT" : "—"}
                </span>
              </button>
            );
          })}
        </div>
      )}

      <div className="clip-sequence">
        <div className="moment-list-label">
          <span>FINAL CUT SEQUENCE</span>
          <span>{orderedClips.length} CLIPS · {timeline.aspect_ratio}</span>
        </div>
        {orderedClips.length === 0 ? (
          <p className="empty-copy">No clips were selected for the final cut.</p>
        ) : (
          <div className="clip-strip" role="group" aria-label="Selected clip sequence">
            {orderedClips.map((clip, index) => (
              <button
                className={`clip-card${activeClipId === clip.clip_id ? " is-active" : ""}`}
                key={clip.clip_id}
                type="button"
                aria-pressed={activeClipId === clip.clip_id}
                onClick={() => onSelectClip(clip.clip_id)}
              >
                <span className="clip-card-top">
                  <b>{String(index + 1).padStart(2, "0")}</b>
                  <span>{formatTime(clip.timeline_start)} → {formatTime(clip.timeline_end)}</span>
                </span>
                <strong>{clip.shot_id}</strong>
                <span className="clip-card-tags">{clip.tags.map(readableTag).join(" · ") || "Untitled moment"}</span>
                <span className="clip-source-time">SOURCE {formatTime(clip.in_sec)}–{formatTime(clip.out_sec)}</span>
              </button>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}
