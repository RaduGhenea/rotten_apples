import type { Clip, ShotsResult, Timeline } from "../api/types";

function formatTime(seconds: number) {
  const total = Math.max(0, Math.floor(seconds));
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, "0")}`;
}

function heatColor(score: number) {
  const clampedScore = Math.max(0, Math.min(1, score));
  const lightness = 59 + clampedScore * 17;
  return `hsl(218 92% ${lightness}%)`;
}

export default function TimelineHeatmap({
  shots,
  timeline,
  selectedShotId,
  activeClipId,
  onSelectShot,
  onSelectClip,
}: {
  shots: ShotsResult | null;
  timeline: Timeline | null;
  selectedShotId: string | null;
  activeClipId: string | null;
  onSelectShot: (shotId: string) => void;
  onSelectClip: (clipId: string) => void;
}) {
  const shotList = shots?.shots ?? [];
  const clips = timeline?.clips ?? [];
  const selectedShots = new Set(clips.map((clip) => clip.shot_id));
  const sourceDuration = Math.max(
    1,
    ...shotList.map((shot) => shot.end),
    ...clips.map((clip) => clip.out_sec),
  );
  const ticks = sourceDuration > 1
    ? Array.from({ length: 6 }, (_, index) => sourceDuration * index / 5)
    : [0];
  const orderedClips = [...clips].sort((a, b) => a.in_sec - b.in_sec);

  return (
    <section className="panel timeline-panel" aria-labelledby="timeline-title">
      <header className="panel-titlebar timeline-titlebar">
        <h2 id="timeline-title">TIMELINE</h2>
        <span>{shots ? `${shotList.length} shots` : "Waiting for analysis"}</span>
      </header>

      <div className="timeline-body">
        <div className="timeline-ruler" aria-hidden="true">
          {ticks.map((tick, index) => (
            <span
              key={index}
              style={{ left: `${ticks.length === 1 ? 0 : (index / (ticks.length - 1)) * 100}%` }}
            >
              {formatTime(tick)}
            </span>
          ))}
        </div>

        <div
          className={`timeline-track${shotList.length ? " has-shots" : ""}`}
          role="group"
          aria-label="Source footage timeline"
        >
          {shotList.map((shot) => {
            const left = shot.start / sourceDuration * 100;
            const width = Math.max((shot.end - shot.start) / sourceDuration * 100, 0.18);
            const isSelected = selectedShots.has(shot.shot_id);
            const isFocused = selectedShotId === shot.shot_id;
            return (
              <button
                className={`timeline-shot${isSelected ? " is-in-cut" : ""}${isFocused ? " is-focused" : ""}`}
                key={shot.shot_id}
                type="button"
                style={{
                  left: `${left}%`,
                  width: `${width}%`,
                  backgroundColor: heatColor(shot.composite_score),
                }}
                aria-label={`${shot.shot_id}, ${formatTime(shot.start)} to ${formatTime(shot.end)}, score ${Math.round(shot.composite_score * 100)}`}
                aria-pressed={isFocused}
                title={`${shot.shot_id} / Score ${Math.round(shot.composite_score * 100)} / ${shot.tags.join(", ") || "No tags"}`}
                onClick={() => onSelectShot(shot.shot_id)}
              />
            );
          })}
          {orderedClips.map((clip: Clip, index) => {
            const left = clip.in_sec / sourceDuration * 100;
            const width = Math.max((clip.out_sec - clip.in_sec) / sourceDuration * 100, 1.2);
            const active = clip.clip_id === activeClipId;
            return (
              <button
                className={`timeline-clip${active ? " is-active" : ""}`}
                key={clip.clip_id}
                type="button"
                style={{ left: `${left}%`, width: `${width}%` }}
                aria-label={`Cut ${index + 1}, ${formatTime(clip.in_sec)} to ${formatTime(clip.out_sec)}`}
                aria-pressed={active}
                onClick={() => onSelectClip(clip.clip_id)}
              />
            );
          })}
        </div>

        <div className="timeline-cut-labels" aria-hidden="true">
          {orderedClips.map((clip, index) => {
            const left = clip.in_sec / sourceDuration * 100;
            const width = Math.max((clip.out_sec - clip.in_sec) / sourceDuration * 100, 1.2);
            return (
              <span
                className={clip.clip_id === activeClipId ? "is-active" : ""}
                key={clip.clip_id}
                style={{ left: `${left + width / 2}%` }}
              >
                CUT {index + 1}
              </span>
            );
          })}
        </div>

        <div className="timeline-legend">
          <div className="score-legend" aria-label="Shot score, low to high">
            <span>Score</span>
            <i />
            <span className="legend-ends"><small>Low</small><small>High</small></span>
          </div>
          <span className="selected-legend"><i aria-hidden="true">★</i> Selected for Final Cut</span>
        </div>
      </div>
    </section>
  );
}
