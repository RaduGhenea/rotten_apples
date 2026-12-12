import { exportUrl } from "../api/client";
import type { VariantResult, VariantType } from "../api/types";

const BADGE_LABELS: Record<VariantType, string> = {
  beat_cut: "Beat-Cut POV",
  kinetic_lyric: "Kinetic Lyrics",
  long_take_pov: "7-8s Long-Take POV",
};

function formatDuration(seconds: number) {
  return `${Math.max(0, seconds).toFixed(1)}s`;
}

export default function VariantGallery({
  jobId,
  variants,
  activeVariantId,
  version,
  onSelectVariant,
}: {
  jobId: string;
  variants: VariantResult[];
  activeVariantId: string | null;
  version: number;
  onSelectVariant: (variantId: string) => void;
}) {
  if (!variants.length) return null;

  return (
    <section className="panel variant-gallery-panel" aria-labelledby="variants-heading">
      <header className="panel-titlebar timeline-titlebar">
        <h2 id="variants-heading">GENERATED VARIANTS ({variants.length})</h2>
        <span>2× Beat-Cut POV · 2× Kinetic Lyrics · 1× 7–8s Long-Take POV</span>
      </header>

      <div className="variant-grid">
        {variants.map((variant) => {
          const isSelected = variant.variant_id === activeVariantId;
          const dur = variant.timeline.audio.end - variant.timeline.audio.start;
          const cuts = variant.timeline.clips.length;
          const src = `${variant.video_url}${variant.video_url.includes("?") ? "&" : "?"}v=${version}`;
          const captionPreview =
            variant.timeline.overlay_hook?.text ||
            (variant.timeline.lyrics.length
              ? variant.timeline.lyrics.map((l) => l.text).slice(0, 2).join(" / ")
              : "Clean visual cut");

          return (
            <article
              key={variant.variant_id}
              className={`variant-card${isSelected ? " is-selected" : ""}`}
            >
              <div className="variant-card-top">
                <span className={`variant-badge variant-badge--${variant.variant_type}`}>
                  {BADGE_LABELS[variant.variant_type]}
                </span>
                <span className="variant-stats">
                  {formatDuration(dur)} · {cuts === 1 ? "1 uncut take" : `${cuts} cuts`}
                </span>
              </div>

              <h3 className="variant-title">{variant.label}</h3>

              <div className="variant-video-wrap">
                <video
                  key={src}
                  src={src}
                  controls
                  playsInline
                  preload="metadata"
                  aria-label={`${variant.label} vertical preview`}
                />
              </div>

              <p className="variant-caption" title={captionPreview}>
                {captionPreview}
              </p>

              {variant.warning && (
                <p className="variant-warning" role="status">
                  {variant.warning}
                </p>
              )}

              <div className="variant-actions">
                <div className="variant-downloads" aria-label={`Downloads for ${variant.label}`}>
                  <a
                    className="variant-dl-btn"
                    href={exportUrl(jobId, "mp4", variant.variant_id)}
                    download
                  >
                    MP4
                  </a>
                  <a
                    className="variant-dl-btn"
                    href={variant.fcpxml_url || exportUrl(jobId, "fcpxml", variant.variant_id)}
                    download
                  >
                    FCPXML
                  </a>
                  <a
                    className="variant-dl-btn"
                    href={variant.json_url || exportUrl(jobId, "json", variant.variant_id)}
                    download
                  >
                    JSON
                  </a>
                </div>

                <button
                  type="button"
                  className={`variant-select-btn${isSelected ? " is-active" : ""}`}
                  aria-pressed={isSelected}
                  onClick={() => onSelectVariant(variant.variant_id)}
                >
                  {isSelected ? "Selected for Re-Edit ✓" : "Inspect & Re-Edit"}
                </button>
              </div>
            </article>
          );
        })}
      </div>
    </section>
  );
}
