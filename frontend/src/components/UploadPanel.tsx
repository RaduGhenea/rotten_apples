import { useState, type DragEvent, type FormEvent } from "react";
import { createBatch, createJob } from "../api/client";
import { stylePresets } from "../api/styles";
import type { StylePreset } from "../api/types";

export interface CreatedBatch {
  batchId: string;
  jobIds: string[];
  selectedStyles: StylePreset[];
  hasMasterAudio: boolean;
}

const legacyTemplateByStyle: Partial<Record<StylePreset, "pov_concert_cut" | "kinetic_lyrics">> = {
  pov_front_row: "pov_concert_cut",
  kinetic_lyric_drop: "kinetic_lyrics",
};

function isVideo(file: File) {
  return file.type.startsWith("video/") || /\.(mp4|mov|m4v|webm|mkv)$/i.test(file.name);
}

function isAudio(file: File) {
  return file.type.startsWith("audio/") || /\.(mp3|wav|m4a|aac|flac|ogg)$/i.test(file.name);
}

function formatBytes(bytes: number) {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export default function UploadPanel({
  onCreated,
  busy = false,
}: {
  onCreated: (batch: CreatedBatch) => void;
  busy?: boolean;
}) {
  const [video, setVideo] = useState<File | null>(null);
  const [audio, setAudio] = useState<File | null>(null);
  const [selectedStyle, setSelectedStyle] = useState<StylePreset | null>("pov_front_row");
  const [clipCount, setClipCount] = useState(1);
  const [prompt, setPrompt] = useState("");
  const [lyrics, setLyrics] = useState("");
  const [dragging, setDragging] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const selectedStyles = selectedStyle ? [selectedStyle] : [];

  function acceptVideo(file: File | undefined) {
    if (!file) return;
    if (!isVideo(file)) {
      setVideo(null);
      setError("Choose a video file to start an edit.");
      return;
    }
    setVideo(file);
    setError(null);
  }

  function acceptAudio(file: File | undefined) {
    if (!file) return;
    if (!isAudio(file)) {
      setAudio(null);
      setError("Choose an audio file for the optional master track.");
      return;
    }
    setAudio(file);
    setError(null);
  }

  function handleDrop(event: DragEvent<HTMLElement>) {
    event.preventDefault();
    setDragging(false);
    acceptVideo(event.dataTransfer.files[0]);
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!video) {
      setError("Choose a video file to start an edit.");
      return;
    }
    if (!selectedStyle) {
      setError("Choose one style preset to continue.");
      return;
    }
    if (submitting) return;

    setSubmitting(true);
    setError(null);
    try {
      const legacyTemplate = clipCount === 1
        ? legacyTemplateByStyle[selectedStyle]
        : undefined;
      if (legacyTemplate) {
        const { job_id } = await createJob({
          video,
          audio,
          template: legacyTemplate,
          artistPrompt: prompt.trim(),
          lyrics: lyrics.trim(),
        });
        onCreated({
          batchId: job_id,
          jobIds: [job_id],
          selectedStyles,
          hasMasterAudio: Boolean(audio),
        });
      } else {
        const batch = await createBatch({
          video,
          audio,
          stylePresets: selectedStyles,
          clipCount,
          artistPrompt: prompt.trim(),
        });
        if (!batch.job_ids.length) throw new Error("The batch did not return any clip jobs.");
        onCreated({
          batchId: batch.batch_id,
          jobIds: batch.job_ids,
          selectedStyles,
          hasMasterAudio: Boolean(audio),
        });
      }
      setSubmitting(false);
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "The upload could not be started.");
      setSubmitting(false);
    }
  }

  return (
    <form className="preset-controls" id="create-form" onSubmit={submit}>
      <input
        className="visually-hidden"
        id="video-upload"
        name="video"
        type="file"
        accept="video/*"
        onChange={(event) => {
          acceptVideo(event.target.files?.[0]);
          event.currentTarget.value = "";
        }}
      />
      <div
        className={`source-file${dragging ? " is-dragging" : ""}${video ? " has-file" : ""}`}
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
      >
        <span className="source-indicator" aria-hidden="true" />
        <span className="source-copy">
          <strong>{video ? video.name : "No video selected"}</strong>
          <small>{video ? formatBytes(video.size) : "Choose a video to start an edit"}</small>
        </span>
      </div>

      <div className="style-picker">
        <div className="style-picker-heading">
          <span className="field-label">STYLE PRESETS</span>
          <small>{selectedStyle ? "1 selected · click again to clear" : "None selected"}</small>
        </div>
        <div className="style-grid" role="group" aria-label="Select one style preset; click again to clear">
          {stylePresets.map((style) => {
            const selected = selectedStyle === style.id;
            return (
              <button
                className={`style-option${selected ? " is-selected" : ""}`}
                key={style.id}
                type="button"
                aria-pressed={selected}
                onClick={() => setSelectedStyle((current) => current === style.id ? null : style.id)}
              >
                <span className="style-option-name">{style.name}</span>
                <span className="style-option-vibe">{style.vibe}</span>
              </button>
            );
          })}
        </div>
      </div>

      <label className="clip-count-control" htmlFor="clip-count">
        <span className="clip-count-label">
          <span className="field-label">CLIPS TO GENERATE</span>
          <output htmlFor="clip-count">{clipCount}</output>
        </span>
        <input
          id="clip-count"
          type="range"
          min={1}
          max={5}
          step={1}
          value={clipCount}
          aria-valuetext={`${clipCount} ${clipCount === 1 ? "clip" : "clips"}`}
          onChange={(event) => setClipCount(Number(event.target.value))}
        />
        <span className="range-labels" aria-hidden="true"><span>1</span><span>5</span></span>
      </label>

      <label className="field-label" htmlFor="artist-focus">PROMPT</label>
      <textarea
        className="focus-input artist-prompt"
        id="artist-focus"
        name="artist_prompt"
        autoComplete="off"
        placeholder="Describe the moments, energy, or visual focus for this cut."
        rows={3}
        value={prompt}
        onChange={(event) => setPrompt(event.target.value)}
      />

      {/* Every job renders the two kinetic lyric variants, so lyrics help whatever style is picked. */}
      <label className="field-label" htmlFor="song-lyrics">LYRICS (OPTIONAL)</label>
      <textarea
        className="focus-input artist-prompt"
        id="song-lyrics"
        name="lyrics"
        autoComplete="off"
        placeholder="Paste the song lyrics for accurate lyric videos (recommended for non-English songs)."
        rows={4}
        value={lyrics}
        onChange={(event) => setLyrics(event.target.value)}
      />

      <div className="audio-picker-row">
        <label className="audio-picker" htmlFor="audio-upload">
          <span>
            <strong>{audio ? audio.name : "Add master audio"}</strong>
            <small>{audio ? formatBytes(audio.size) : "Optional"}</small>
          </span>
          <span className="audio-action">{audio ? "READY" : "＋"}</span>
        </label>
        <input
          className="visually-hidden"
          id="audio-upload"
          name="audio"
          type="file"
          accept="audio/*"
          onChange={(event) => {
            acceptAudio(event.target.files?.[0]);
            event.currentTarget.value = "";
          }}
        />
      </div>

      {error && <p className="inline-notice inline-notice--error" role="alert">{error}</p>}

      <div className="upload-submit-row">
        <button className="render-button" type="submit" disabled={submitting || busy}>
          <span>
            {submitting
              ? "Uploading…"
              : busy
                ? "Rendering…"
                : clipCount > 1
                  ? `Generate ${clipCount} clips`
                  : "Start render"}
          </span>
          <span aria-hidden="true">↗</span>
        </button>
      </div>
    </form>
  );
}
