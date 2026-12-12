import { useState, type DragEvent, type FormEvent } from "react";
import { createJob } from "../api/client";
import type { TemplateName } from "../api/types";

const templateOptions: {
  value: TemplateName;
  name: string;
  description: string;
}[] = [
  {
    value: "pov_concert_cut",
    name: "POV Concert",
    description: "9:16 Vertical - High-energy edit, crowd cuts, stage fire tracking",
  },
  {
    value: "kinetic_lyrics",
    name: "Kinetic Lyric Reveal",
    description: "9:16 Vertical - Trail-tracked typography, rhythm-locked cuts",
  },
];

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
  onCreated: (jobId: string, hasMasterAudio: boolean) => void;
  busy?: boolean;
}) {
  const [video, setVideo] = useState<File | null>(null);
  const [audio, setAudio] = useState<File | null>(null);
  const [template, setTemplate] = useState<TemplateName>("pov_concert_cut");
  const [prompt, setPrompt] = useState("");
  const [lyrics, setLyrics] = useState("");
  const [dragging, setDragging] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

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
    if (submitting) return;

    setSubmitting(true);
    setError(null);
    try {
      const { job_id } = await createJob({
        video,
        audio,
        template,
        artistPrompt: prompt.trim(),
        lyrics: template === "kinetic_lyrics" ? lyrics.trim() : "",
      });
      onCreated(job_id, Boolean(audio));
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

      <div className="preset-options">
        {templateOptions.map((option) => (
          <label
            className={`preset-option${template === option.value ? " is-selected" : ""}`}
            key={option.value}
          >
            <input
              className="visually-hidden"
              type="radio"
              name="template"
              value={option.value}
              checked={template === option.value}
              onChange={() => setTemplate(option.value)}
            />
            <span className="preset-copy">
              <strong>{option.name}</strong>
              <small>{option.description}</small>
            </span>
            <span className="preset-radio" aria-hidden="true" />
          </label>
        ))}
      </div>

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

      {template === "kinetic_lyrics" && (
        <>
          <label className="field-label" htmlFor="song-lyrics">LYRICS (OPTIONAL)</label>
          <textarea
            className="focus-input artist-prompt"
            id="song-lyrics"
            name="lyrics"
            autoComplete="off"
            placeholder="Paste the song lyrics for accurate timing (recommended for non-English songs)."
            rows={4}
            value={lyrics}
            onChange={(event) => setLyrics(event.target.value)}
          />
        </>
      )}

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
          <span>{submitting ? "Uploading…" : busy ? "Rendering…" : "Start render"}</span>
          <span aria-hidden="true">↗</span>
        </button>
      </div>
    </form>
  );
}
