import { useState, type DragEvent, type FormEvent } from "react";
import { createJob } from "../api/client";
import type { TemplateName } from "../api/types";

const templateOptions: {
  value: TemplateName;
  number: string;
  name: string;
  description: string;
}[] = [
  {
    value: "pov_concert_cut",
    number: "01",
    name: "POV concert cut",
    description: "A fast, visceral cut with a native hook.",
  },
  {
    value: "kinetic_lyrics",
    number: "02",
    name: "Kinetic lyric reveal",
    description: "Performance footage with timed lyric reveals.",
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

export default function UploadPanel({ onCreated }: { onCreated: (jobId: string) => void }) {
  const [video, setVideo] = useState<File | null>(null);
  const [audio, setAudio] = useState<File | null>(null);
  const [template, setTemplate] = useState<TemplateName>("pov_concert_cut");
  const [prompt, setPrompt] = useState("");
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

  function handleDrop(event: DragEvent<HTMLLabelElement>) {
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
      const { job_id } = await createJob({ video, audio, template, artistPrompt: prompt.trim() });
      onCreated(job_id);
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "The upload could not be started.");
      setSubmitting(false);
    }
  }

  return (
    <form className="panel upload-panel" id="create-form" onSubmit={submit}>
      <div className="panel-heading">
        <div>
          <p className="eyebrow">01 / SOURCE MATERIAL</p>
          <h2>Start with the footage.</h2>
        </div>
        <span className="step-stamp">01</span>
      </div>

      <label
        className={`upload-dropzone${dragging ? " is-dragging" : ""}${video ? " has-file" : ""}`}
        htmlFor="video-upload"
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
      >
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
        <span className="upload-glyph" aria-hidden="true">
          {video ? "✓" : "↑"}
        </span>
        <span className="upload-copy">
          <strong>{video ? video.name : "Drop the performance footage here"}</strong>
          <span>{video ? `${formatBytes(video.size)} · Select to replace` : "or browse files · MP4, MOV, WebM"}</span>
        </span>
        <span className="browse-cue">{video ? "REPLACE" : "BROWSE"}</span>
      </label>

      <div className="upload-secondary-row">
        <label className="audio-picker" htmlFor="audio-upload">
          <span className="audio-glyph" aria-hidden="true">♫</span>
          <span>
            <strong>{audio ? audio.name : "Add a master audio track"}</strong>
            <small>{audio ? `${formatBytes(audio.size)} · Select to replace` : "Optional · uses source audio if omitted"}</small>
          </span>
          <span className="audio-action">{audio ? "CHANGE" : "ADD AUDIO"}</span>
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

      <fieldset className="template-fieldset">
        <legend className="field-label">CHOOSE YOUR CUT LANGUAGE</legend>
        <div className="template-options">
          {templateOptions.map((option) => (
            <label
              className={`template-option${template === option.value ? " is-selected" : ""}`}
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
              <span className="template-number">{option.number}</span>
              <span className="template-copy">
                <strong>{option.name}</strong>
                <small>{option.description}</small>
              </span>
              <span className="template-radio" aria-hidden="true" />
            </label>
          ))}
        </div>
      </fieldset>

      <label className="field-label" htmlFor="artist-focus">ARTIST / VIBE FOCUS <span>OPTIONAL</span></label>
      <textarea
        className="focus-input"
        id="artist-focus"
        name="artist_prompt"
        autoComplete="off"
        placeholder="e.g. Keep the artist close, then open up to the crowd…"
        rows={2}
        value={prompt}
        onChange={(event) => setPrompt(event.target.value)}
      />

      {error && <p className="inline-notice inline-notice--error" role="alert">{error}</p>}

      <div className="upload-submit-row">
        <span className="mono-label">Your original footage stays in this job workspace.</span>
        <button className="primary-button" type="submit" disabled={submitting}>
          <span>{submitting ? "Sending footage…" : "Build my edit"}</span>
          <span className="button-arrow" aria-hidden="true">↗</span>
        </button>
      </div>
    </form>
  );
}
