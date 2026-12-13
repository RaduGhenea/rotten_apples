// Mirrors backend/schemas.py. Keep in sync when the (locked) schemas change.

export type TemplateName = "pov_concert_cut" | "kinetic_lyrics";
export type StylePreset =
  | "pov_front_row"
  | "trap_hype"
  | "motivational"
  | "melancholic"
  | "kinetic_lyric_drop"
  | "festival_drop"
  | "retro_vhs"
  | "raw_backstage"
  | "noir_bw"
  | "crowd_anthem";

export type ShotTag =
  | "stage_fire"
  | "stage_lights"
  | "crowd"
  | "artist_closeup"
  | "artist_entry"
  | "wide_stage"
  | "silhouette"
  | "unusable";

export type JobStage = "ingest" | "audio" | "vision" | "director" | "render" | "done" | "error";

export type ExportFormat = "fcpxml" | "json" | "mp4";

export interface Shot {
  shot_id: string;
  start: number;
  end: number;
  sharpness: number;
  motion: number;
  tags: ShotTag[];
  visual_energy: number;
  subject_x_center: number;
  composite_score: number;
  keyframe_path: string;
}

export interface ShotsResult {
  video_width: number;
  video_height: number;
  fps: number;
  shots: Shot[];
}

export interface Clip {
  clip_id: string;
  shot_id: string;
  source_file: string;
  in_sec: number;
  out_sec: number;
  timeline_start: number;
  timeline_end: number;
  crop_x: number;
  tags: ShotTag[];
}

export interface Timeline {
  job_id: string;
  template: TemplateName;
  style_preset?: StylePreset;
  label?: string;
  aspect_ratio: "9:16";
  ai_disclosure_badge: boolean;
  audio: { source_file: string; start: number; end: number };
  overlay_hook: { text: string; start: number; end: number; y_pos: number } | null;
  lyrics: { text: string; start: number; end: number }[];
  clips: Clip[];
  /** Timeline seconds of the cut sound effect (hype_beat build-up); empty/absent = none. */
  sfx_timestamps?: number[];
}

export interface JobStatus {
  stage: JobStage;
  progress: number;
  error: string | null;
}

export interface JobResult {
  timeline: Timeline;
  shots: ShotsResult;
  video_url: string;
}

export interface BatchCreated {
  batch_id: string;
  job_ids: string[];
}
