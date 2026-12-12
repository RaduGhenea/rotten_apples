// Mirrors backend/schemas.py. Keep in sync with Pydantic contracts.

export type VariantType = "beat_cut" | "kinetic_lyric" | "long_take_pov";

export type TemplateName =
  | "pov_concert_cut"
  | "kinetic_lyrics"
  | "beat_cut"
  | "kinetic_lyric"
  | "long_take_pov";

export type ShotTag =
  | "stage_fire"
  | "stage_lights"
  | "crowd"
  | "artist_closeup"
  | "artist_entry"
  | "wide_stage"
  | "silhouette"
  | "unusable";

export type JobStage =
  | "ingest"
  | "audio"
  | "vision"
  | "director"
  | "render"
  | "done"
  | "failed"
  | "error";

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
  aspect_ratio: "9:16";
  ai_disclosure_badge: boolean;
  style_preset?: string;
  warning?: string | null;
  audio: { source_file: string; start: number; end: number };
  overlay_hook: { text: string; start: number; end: number; y_pos: number } | null;
  lyrics: { text: string; start: number; end: number }[];
  clips: Clip[];
}

export interface JobStatus {
  stage: JobStage;
  progress: number;
  error: string | null;
  error_stage?: string | null;
  error_message?: string | null;
  warnings?: string[];
}

export interface VariantResult {
  variant_id: string;
  variant_type: VariantType;
  label: string;
  style_preset: string;
  warning?: string | null;
  timeline: Timeline;
  video_url: string;
  fcpxml_url: string;
  json_url: string;
}

export interface JobResult {
  timeline: Timeline;
  shots: ShotsResult;
  video_url: string;
  variants: VariantResult[];
  warnings?: string[];
}
