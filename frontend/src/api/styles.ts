import type { StylePreset } from "./types";

export const stylePresets: {
  id: StylePreset;
  name: string;
  vibe: string;
}[] = [
  { id: "pov_front_row", name: "POV Front Row", vibe: "Close-up · Crowd energy" },
  { id: "trap_hype", name: "Trap Hype", vibe: "0.5s cuts · Zoom punch" },
  { id: "motivational", name: "Motivational", vibe: "Slow · Warm quote" },
  { id: "melancholic", name: "Melancholic", vibe: "Soft cuts · Cool tones" },
  { id: "kinetic_lyric_drop", name: "Kinetic Lyric Drop", vibe: "Lyrics · Beat locked" },
  { id: "festival_drop", name: "Festival Drop", vibe: "Fast · Wide stage" },
  { id: "retro_vhs", name: "Retro VHS", vibe: "Grain · Nostalgic" },
  { id: "raw_backstage", name: "Raw Backstage", vibe: "Handheld · Candid" },
  { id: "noir_bw", name: "Noir B&W", vibe: "Monochrome · Dramatic" },
  { id: "crowd_anthem", name: "Crowd Anthem", vibe: "Sing-along · Big moments" },
];

export function styleName(id: StylePreset): string {
  return stylePresets.find((style) => style.id === id)?.name ?? "POV Front Row";
}
