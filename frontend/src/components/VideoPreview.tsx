// TODO(Dev 5): phone-frame styling.
// `version` changes after every (re-)render so the player reloads output.mp4.
export default function VideoPreview({ videoUrl, version }: { videoUrl: string; version: number }) {
  const src = `${videoUrl}?v=${version}`;
  return (
    <div className="aspect-[9/16] w-[360px] overflow-hidden rounded-3xl border border-neutral-800 bg-black">
      <video key={src} src={src} controls className="h-full w-full" />
    </div>
  );
}
