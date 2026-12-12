import { useState } from "react";
import type { JobResult } from "./api/types";
import UploadPanel from "./components/UploadPanel";
import TimelineHeatmap from "./components/TimelineHeatmap";
import VideoPreview from "./components/VideoPreview";
import PromptEditor from "./components/PromptEditor";
import ExportModal from "./components/ExportModal";

export default function App() {
  const [jobId, setJobId] = useState<string | null>(null);
  const [result, setResultState] = useState<JobResult | null>(null);
  const [version, setVersion] = useState(0);
  const setResult = (r: JobResult) => {
    setResultState(r);
    setVersion((v) => v + 1);
  };

  return (
    <div className="min-h-screen p-6">
      <header className="mb-6">
        <h1 className="text-2xl font-bold">HACKSTAGE Clipper</h1>
      </header>

      <main className="grid gap-6 lg:grid-cols-[1fr_auto]">
        <section className="space-y-6">
          <UploadPanel
            onDone={(id, res) => {
              setJobId(id);
              setResult(res);
            }}
          />
          {result && <TimelineHeatmap shots={result.shots} timeline={result.timeline} />}
          {jobId && result && <PromptEditor jobId={jobId} timeline={result.timeline} onResult={setResult} />}
        </section>

        <aside className="space-y-6">
          {result && <VideoPreview videoUrl={result.video_url} version={version} />}
          {jobId && result && <ExportModal jobId={jobId} />}
        </aside>
      </main>
    </div>
  );
}
