import { useCallback, useEffect, useState } from "react";
import { getResult, getStatus } from "./api/client";
import type { JobResult, JobStatus } from "./api/types";
import ClipList from "./components/ClipList";
import DetailsPanel from "./components/DetailsPanel";
import ExportModal from "./components/ExportModal";
import PipelineProgress from "./components/PipelineProgress";
import PromptEditor from "./components/PromptEditor";
import TimelineHeatmap from "./components/TimelineHeatmap";
import UploadPanel from "./components/UploadPanel";
import VideoPreview from "./components/VideoPreview";

export default function App() {
  const [jobId, setJobId] = useState<string | null>(null);
  const [status, setStatus] = useState<JobStatus | null>(null);
  const [result, setResult] = useState<JobResult | null>(null);
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const [resultError, setResultError] = useState<string | null>(null);
  const [loadingResult, setLoadingResult] = useState(false);
  const [version, setVersion] = useState(0);
  const [activeClipId, setActiveClipId] = useState<string | null>(null);
  const [selectedShotId, setSelectedShotId] = useState<string | null>(null);
  const [masterAudioApplied, setMasterAudioApplied] = useState(false);

  const applyResult = useCallback((nextResult: JobResult) => {
    setResult(nextResult);
    setStatus({ stage: "done", progress: 100, error: null });
    setResultError(null);
    setActiveClipId(nextResult.timeline.clips[0]?.clip_id ?? null);
    setSelectedShotId(nextResult.timeline.clips[0]?.shot_id ?? null);
    setVersion((current) => current + 1);
  }, []);

  useEffect(() => {
    if (!jobId || result) return;

    let active = true;
    let timer: number | undefined;

    const poll = async () => {
      try {
        const nextStatus = await getStatus(jobId);
        if (!active) return;

        setStatus(nextStatus);
        setConnectionError(null);

        if (nextStatus.stage === "error") return;
        if (nextStatus.stage === "done") {
          setLoadingResult(true);
          try {
            applyResult(await getResult(jobId));
          } catch (error) {
            if (active) {
              setResultError(error instanceof Error ? error.message : "The finished edit could not be loaded.");
            }
          } finally {
            if (active) setLoadingResult(false);
          }
          return;
        }

        timer = window.setTimeout(poll, 1500);
      } catch (error) {
        if (!active) return;
        setConnectionError(
          `${error instanceof Error ? error.message : "Status check failed."} Retrying in a moment…`,
        );
        timer = window.setTimeout(poll, 3000);
      }
    };

    void poll();
    return () => {
      active = false;
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [applyResult, jobId, result]);

  function startNewEdit() {
    setJobId(null);
    setStatus(null);
    setResult(null);
    setConnectionError(null);
    setResultError(null);
    setLoadingResult(false);
    setActiveClipId(null);
    setSelectedShotId(null);
    setMasterAudioApplied(false);
  }

  function handleJobCreated(id: string, hasMasterAudio: boolean) {
    setJobId(id);
    setStatus(null);
    setResult(null);
    setConnectionError(null);
    setResultError(null);
    setActiveClipId(null);
    setSelectedShotId(null);
    setMasterAudioApplied(hasMasterAudio);
  }

  async function retryResult() {
    if (!jobId || loadingResult) return;
    setLoadingResult(true);
    setResultError(null);
    try {
      applyResult(await getResult(jobId));
    } catch (error) {
      setResultError(error instanceof Error ? error.message : "The finished edit could not be loaded.");
    } finally {
      setLoadingResult(false);
    }
  }

  function selectShot(shotId: string) {
    setSelectedShotId(shotId);
    const clip = result?.timeline.clips.find((candidate) => candidate.shot_id === shotId);
    if (clip) setActiveClipId(clip.clip_id);
  }

  function selectClip(clipId: string) {
    setActiveClipId(clipId);
    const clip = result?.timeline.clips.find((candidate) => candidate.clip_id === clipId);
    if (clip) setSelectedShotId(clip.shot_id);
  }

  const activeClip = result?.timeline.clips.find((clip) => clip.clip_id === activeClipId) ?? null;
  const pipelineProgress = status?.stage === "done" ? 100 : status?.progress ?? 0;
  const pipelineLabel = status?.stage === "error"
    ? "Failed"
    : status?.stage === "done"
      ? "Complete"
      : status
        ? `${pipelineProgress}% Complete`
        : "Waiting for footage";
  const outputName = result?.video_url.split("/").pop()?.split("?")[0] ?? "output.mp4";

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="wordmark" href="#top" id="top">AfterGlow</a>
        <div className="header-actions">
          <label className="header-button" htmlFor="video-upload">
            <span aria-hidden="true">↑</span> Upload
            <span className="button-caret" aria-hidden="true">⌄</span>
          </label>
          <ExportModal jobId={jobId ?? ""} ready={Boolean(result)} />
        </div>
        <div className="header-spacer" />
        <div className="runtime-readout" aria-label="Session status">
          <span>GPU: N/A <i /> Audio: {masterAudioApplied ? "Master" : "Source"}</span>
          <span>Pipeline: {pipelineLabel}</span>
        </div>
        <div className="studio-identity">
          <strong>Studio</strong>
          <span>Hackstage Clipper</span>
        </div>
      </header>

      <main className="studio-dashboard">
        <div className="dashboard-grid">
          <section className="panel presets-panel" aria-labelledby="presets-title">
            <header className="panel-titlebar">
              <h2 id="presets-title">PRESETS</h2>
            </header>
            <UploadPanel
              onCreated={handleJobCreated}
              busy={Boolean(jobId && !result && status?.stage !== "error")}
            />
            <PipelineProgress
              status={status}
              connectionError={connectionError}
              resultError={resultError}
              loadingResult={loadingResult}
              onRetryResult={retryResult}
              onStartOver={startNewEdit}
            />
          </section>

          <section className="panel preview-workspace" aria-label="Edit preview and clips">
            <VideoPreview
              videoUrl={result?.video_url ?? null}
              version={version}
              timeline={result?.timeline ?? null}
              activeClip={activeClip}
              outputName={outputName}
            />
            {result && (
              <>
                <PromptEditor jobId={jobId ?? ""} onResult={applyResult} />
                <ClipList
                  clips={result.timeline.clips}
                  shots={result.shots.shots}
                  activeClipId={activeClipId}
                  onSelect={selectClip}
                />
              </>
            )}
          </section>

          <DetailsPanel
            timeline={result?.timeline ?? null}
            shots={result?.shots ?? null}
            masterAudioSelected={masterAudioApplied}
          />
        </div>

        <TimelineHeatmap
          shots={result?.shots ?? null}
          timeline={result?.timeline ?? null}
          selectedShotId={selectedShotId}
          activeClipId={activeClipId}
          onSelectShot={selectShot}
          onSelectClip={selectClip}
        />
      </main>
    </div>
  );
}
