import { useCallback, useEffect, useState } from "react";
import { ApiHttpError, getResult, getStatus } from "./api/client";
import type { JobResult, JobStatus, VariantResult } from "./api/types";
import ClipList from "./components/ClipList";
import DetailsPanel from "./components/DetailsPanel";
import ExportModal from "./components/ExportModal";
import PipelineProgress from "./components/PipelineProgress";
import PromptEditor from "./components/PromptEditor";
import TimelineHeatmap from "./components/TimelineHeatmap";
import UploadPanel from "./components/UploadPanel";
import VariantGallery from "./components/VariantGallery";
import VideoPreview from "./components/VideoPreview";

export default function App() {
  const [jobId, setJobId] = useState<string | null>(null);
  const [status, setStatus] = useState<JobStatus | null>(null);
  const [result, setResult] = useState<JobResult | null>(null);
  const [activeVariantId, setActiveVariantId] = useState<string | null>(null);
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const [resultError, setResultError] = useState<string | null>(null);
  const [loadingResult, setLoadingResult] = useState(false);
  const [version, setVersion] = useState(0);
  const [activeClipId, setActiveClipId] = useState<string | null>(null);
  const [selectedShotId, setSelectedShotId] = useState<string | null>(null);
  const [masterAudioApplied, setMasterAudioApplied] = useState(false);

  const applyResult = useCallback(
    (nextResult: JobResult, preferredVariantId?: string | null) => {
      setResult(nextResult);
      setStatus((prev) => ({
        stage: "done",
        progress: 100,
        error: null,
        warnings: nextResult.warnings ?? prev?.warnings ?? [],
      }));
      setResultError(null);

      const chosenVariant: VariantResult | undefined =
        nextResult.variants.find((v) => v.variant_id === preferredVariantId) ??
        nextResult.variants[0];

      const chosenTimeline = chosenVariant?.timeline ?? nextResult.timeline;
      setActiveVariantId(chosenVariant?.variant_id ?? null);
      setActiveClipId(chosenTimeline.clips[0]?.clip_id ?? null);
      setSelectedShotId(chosenTimeline.clips[0]?.shot_id ?? null);
      setVersion((current) => current + 1);
    },
    [],
  );

  useEffect(() => {
    if (!jobId || result) return;

    let active = true;
    let timer: number | undefined;
    let consecutiveErrors = 0;

    const poll = async () => {
      try {
        const nextStatus = await getStatus(jobId);
        if (!active) return;

        consecutiveErrors = 0;
        setStatus(nextStatus);
        setConnectionError(null);

        // Immediately stop polling if the job failed so the UI never hangs indefinitely
        if (nextStatus.stage === "failed" || nextStatus.stage === "error") {
          return;
        }

        if (nextStatus.stage === "done") {
          setLoadingResult(true);
          try {
            applyResult(await getResult(jobId));
          } catch (error) {
            if (active) {
              setResultError(
                error instanceof Error ? error.message : "The finished variants could not be loaded.",
              );
            }
          } finally {
            if (active) setLoadingResult(false);
          }
          return;
        }

        timer = window.setTimeout(poll, 1500);
      } catch (error) {
        if (!active) return;

        // Stop polling immediately on HTTP 500+ or 404 server errors instead of looping forever
        if (error instanceof ApiHttpError && (error.status >= 500 || error.status === 404)) {
          setConnectionError(null);
          setStatus((prev) => ({
            stage: "failed",
            progress: prev?.progress ?? 0,
            error: error.message,
            error_stage: prev?.stage ?? "server",
            error_message: error.message,
            warnings: prev?.warnings ?? [],
          }));
          return;
        }

        consecutiveErrors += 1;
        if (consecutiveErrors >= 5) {
          const msg = error instanceof Error ? error.message : "Lost connection to backend.";
          setConnectionError(null);
          setStatus((prev) => ({
            stage: "failed",
            progress: prev?.progress ?? 0,
            error: msg,
            error_stage: prev?.stage ?? "network",
            error_message: msg,
            warnings: prev?.warnings ?? [],
          }));
          return;
        }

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
    setActiveVariantId(null);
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
    setActiveVariantId(null);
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
      applyResult(await getResult(jobId), activeVariantId);
    } catch (error) {
      setResultError(error instanceof Error ? error.message : "The finished edit could not be loaded.");
    } finally {
      setLoadingResult(false);
    }
  }

  function handleSelectVariant(variantId: string) {
    setActiveVariantId(variantId);
    const chosen = result?.variants.find((v) => v.variant_id === variantId);
    if (chosen) {
      setActiveClipId(chosen.timeline.clips[0]?.clip_id ?? null);
      setSelectedShotId(chosen.timeline.clips[0]?.shot_id ?? null);
    }
  }

  const activeVariant: VariantResult | null =
    result?.variants.find((v) => v.variant_id === activeVariantId) ??
    result?.variants[0] ??
    null;

  const activeTimeline = activeVariant?.timeline ?? result?.timeline ?? null;
  const activeVideoUrl = activeVariant?.video_url ?? result?.video_url ?? null;

  function selectShot(shotId: string) {
    setSelectedShotId(shotId);
    const clip = activeTimeline?.clips.find((candidate) => candidate.shot_id === shotId);
    if (clip) setActiveClipId(clip.clip_id);
  }

  function selectClip(clipId: string) {
    setActiveClipId(clipId);
    const clip = activeTimeline?.clips.find((candidate) => candidate.clip_id === clipId);
    if (clip) setSelectedShotId(clip.shot_id);
  }

  const activeClip = activeTimeline?.clips.find((clip) => clip.clip_id === activeClipId) ?? null;
  const isFailed = status?.stage === "failed" || status?.stage === "error";
  const pipelineProgress = status?.stage === "done" ? 100 : status?.progress ?? 0;
  const pipelineLabel = isFailed
    ? `Failed (${status?.error_stage ?? "error"})`
    : status?.stage === "done"
      ? `Complete (${result?.variants.length || 1} variants)`
      : status
        ? `${pipelineProgress}% Complete`
        : "Waiting for footage";
  const outputName = activeVariant
    ? `${activeVariant.variant_id}.mp4`
    : activeVideoUrl?.split("/").pop()?.split("?")[0] ?? "output.mp4";

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="wordmark" href="#top" id="top">AfterGlow</a>
        <div className="header-actions">
          <label className="header-button" htmlFor="video-upload">
            <span aria-hidden="true">↑</span> Upload
            <span className="button-caret" aria-hidden="true">⌄</span>
          </label>
          <ExportModal
            jobId={jobId ?? ""}
            variantId={activeVariant?.variant_id ?? null}
            ready={Boolean(result)}
          />
        </div>
        <div className="header-spacer" />
        <div className="runtime-readout" aria-label="Session status">
          <span>Batch: 5 Variants <i /> Audio: {masterAudioApplied ? "Master" : "Source"}</span>
          <span>Pipeline: {pipelineLabel}</span>
        </div>
        <div className="studio-identity">
          <strong>Studio</strong>
          <span>Hackstage Clipper</span>
        </div>
      </header>

      <main className="studio-dashboard">
        {result && result.variants.length > 0 && (
          <VariantGallery
            jobId={jobId ?? ""}
            variants={result.variants}
            activeVariantId={activeVariant?.variant_id ?? null}
            version={version}
            onSelectVariant={handleSelectVariant}
          />
        )}

        <div className="dashboard-grid">
          <section className="panel presets-panel" aria-labelledby="presets-title">
            <header className="panel-titlebar">
              <h2 id="presets-title">PRESETS</h2>
            </header>
            <UploadPanel
              onCreated={handleJobCreated}
              busy={Boolean(jobId && !result && !isFailed)}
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
              videoUrl={activeVideoUrl}
              version={version}
              timeline={activeTimeline}
              activeClip={activeClip}
              outputName={outputName}
            />
            {result && activeTimeline && (
              <>
                <PromptEditor
                  jobId={jobId ?? ""}
                  variants={result.variants}
                  activeVariantId={activeVariant?.variant_id ?? null}
                  onSelectVariant={handleSelectVariant}
                  onResult={applyResult}
                />
                <ClipList
                  clips={activeTimeline.clips}
                  shots={result.shots.shots}
                  activeClipId={activeClipId}
                  onSelect={selectClip}
                />
              </>
            )}
          </section>

          <DetailsPanel
            timeline={activeTimeline}
            shots={result?.shots ?? null}
            masterAudioSelected={masterAudioApplied}
          />
        </div>

        <TimelineHeatmap
          shots={result?.shots ?? null}
          timeline={activeTimeline}
          selectedShotId={selectedShotId}
          activeClipId={activeClipId}
          onSelectShot={selectShot}
          onSelectClip={selectClip}
        />
      </main>
    </div>
  );
}
