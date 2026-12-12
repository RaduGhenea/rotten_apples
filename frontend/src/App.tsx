import { useCallback, useEffect, useRef, useState } from "react";
import { getResult, getStatus } from "./api/client";
import { styleName } from "./api/styles";
import type { JobResult, JobStatus, StylePreset } from "./api/types";
import ClipList from "./components/ClipList";
import DetailsPanel from "./components/DetailsPanel";
import ExportModal from "./components/ExportModal";
import PipelineProgress from "./components/PipelineProgress";
import PromptEditor from "./components/PromptEditor";
import TimelineHeatmap from "./components/TimelineHeatmap";
import UploadPanel, { type CreatedBatch } from "./components/UploadPanel";
import VideoPreview from "./components/VideoPreview";

interface ClipJobState {
  jobId: string;
  stylePreset: StylePreset;
  status: JobStatus | null;
  result: JobResult | null;
  connectionError: string | null;
  resultError: string | null;
  loadingResult: boolean;
}

function isTerminal(status: JobStatus | null) {
  return status?.stage === "done" || status?.stage === "error";
}

export default function App() {
  const [jobs, setJobs] = useState<ClipJobState[]>([]);
  const [jobIds, setJobIds] = useState<string[]>([]);
  const [batchId, setBatchId] = useState<string | null>(null);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [version, setVersion] = useState(0);
  const [activeClipId, setActiveClipId] = useState<string | null>(null);
  const [selectedShotId, setSelectedShotId] = useState<string | null>(null);
  const [masterAudioApplied, setMasterAudioApplied] = useState(false);
  const loadedResults = useRef(new Set<string>());

  const updateJob = useCallback((id: string, update: (entry: ClipJobState) => ClipJobState) => {
    setJobs((current) => current.map((entry) => entry.jobId === id ? update(entry) : entry));
  }, []);

  const applyResult = useCallback((id: string, nextResult: JobResult) => {
    updateJob(id, (entry) => ({
      ...entry,
      result: nextResult,
      status: { stage: "done", progress: 100, error: null },
      connectionError: null,
      resultError: null,
      loadingResult: false,
    }));
    loadedResults.current.add(id);
    setVersion((current) => current + 1);
  }, [updateJob]);

  useEffect(() => {
    if (!jobIds.length) return;

    let active = true;
    let timer: number | undefined;

    const poll = async () => {
      const statuses = await Promise.all(jobIds.map(async (id) => {
        try {
          return { jobId: id, status: await getStatus(id), connectionError: null };
        } catch (error) {
          return {
            jobId: id,
            status: null,
            connectionError: `${error instanceof Error ? error.message : "Status check failed."} Retrying…`,
          };
        }
      }));
      if (!active) return;

      const statusById = new Map(statuses.map((item) => [item.jobId, item]));
      setJobs((current) => current.map((entry) => {
        const next = statusById.get(entry.jobId);
        return next
          ? {
              ...entry,
              status: next.status ?? entry.status,
              connectionError: next.connectionError,
            }
          : entry;
      }));

      const resultsToLoad = statuses.filter(
        (item) => item.status?.stage === "done" && !loadedResults.current.has(item.jobId),
      );
      if (resultsToLoad.length) {
        setJobs((current) => current.map((entry) =>
          resultsToLoad.some((item) => item.jobId === entry.jobId)
            ? { ...entry, loadingResult: true, resultError: null }
            : entry,
        ));

        const resultResponses = await Promise.all(resultsToLoad.map(async ({ jobId: id }) => {
          try {
            return { jobId: id, result: await getResult(id), error: null };
          } catch (error) {
            return {
              jobId: id,
              result: null,
              error: error instanceof Error ? error.message : "The finished edit could not be loaded.",
            };
          }
        }));
        if (!active) return;

        for (const response of resultResponses) {
          if (response.result) {
            applyResult(response.jobId, response.result);
          } else {
            updateJob(response.jobId, (entry) => ({
              ...entry,
              loadingResult: false,
              resultError: response.error,
            }));
          }
        }
      }

      const shouldContinue = statuses.some(({ jobId: id, status }) =>
        !status || !isTerminal(status) || (status.stage === "done" && !loadedResults.current.has(id)),
      );
      if (shouldContinue) timer = window.setTimeout(() => void poll(), 1500);
    };

    void poll();
    return () => {
      active = false;
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [applyResult, jobIds, updateJob]);

  useEffect(() => {
    const firstClip = jobs.find((entry) => entry.jobId === activeJobId)?.result?.timeline.clips[0];
    setActiveClipId(firstClip?.clip_id ?? null);
    setSelectedShotId(firstClip?.shot_id ?? null);
  }, [activeJobId, jobs.find((entry) => entry.jobId === activeJobId)?.result]);

  function startNewEdit() {
    loadedResults.current = new Set();
    setJobs([]);
    setJobIds([]);
    setBatchId(null);
    setActiveJobId(null);
    setActiveClipId(null);
    setSelectedShotId(null);
    setMasterAudioApplied(false);
  }

  function handleBatchCreated(batch: CreatedBatch) {
    const entries = batch.jobIds.map((id, index): ClipJobState => ({
      jobId: id,
      stylePreset: batch.selectedStyles[index % batch.selectedStyles.length] ?? "pov_front_row",
      status: null,
      result: null,
      connectionError: null,
      resultError: null,
      loadingResult: false,
    }));
    loadedResults.current = new Set();
    setJobs(entries);
    setJobIds(batch.jobIds);
    setBatchId(batch.batchId);
    setActiveJobId(batch.jobIds[0] ?? null);
    setActiveClipId(null);
    setSelectedShotId(null);
    setMasterAudioApplied(batch.hasMasterAudio);
  }

  async function retryResult() {
    if (!activeJob || activeJob.loadingResult) return;
    const id = activeJob.jobId;
    updateJob(id, (entry) => ({ ...entry, loadingResult: true, resultError: null }));
    try {
      applyResult(id, await getResult(id));
    } catch (error) {
      updateJob(id, (entry) => ({
        ...entry,
        loadingResult: false,
        resultError: error instanceof Error ? error.message : "The finished edit could not be loaded.",
      }));
    }
  }

  function selectShot(shotId: string) {
    setSelectedShotId(shotId);
    const clip = activeResult?.timeline.clips.find((candidate) => candidate.shot_id === shotId);
    if (clip) setActiveClipId(clip.clip_id);
  }

  function selectClip(clipId: string) {
    setActiveClipId(clipId);
    const clip = activeResult?.timeline.clips.find((candidate) => candidate.clip_id === clipId);
    if (clip) setSelectedShotId(clip.shot_id);
  }

  const activeJob = jobs.find((entry) => entry.jobId === activeJobId) ?? null;
  const activeResult = activeJob?.result ?? null;
  const activeStatus = activeJob?.status ?? null;
  const activeClip = activeResult?.timeline.clips.find((clip) => clip.clip_id === activeClipId) ?? null;
  const pipelineProgress = activeStatus?.stage === "done" ? 100 : activeStatus?.progress ?? 0;
  const pipelineLabel = activeStatus?.stage === "error"
    ? "Failed"
    : activeStatus?.stage === "done"
      ? "Complete"
      : activeStatus
        ? `${pipelineProgress}% Complete`
        : "Waiting for footage";
  const outputName = activeResult?.video_url.split("/").pop()?.split("?")[0] ?? "output.mp4";
  const isBusy = jobs.some((entry) => !isTerminal(entry.status));
  const activeStyle = activeResult?.timeline.style_preset ?? activeJob?.stylePreset ?? "pov_front_row";

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="wordmark" href="#top" id="top">AfterGlow</a>
        <div className="header-actions">
          <label className="header-button" htmlFor="video-upload">
            <span aria-hidden="true">↑</span> Upload
            <span className="button-caret" aria-hidden="true">⌄</span>
          </label>
          <ExportModal jobId={activeJobId ?? ""} ready={Boolean(activeResult)} />
        </div>
        <div className="header-spacer" />
        <div className="runtime-readout" aria-label="Session status">
          <span>GPU: N/A <i /> Audio: {masterAudioApplied ? "Master" : "Source"}</span>
          <span>Pipeline: {jobs.length > 1 ? `${jobs.filter((entry) => entry.result).length}/${jobs.length} clips ready` : pipelineLabel}</span>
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
              onCreated={handleBatchCreated}
              busy={isBusy}
            />
            <PipelineProgress
              status={activeStatus}
              connectionError={activeJob?.connectionError ?? null}
              resultError={activeJob?.resultError ?? null}
              loadingResult={activeJob?.loadingResult ?? false}
              onRetryResult={retryResult}
              onStartOver={startNewEdit}
            />
          </section>

          <section className="panel preview-workspace" aria-label="Edit preview and clips">
            {jobs.length > 0 && (
              <div className="clip-gallery">
                <div className="clip-gallery-heading">
                  <h2>GENERATED CLIPS</h2>
                  <span>{jobs.filter((entry) => entry.result).length}/{jobs.length} ready</span>
                </div>
                <div className="clip-gallery-tabs" aria-label={`Batch ${batchId ?? ""}`}>
                  {jobs.map((entry, index) => {
                    const style = entry.result?.timeline.style_preset ?? entry.stylePreset;
                    const progress = entry.status?.stage === "done"
                      ? 100
                      : entry.status?.stage === "error"
                        ? 0
                        : Math.max(0, Math.min(100, entry.status?.progress ?? 0));
                    const tabLabel = entry.result?.timeline.label?.trim()
                      || `Clip ${index + 1} · ${styleName(style)}`;
                    const stateLabel = entry.status?.stage === "error"
                      ? "Failed"
                      : entry.result
                        ? "Ready"
                        : entry.resultError
                          ? "Result unavailable"
                          : entry.connectionError
                            ? "Reconnecting"
                            : entry.status
                              ? `${progress}% · ${entry.status.stage}`
                              : "Queued";
                    return (
                      <button
                        className={`clip-gallery-tab${entry.jobId === activeJobId ? " is-active" : ""}${entry.status?.stage === "error" ? " has-error" : ""}`}
                        key={entry.jobId}
                        type="button"
                        aria-pressed={entry.jobId === activeJobId}
                        onClick={() => setActiveJobId(entry.jobId)}
                      >
                        <span className="clip-gallery-tab-title">{tabLabel}</span>
                        <span className="clip-gallery-progress" aria-hidden="true">
                          <span style={{ width: `${progress}%` }} />
                        </span>
                        <span className="clip-gallery-tab-state">{stateLabel}</span>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
            <VideoPreview
              videoUrl={activeResult?.video_url ?? null}
              version={version}
              timeline={activeResult?.timeline ?? null}
              activeClip={activeClip}
              outputName={outputName}
              clipLabel={activeResult?.timeline.label || `Clip ${Math.max(1, jobs.findIndex((entry) => entry.jobId === activeJobId) + 1)} · ${styleName(activeStyle)}`}
            />
          </section>

          <DetailsPanel
            timeline={activeResult?.timeline ?? null}
            shots={activeResult?.shots ?? null}
            masterAudioSelected={masterAudioApplied}
          />

          <section className="panel edit-controls-panel" aria-label="Refine and clips">
            {activeResult ? (
              <>
                <PromptEditor
                  jobId={activeJobId ?? ""}
                  onResult={(nextResult) => activeJobId && applyResult(activeJobId, nextResult)}
                />
                <ClipList
                  clips={activeResult.timeline.clips}
                  shots={activeResult.shots.shots}
                  activeClipId={activeClipId}
                  onSelect={selectClip}
                />
              </>
            ) : (
              <div className="edit-controls-placeholder">
                <h2>REFINE</h2>
                <p>Refine options appear after the first render.</p>
                <h2>CLIPS</h2>
                <p>Selected clips will appear here.</p>
              </div>
            )}
          </section>

        </div>

        <TimelineHeatmap
          shots={activeResult?.shots ?? null}
          timeline={activeResult?.timeline ?? null}
          selectedShotId={selectedShotId}
          activeClipId={activeClipId}
          onSelectShot={selectShot}
          onSelectClip={selectClip}
        />
      </main>
    </div>
  );
}
