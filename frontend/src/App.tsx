import { useCallback, useEffect, useRef, useState } from "react";
import { getResult, getStatus } from "./api/client";
import { styleName } from "./api/styles";
import type { JobResult, JobStatus, StylePreset } from "./api/types";
import ClipList from "./components/ClipList";
import DetailsPanel from "./components/DetailsPanel";
import ExportModal from "./components/ExportModal";
import GeneratedVideoGallery from "./components/GeneratedVideoGallery";
import PipelineProgress from "./components/PipelineProgress";
import PromptEditor from "./components/PromptEditor";
import TimelineHeatmap from "./components/TimelineHeatmap";
import UploadPanel, { type CreatedBatch } from "./components/UploadPanel";
import VideoPreview from "./components/VideoPreview";

interface ClipJobState {
  jobId: string;
  stylePreset: StylePreset;
  resultVersion: number;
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
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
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
      resultVersion: entry.resultVersion + 1,
      status: { stage: "done", progress: 100, error: null },
      connectionError: null,
      resultError: null,
      loadingResult: false,
    }));
    loadedResults.current.add(id);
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
    setActiveJobId(null);
    setActiveClipId(null);
    setSelectedShotId(null);
    setMasterAudioApplied(false);
  }

  function handleBatchCreated(batch: CreatedBatch) {
    const entries = batch.jobIds.map((id, index): ClipJobState => ({
      jobId: id,
      stylePreset: batch.selectedStyles[index % batch.selectedStyles.length] ?? "pov_front_row",
      resultVersion: 0,
      status: null,
      result: null,
      connectionError: null,
      resultError: null,
      loadingResult: false,
    }));
    loadedResults.current = new Set();
    setJobs(entries);
    setJobIds(batch.jobIds);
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
  const activeResultVersion = activeJob?.resultVersion ?? 0;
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
  const readyCount = jobs.filter((entry) => entry.result).length;
  const sessionLabel = jobs.length > 1
    ? `${readyCount} of ${jobs.length} ready`
    : activeStatus
      ? pipelineLabel
      : "Ready";

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="#top" id="top" aria-label="AfterGlow home">
          <span className="brand-mark" aria-hidden="true">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
              <path d="M3 9v6M7 5v14M11 8v8M15 3v18M19 7v10M22 10v4" />
            </svg>
          </span>
          <span className="brand-name">AfterGlow</span>
        </a>
        <div className="top-actions">
          <span className={`status-pill${activeStatus?.stage === "error" ? " is-error" : ""}`}>
            {sessionLabel}
          </span>
          <ExportModal jobId={activeJobId ?? ""} ready={Boolean(activeResult)} />
        </div>
      </header>

      <main className="workspace">
        <aside className="left-col" aria-label="Edit settings">
          <section className="panel settings-panel" aria-labelledby="settings-title">
            <header className="panel-heading">
              <h2 id="settings-title">Video settings</h2>
            </header>
            <UploadPanel
              onCreated={handleBatchCreated}
              busy={isBusy}
            />
          </section>

          <section className="panel progress-panel">
            <PipelineProgress
              status={activeStatus}
              connectionError={activeJob?.connectionError ?? null}
              resultError={activeJob?.resultError ?? null}
              loadingResult={activeJob?.loadingResult ?? false}
              onRetryResult={retryResult}
              onStartOver={startNewEdit}
            />
          </section>

          <DetailsPanel
            timeline={activeResult?.timeline ?? null}
            shots={activeResult?.shots ?? null}
            masterAudioSelected={masterAudioApplied}
          />
        </aside>

        <div className="right-col">
          <section className="panel preview-panel" aria-label="Rendered video previews">
            <header className="preview-heading">
              <h2>Preview</h2>
              {jobs.length > 0 && <span className="tiny-pill">{readyCount} of {jobs.length} ready</span>}
            </header>
            <div className="preview-showcase">
              <VideoPreview
                videoUrl={activeResult?.video_url ?? null}
                version={activeResultVersion}
                timeline={activeResult?.timeline ?? null}
                activeClip={activeClip}
                outputName={outputName}
                clipLabel={activeResult?.timeline.label || `Clip ${Math.max(1, jobs.findIndex((entry) => entry.jobId === activeJobId) + 1)} · ${styleName(activeStyle)}`}
              />
              <GeneratedVideoGallery
                jobs={jobs}
                activeJobId={activeJobId}
                onSelect={setActiveJobId}
              />
            </div>
          </section>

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
              <p className="empty-note">Refine and clip controls appear after the first render.</p>
            )}
          </section>
          <TimelineHeatmap
            shots={activeResult?.shots ?? null}
            timeline={activeResult?.timeline ?? null}
            selectedShotId={selectedShotId}
            activeClipId={activeClipId}
            onSelectShot={selectShot}
            onSelectClip={selectClip}
          />
        </div>
      </main>
    </div>
  );
}
