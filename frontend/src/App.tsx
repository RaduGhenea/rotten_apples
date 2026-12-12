import { useCallback, useEffect, useState } from "react";
import { getResult, getStatus } from "./api/client";
import type { JobResult } from "./api/types";
import type { JobStatus } from "./api/types";
import UploadPanel from "./components/UploadPanel";
import TimelineHeatmap from "./components/TimelineHeatmap";
import VideoPreview from "./components/VideoPreview";
import PromptEditor from "./components/PromptEditor";
import ExportModal from "./components/ExportModal";
import PipelineProgress from "./components/PipelineProgress";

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
  }

  function handleJobCreated(id: string) {
    setJobId(id);
    setStatus(null);
    setResult(null);
    setConnectionError(null);
    setResultError(null);
    setActiveClipId(null);
    setSelectedShotId(null);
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

  return (
    <div className="studio-page">
      <div className="studio-frame">
        <aside className="studio-sidebar">
          <a className="brand-lockup" href="#top" aria-label="Hackstage Clipper home">
            <span className="brand-mark" aria-hidden="true"><i /><i /><i /></span>
            <span>
              <strong>HACKSTAGE</strong>
              <small>CLIPPER STUDIO</small>
            </span>
          </a>

          <div className="sidebar-caption">WORKSPACE</div>
          <nav className="sidebar-nav" aria-label="Workspace sections">
            <a className={!result ? "is-active" : ""} href="#create">
              <span className="nav-index">01</span> Create
            </a>
            <a
              className={result ? "is-active" : ""}
              href="#timeline"
              aria-disabled={!result}
              onClick={(event) => {
                if (!result) event.preventDefault();
              }}
            >
              <span className="nav-index">02</span> Sequence
            </a>
            <a
              href="#exports"
              aria-disabled={!result}
              onClick={(event) => {
                if (!result) event.preventDefault();
              }}
            >
              <span className="nav-index">03</span> Export
            </a>
          </nav>

          <div className="sidebar-spacer" />
          <div className="sidebar-note">
            <span className="sidebar-note-mark" aria-hidden="true">9:16</span>
            <div>
              <strong>Made for the feed</strong>
              <span>Vertical cuts, ready to post.</span>
            </div>
          </div>
          <div className="sidebar-footer">
            <span className="status-dot" aria-hidden="true" />
            LOCAL EDIT WORKSPACE
          </div>
        </aside>

        <main className="studio-main" id="top">
          <header className="topbar">
            <div className="mobile-brand">
              <span className="brand-mark" aria-hidden="true"><i /><i /><i /></span>
              <strong>HACKSTAGE</strong>
            </div>
            <span className="topbar-label">AUTOMATED ARTIST EDITS</span>
            {result ? (
              <button className="quiet-button" type="button" onClick={startNewEdit}>
                + New edit
              </button>
            ) : (
              <span className="status-pill">
                <span className="status-dot" aria-hidden="true" />
                {jobId ? "Session active" : "Studio ready"}
              </span>
            )}
          </header>

          <section className="page-intro" aria-labelledby="page-title">
            <div>
              <p className="eyebrow">THE CROWD. THE LIGHTS. THE DROP.</p>
              <h1 id="page-title">Make the moment <em>move.</em></h1>
              <p className="page-subtitle">
                Shape live footage into a vertical cut that feels like being there.
              </p>
            </div>
            {jobId && (
              <div className="session-reference">
                <span className="mono-label">CURRENT SESSION</span>
                <strong>{jobId}</strong>
              </div>
            )}
          </section>

          <nav className="section-tabs" aria-label="Edit workflow">
            <a className={!result ? "is-active" : ""} href="#create">Create</a>
            <a
              className={result ? "is-active" : ""}
              href="#timeline"
              aria-disabled={!result}
              onClick={(event) => {
                if (!result) event.preventDefault();
              }}
            >
              Sequence
            </a>
            <a
              href="#exports"
              aria-disabled={!result}
              onClick={(event) => {
                if (!result) event.preventDefault();
              }}
            >
              Deliver
            </a>
          </nav>

          {!jobId && (
            <section className="welcome-grid" id="create" aria-label="Start a new edit">
              <UploadPanel onCreated={handleJobCreated} />
              <aside className="panel session-card">
                <div className="session-card-top">
                  <span className="eyebrow">YOUR EDITING DESK</span>
                  <span className="ornament" aria-hidden="true">✳</span>
                </div>
                <h2>One performance.<br /><em>A hundred moments.</em></h2>
                <p>
                  The clipper reads the energy in your footage, finds the shots worth keeping,
                  and cuts a 9:16 story to the music.
                </p>
                <div className="session-facts">
                  <div><strong>02</strong><span>EDIT STYLES</span></div>
                  <div><strong>9:16</strong><span>VERTICAL OUTPUT</span></div>
                  <div><strong>03</strong><span>EXPORT FORMATS</span></div>
                </div>
                <div className="card-bottom-note">HUMAN-IN-THE-LOOP BY DESIGN</div>
              </aside>
            </section>
          )}

          {jobId && !result && (
            <section className="processing-grid" id="create" aria-label="Edit progress">
              <PipelineProgress
                status={status}
                connectionError={connectionError}
                resultError={resultError}
                loadingResult={loadingResult}
                onRetryResult={retryResult}
                onStartOver={startNewEdit}
              />
              <div className="panel waiting-panel">
                <div className="waiting-orbit" aria-hidden="true"><span /><span /><span /></div>
                <p className="eyebrow">NEXT UP</p>
                <h2>Your vertical preview</h2>
                <p>The finished cut will appear here with its selected shots and export options.</p>
                <span className="format-stamp">MP4&nbsp; / &nbsp;FCPXML&nbsp; / &nbsp;JSON</span>
              </div>
            </section>
          )}

          {result && (
            <section className="result-layout" aria-label="Edit results">
              <div className="result-main">
                <div className="result-banner">
                  <div>
                    <p className="eyebrow">CUT COMPLETE</p>
                    <h2>Your set, <em>reframed.</em></h2>
                  </div>
                  <span className="status-pill status-pill--complete">
                    <span className="status-dot" aria-hidden="true" />
                    Ready to review
                  </span>
                </div>
                <div id="timeline">
                  <TimelineHeatmap
                    shots={result.shots}
                    timeline={result.timeline}
                    selectedShotId={selectedShotId}
                    activeClipId={activeClipId}
                    onSelectShot={selectShot}
                    onSelectClip={selectClip}
                  />
                </div>
              </div>
              <aside className="editing-dock" aria-label="Preview and edit controls">
                <VideoPreview
                  videoUrl={result.video_url}
                  version={version}
                  timeline={result.timeline}
                  activeClip={activeClip}
                />
                <PromptEditor
                  jobId={jobId ?? ""}
                  timeline={result.timeline}
                  onResult={applyResult}
                />
                <div id="exports">
                  <ExportModal jobId={jobId ?? ""} aiDisclosure={result.timeline.ai_disclosure_badge} />
                </div>
              </aside>
            </section>
          )}

          <footer className="studio-footer">
            <span>HACKSTAGE CLIPPER</span>
            <span>AI-ASSISTED EDITING · HUMAN-LED FINISH</span>
          </footer>
        </main>
      </div>
    </div>
  );
}
