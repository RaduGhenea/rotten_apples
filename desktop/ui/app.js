const $ = (id) => document.getElementById(id);
const lyricsEl = $("lyrics");
const videoInput = $("video");
const fileLabel = $("file-label");
const fileName = $("file-name");
const button = $("generate");
const buttonLabel = $("generate-label");
const bar = $("bar");
const errorEl = $("error");
const preview = $("preview");
const clipsEl = $("clips");
const tabsEl = $("tabs");
const editor = $("editor");
const fontSel = $("font");
const sizeIn = $("size");
const colorIn = $("color");
const captionIn = $("caption");
const highlightToggle = $("highlight-toggle");
const highlightIn = $("highlight");
const highlightColorIn = $("highlight-color");
const applyBtn = $("apply");
const exportBtn = $("export");
const downloadBtn = $("download");
const actions = $("actions");

// The preset's own highlight colour, offered when the highlight is switched on.
const PRESET_HIGHLIGHT = { cyan_pop: "#00e5ff", gold_center: "#ffd400", red_impact: "#ff2424" };

const STAGES = {
  ingest: "Preparing",
  audio: "Listening",
  vision: "Watching",
  director: "Editing",
  render: "Rendering",
};

let videoFile = null;
let busy = false;
let job = null; // { job_id, types, clips }
let activeType = null;
let current = null; // selected clip
const picked = new Set(); // clip ids ticked for MP4 download (across tabs)

function refreshButton() {
  button.disabled = busy || !videoFile || !lyricsEl.value.trim();
}

function showPreview(src) {
  preview.hidden = false;
  if (preview.src !== src) preview.src = src;
}

function setVideo(file) {
  if (!file) return;
  videoFile = file;
  fileName.textContent = file.name;
  fileLabel.classList.add("has-file");
  showPreview(URL.createObjectURL(file));
  refreshButton();
}

videoInput.addEventListener("change", () => setVideo(videoInput.files[0]));
lyricsEl.addEventListener("input", refreshButton);

// Dropping a .txt/.lrc on the lyrics field loads it; dropping a video anywhere selects it.
document.addEventListener("dragover", (e) => {
  e.preventDefault();
  lyricsEl.classList.toggle("drop", e.target === lyricsEl);
});
document.addEventListener("dragleave", () => lyricsEl.classList.remove("drop"));
document.addEventListener("drop", async (e) => {
  e.preventDefault();
  lyricsEl.classList.remove("drop");
  const file = e.dataTransfer.files[0];
  if (!file) return;
  if (file.type.startsWith("video/")) {
    setVideo(file);
  } else {
    lyricsEl.value = await file.text();
    refreshButton();
  }
});

function setProgress(stage, progress) {
  buttonLabel.textContent = `${STAGES[stage] || "Working"} ${progress}%`;
  bar.style.width = `${progress}%`;
}

function setBusy(on) {
  busy = on;
  button.classList.toggle("busy", on);
  if (!on) {
    buttonLabel.textContent = "Generate";
    bar.style.width = "0";
  }
  refreshButton();
}

function showError(message) {
  errorEl.textContent = message;
  errorEl.hidden = !message;
}

async function api(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch {}
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return res.json();
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function generate() {
  showError("");
  setBusy(true);
  buttonLabel.textContent = "Uploading";
  try {
    const form = new FormData();
    form.append("video", videoFile);
    form.append("lyrics", lyricsEl.value);
    const { job_id } = await api("/api/clips", { method: "POST", body: form });
    for (;;) {
      await sleep(1500);
      const st = await api(`/api/jobs/${job_id}/status`);
      if (st.stage === "done") break;
      if (st.stage === "failed" || st.stage === "error") throw new Error(st.error_message || st.error || "Failed");
      setProgress(st.stage, st.progress);
    }
    load(await api(`/api/jobs/${job_id}/clips`));
  } catch (err) {
    showError(err.message);
  } finally {
    setBusy(false);
  }
}

button.addEventListener("click", generate);

const fmt = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
const videoSrc = (clip) => `${clip.video_url}?v=${clip.version}`;

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

// --- result: tabs per video type, clips per tab ---------------------------------

function load(data) {
  job = data;
  activeType = data.types.length ? data.types[0].id : null;
  current = null;
  picked.clear();
  refreshDownload();
  renderTabs();
  renderClips();
}

function renderTabs() {
  tabsEl.replaceChildren();
  job.types.forEach((type) => {
    const tab = el("button", "tab" + (type.id === activeType ? " active" : ""), type.label);
    tab.type = "button";
    tab.addEventListener("click", () => {
      activeType = type.id;
      renderTabs();
      renderClips();
    });
    tabsEl.append(tab);
  });
}

function renderClips() {
  clipsEl.replaceChildren();
  const clips = job.clips.filter((c) => c.type === activeType);
  clips.forEach((clip, i) => {
    const li = el("li", "clip");
    li.dataset.id = clip.clip_id;
    const head = el("div", "clip-head");
    const pick = el("input", "pick");
    pick.type = "checkbox";
    pick.checked = picked.has(clip.clip_id);
    pick.setAttribute("aria-label", "Select for download");
    pick.addEventListener("click", (e) => e.stopPropagation());
    pick.addEventListener("change", () => {
      if (pick.checked) picked.add(clip.clip_id);
      else picked.delete(clip.clip_id);
      refreshDownload();
    });
    head.append(
      pick,
      el("span", "clip-index", String(i + 1).padStart(2, "0")),
      el("span", "clip-time", `${fmt(clip.start)} – ${fmt(clip.end)}`),
      el("span", "clip-len", `${Math.round(clip.duration)}s`),
    );
    const body = el("div", "clip-body");
    const inner = el("div");
    inner.append(el("p", "clip-desc", clip.description));
    const lyr = el("div", "clip-lyrics");
    (clip.lyrics.length ? clip.lyrics : clip.caption ? [clip.caption] : []).forEach((line) => lyr.append(el("p", "", line)));
    inner.append(lyr);
    body.append(inner);
    li.append(head, body);
    li.addEventListener("click", () => select(clip));
    clipsEl.append(li);
  });
  const keep = current && clips.find((c) => c.clip_id === current.clip_id);
  if (keep) select(keep, false);
  else if (clips.length) select(clips[0]);
  else {
    editor.hidden = true;
    actions.hidden = true;
  }
}

function select(clip, play = true) {
  current = clip;
  for (const li of clipsEl.children) li.classList.toggle("selected", li.dataset.id === clip.clip_id);
  showPreview(videoSrc(clip));
  if (play) {
    preview.currentTime = 0;
    preview.play().catch(() => {});
  }
  fillEditor(clip);
}

// --- text editor -------------------------------------------------------------

let fontsLoaded = null;

function loadFonts() {
  fontsLoaded ??= api("/api/fonts")
    .then(({ fonts }) => {
      fonts.forEach((family) => {
        const opt = el("option", "", family);
        opt.value = family;
        opt.style.fontFamily = `"${family}"`;
        fontSel.append(opt);
      });
    })
    .catch(() => {});
  return fontsLoaded;
}

async function fillEditor(clip) {
  // CTA clips: a static caption instead of sung lyrics (no word highlight).
  const hasCaption = clip.caption != null;
  editor.hidden = !clip.lyrics.length && !hasCaption;
  actions.hidden = false;
  captionIn.hidden = !hasCaption;
  captionIn.value = clip.caption ?? "";
  highlightToggle.hidden = hasCaption;
  highlightColorIn.hidden = hasCaption;
  await loadFonts();
  fontSel.value = clip.text_style.font_family;
  sizeIn.value = clip.text_style.size;
  colorIn.value = clip.text_style.color;
  highlightIn.checked = Boolean(clip.text_style.highlight_enabled);
  highlightColorIn.value = clip.text_style.highlight_color || "#ffffff";
  highlightColorIn.disabled = !highlightIn.checked;
  fontSel.style.fontFamily = `"${fontSel.value}"`;
}

fontSel.addEventListener("change", () => (fontSel.style.fontFamily = `"${fontSel.value}"`));

highlightIn.addEventListener("change", () => {
  highlightColorIn.disabled = !highlightIn.checked;
  if (highlightIn.checked && highlightColorIn.value.toLowerCase() === colorIn.value.toLowerCase()) {
    highlightColorIn.value = PRESET_HIGHLIGHT[current?.style] || "#00e5ff";
  }
});

editor.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!current || !job) return;
  const clip = current;
  applyBtn.disabled = true;
  showError("");
  try {
    const updated = await api(`/api/jobs/${job.job_id}/clips/${clip.clip_id}/style`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        font_family: fontSel.value,
        size: Math.max(24, Math.min(240, Number(sizeIn.value) || clip.text_style.size)),
        color: colorIn.value,
        highlight_enabled: clip.caption != null ? false : highlightIn.checked,
        highlight_color: highlightColorIn.value,
        ...(clip.caption != null ? { caption: captionIn.value.trim() || clip.caption } : {}),
      }),
    });
    Object.assign(clip, updated);
    if (current === clip) select(clip);
  } catch (err) {
    showError(err.message);
  } finally {
    applyBtn.disabled = false;
  }
});

// FCPXML for Final Cut / DaVinci Resolve / Premiere: native save dialog in the desktop app,
// a plain download in a browser.
exportBtn.addEventListener("click", async () => {
  if (!current || !job) return;
  exportBtn.disabled = true;
  showError("");
  try {
    if (window.pywebview?.api?.save_export) {
      await window.pywebview.api.save_export(job.job_id, current.clip_id, "fcpxml");
    } else {
      location.href = `/api/jobs/${job.job_id}/clips/${current.clip_id}/export/fcpxml`;
    }
  } catch (err) {
    showError(err.message || String(err));
  } finally {
    exportBtn.disabled = false;
  }
});

// MP4 download: the ticked clips, or the selected clip when none is ticked. Desktop app:
// a save dialog for one clip, a folder dialog for several. Browser: plain downloads.
function downloadIds() {
  return picked.size ? [...picked] : current ? [current.clip_id] : [];
}

function refreshDownload() {
  downloadBtn.textContent = picked.size > 1 ? `MP4 (${picked.size})` : "MP4";
}

downloadBtn.addEventListener("click", async () => {
  const ids = downloadIds();
  if (!ids.length || !job) return;
  downloadBtn.disabled = true;
  showError("");
  try {
    if (window.pywebview?.api?.save_mp4s) {
      await window.pywebview.api.save_mp4s(job.job_id, ids);
    } else {
      for (const id of ids) {
        const clip = job.clips.find((c) => c.clip_id === id);
        const a = el("a");
        a.href = clip.video_url;
        a.download = `${id}.mp4`;
        a.click();
        await sleep(300);
      }
    }
  } catch (err) {
    showError(err.message || String(err));
  } finally {
    downloadBtn.disabled = false;
  }
});

// Reopen a finished job: app.py <job_id> opens the window with #job=<id>.
const reopen = new URLSearchParams(location.hash.slice(1)).get("job");
if (reopen) {
  api(`/api/jobs/${reopen}/clips`).then(load).catch((err) => showError(err.message));
}
