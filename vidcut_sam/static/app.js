const state = {
  project: null,
  object: null,
  currentFrame: 0,
  promptPoint: null,
  propagation: [],
};

const els = {
  videoInput: document.querySelector("#videoInput"),
  uploadBtn: document.querySelector("#uploadBtn"),
  promptBtn: document.querySelector("#promptBtn"),
  correctBtn: document.querySelector("#correctBtn"),
  propagateBtn: document.querySelector("#propagateBtn"),
  exportBtn: document.querySelector("#exportBtn"),
  labelInput: document.querySelector("#labelInput"),
  toleranceInput: document.querySelector("#toleranceInput"),
  frameImage: document.querySelector("#frameImage"),
  maskImage: document.querySelector("#maskImage"),
  mediaFrame: document.querySelector("#mediaFrame"),
  emptyState: document.querySelector("#emptyState"),
  timeline: document.querySelector("#timeline"),
  objectList: document.querySelector("#objectList"),
  driftList: document.querySelector("#driftList"),
  frameTitle: document.querySelector("#frameTitle"),
  pointerOutput: document.querySelector("#pointerOutput"),
  artifactOutput: document.querySelector("#artifactOutput"),
  statusDot: document.querySelector("#statusDot"),
  statusText: document.querySelector("#statusText"),
};

els.uploadBtn.addEventListener("click", uploadVideo);
els.promptBtn.addEventListener("click", createObject);
els.correctBtn.addEventListener("click", correctObject);
els.propagateBtn.addEventListener("click", propagateObject);
els.exportBtn.addEventListener("click", exportObject);
els.mediaFrame.addEventListener("click", setPromptPoint);

async function uploadVideo() {
  const file = els.videoInput.files?.[0];
  if (!file) {
    setStatus("Choose a video", "error");
    return;
  }

  setUploadBusy(true);
  setStatus("Uploading and extracting frames", "active");
  try {
    const data = new FormData();
    data.append("video", file);
    const response = await fetch("/api/projects", { method: "POST", body: data });
    if (!response.ok) {
      setStatus(await readError(response), "error");
      return;
    }

    state.project = await response.json();
    state.object = null;
    state.currentFrame = 0;
    state.promptPoint = null;
    state.propagation = [];
    els.promptBtn.disabled = true;
    els.correctBtn.disabled = true;
    els.propagateBtn.disabled = true;
    els.exportBtn.disabled = true;
    els.artifactOutput.textContent = `Project ${state.project.project_id}\n${state.project.frame_count} frames, ${state.project.width}x${state.project.height}`;
    renderTimeline();
    renderObjects();
    renderDrift();
    await loadFrame(0);
    setStatus("Project ready", "active");
  } catch (error) {
    setStatus(error instanceof Error ? error.message : "Upload failed", "error");
  } finally {
    setUploadBusy(false);
  }
}

async function setPromptPoint(event) {
  if (!state.project || !els.frameImage.naturalWidth) return;
  const rect = els.frameImage.getBoundingClientRect();
  if (
    event.clientX < rect.left ||
    event.clientX > rect.right ||
    event.clientY < rect.top ||
    event.clientY > rect.bottom
  ) {
    return;
  }

  const x = Math.floor((event.clientX - rect.left) * (els.frameImage.naturalWidth / rect.width));
  const y = Math.floor((event.clientY - rect.top) * (els.frameImage.naturalHeight / rect.height));
  state.promptPoint = { x, y };
  els.pointerOutput.textContent = `x ${x}, y ${y}`;
  els.promptBtn.disabled = Boolean(state.object);
  els.correctBtn.disabled = !state.object;
}

async function createObject() {
  if (!state.project || !state.promptPoint) return;

  setStatus("Segmenting", "active");
  const response = await fetch(`/api/projects/${state.project.project_id}/objects`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      frame_index: state.currentFrame,
      x: state.promptPoint.x,
      y: state.promptPoint.y,
      label: els.labelInput.value || "target",
      tolerance: Number(els.toleranceInput.value || 18),
    }),
  });
  if (!response.ok) {
    setStatus(await readError(response), "error");
    return;
  }

  state.object = await response.json();
  state.propagation = [{ frame_index: state.currentFrame, mask_area: state.object.mask_area }];
  els.promptBtn.disabled = true;
  els.correctBtn.disabled = !state.promptPoint;
  els.propagateBtn.disabled = false;
  els.exportBtn.disabled = false;
  renderObjects();
  renderDrift();
  await loadMask(state.currentFrame);
  setStatus("Object ready", "active");
}

async function correctObject() {
  if (!state.project || !state.object || !state.promptPoint) return;

  setStatus("Correcting", "active");
  const response = await fetch(
    `/api/projects/${state.project.project_id}/objects/${state.object.object_id}/corrections`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        frame_index: state.currentFrame,
        x: state.promptPoint.x,
        y: state.promptPoint.y,
        label: state.object.label,
        tolerance: Number(els.toleranceInput.value || 18),
      }),
    },
  );
  if (!response.ok) {
    setStatus(await readError(response), "error");
    return;
  }

  const correction = await response.json();
  state.propagation = state.propagation.filter((frame) => frame.frame_index !== correction.frame_index);
  state.propagation.push({ frame_index: correction.frame_index, mask_area: correction.mask_area });
  state.propagation.sort((left, right) => left.frame_index - right.frame_index);
  renderObjects();
  renderDrift();
  await loadMask(state.currentFrame);
  setStatus("Correction ready", "active");
}

async function propagateObject() {
  if (!state.project || !state.object) return;

  setStatus("Propagating", "active");
  const response = await fetch(
    `/api/projects/${state.project.project_id}/objects/${state.object.object_id}/propagate`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ start_frame: state.currentFrame, end_frame: state.project.frame_count - 1 }),
    },
  );
  if (!response.ok) {
    setStatus(await readError(response), "error");
    return;
  }

  const data = await response.json();
  state.propagation = data.frames;
  renderDrift();
  renderTimeline();
  await loadMask(state.currentFrame);
  setStatus("Propagation ready", "active");
}

async function exportObject() {
  if (!state.project || !state.object) return;

  setStatus("Exporting", "active");
  const response = await fetch(
    `/api/projects/${state.project.project_id}/objects/${state.object.object_id}/exports`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ formats: ["alpha_frames", "alpha_video", "mask_pngs", "trajectory", "coco", "yolo"] }),
    },
  );
  if (!response.ok) {
    setStatus(await readError(response), "error");
    return;
  }

  const data = await response.json();
  els.artifactOutput.textContent = JSON.stringify(data.artifacts, null, 2);
  setStatus("Export ready", "active");
}

async function loadFrame(frameIndex) {
  if (!state.project) return;
  state.currentFrame = frameIndex;
  els.frameImage.src = `/api/projects/${state.project.project_id}/frames/${frameIndex}.png?ts=${Date.now()}`;
  els.frameTitle.textContent = `${frameIndex + 1} / ${state.project.frame_count}`;
  els.mediaFrame.classList.add("ready");
  renderTimeline();
  await loadMask(frameIndex);
}

async function loadMask(frameIndex) {
  els.maskImage.classList.remove("has-mask");
  if (!state.project || !state.object) return;
  const url = `/api/projects/${state.project.project_id}/objects/${state.object.object_id}/masks/${frameIndex}.png?ts=${Date.now()}`;
  const response = await fetch(url);
  if (!response.ok) return;
  els.maskImage.src = url;
  els.maskImage.classList.add("has-mask");
}

function renderTimeline() {
  els.timeline.replaceChildren();
  if (!state.project) return;
  for (let frameIndex = 0; frameIndex < state.project.frame_count; frameIndex += 1) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = String(frameIndex + 1);
    button.className = frameIndex === state.currentFrame ? "active" : "";
    button.addEventListener("click", () => loadFrame(frameIndex));
    els.timeline.append(button);
  }
}

function renderObjects() {
  els.objectList.replaceChildren();
  if (!state.object) return;

  const row = document.createElement("div");
  row.className = "object-row";
  row.innerHTML = `<strong>${escapeHtml(state.object.label)}</strong><span>${state.object.mask_area} px seed mask</span>`;
  els.objectList.append(row);
}

function renderDrift() {
  els.driftList.replaceChildren();
  for (const frame of state.propagation.filter((item) => item.drift)) {
    const row = document.createElement("div");
    row.className = `drift-row${frame.drift.has_drift ? " warning" : ""}`;
    const reasons = frame.drift.reasons.length ? frame.drift.reasons.join(", ") : "stable";
    row.innerHTML = `<strong>Frame ${frame.frame_index + 1}</strong><span>IoU ${frame.drift.iou.toFixed(2)} - ${reasons}</span>`;
    els.driftList.append(row);
  }
}

function setStatus(message, mode = "") {
  els.statusText.textContent = message;
  els.statusDot.className = `status-dot ${mode}`.trim();
}

function setUploadBusy(isBusy) {
  els.videoInput.disabled = isBusy;
  els.uploadBtn.disabled = isBusy;
  els.uploadBtn.textContent = isBusy ? "Uploading..." : "Upload";
}

async function readError(response) {
  try {
    const data = await response.json();
    return data.detail || response.statusText;
  } catch {
    return response.statusText;
  }
}

function escapeHtml(value) {
  return value.replace(/[&<>"']/g, (char) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  })[char]);
}
