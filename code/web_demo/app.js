const state = {
  data: null,
  videoData: null,
  currentName: null,
  raf: null,
};

const els = {
  status: document.getElementById("status"),
  videoButtons: document.getElementById("videoButtons"),
  video: document.getElementById("video"),
  overlay: document.getElementById("overlay"),
  showSkip: document.getElementById("showSkip"),
  showRoi: document.getElementById("showRoi"),
  jumpTest: document.getElementById("jumpTest"),
  jumpNg: document.getElementById("jumpNg"),
  videoName: document.getElementById("videoName"),
  frameText: document.getElementById("frameText"),
  countsText: document.getElementById("countsText"),
  slotTable: document.getElementById("slotTable"),
};

const colors = {
  OK: "#34d058",
  NG: "#ff453f",
  SKIP: "#a6adb4",
};

function setStatus(text) {
  els.status.textContent = text;
}

function frameNow() {
  return Math.round(els.video.currentTime * state.videoData.fps);
}

function samplesForFrame(frame) {
  const tolerance = Math.max(1, state.videoData.sampleStride || 5);
  const bySlot = new Map();
  for (const sample of state.videoData.samples) {
    const delta = Math.abs(sample.frame - frame);
    if (delta > tolerance) continue;
    const prev = bySlot.get(sample.slot);
    if (!prev || delta < Math.abs(prev.frame - frame)) {
      bySlot.set(sample.slot, sample);
    }
  }
  return [...bySlot.values()].sort((a, b) => a.slot.localeCompare(b.slot));
}

function resizeCanvas() {
  const rect = els.video.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  els.overlay.width = Math.round(rect.width * dpr);
  els.overlay.height = Math.round(rect.height * dpr);
  els.overlay.style.width = `${rect.width}px`;
  els.overlay.style.height = `${rect.height}px`;
  const ctx = els.overlay.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function drawLabel(ctx, text, x, y, color) {
  ctx.font = "700 16px Microsoft YaHei, Segoe UI, Arial";
  const pad = 5;
  const metrics = ctx.measureText(text);
  const width = metrics.width + pad * 2;
  const height = 24;
  const tx = Math.max(0, Math.min(ctx.canvas.clientWidth - width, x));
  const ty = Math.max(0, y - height - 4);
  ctx.fillStyle = "rgba(0,0,0,0.72)";
  ctx.fillRect(tx, ty, width, height);
  ctx.fillStyle = color;
  ctx.fillText(text, tx + pad, ty + 17);
}

function draw() {
  if (!state.videoData || els.video.readyState < 1) {
    state.raf = requestAnimationFrame(draw);
    return;
  }

  resizeCanvas();
  const ctx = els.overlay.getContext("2d");
  const cssWidth = els.overlay.clientWidth;
  const cssHeight = els.overlay.clientHeight;
  ctx.clearRect(0, 0, cssWidth, cssHeight);

  const sx = cssWidth / state.videoData.width;
  const sy = cssHeight / state.videoData.height;
  const frame = frameNow();
  const samples = samplesForFrame(frame).filter((sample) => els.showSkip.checked || sample.pred !== "SKIP");

  for (const sample of samples) {
    const color = colors[sample.pred] || colors.OK;
    const box = sample.box;
    const x = box.x * sx;
    const y = box.y * sy;
    const w = box.w * sx;
    const h = box.h * sy;

    if (els.showRoi.checked) {
      ctx.strokeStyle = "rgba(255,255,255,0.25)";
      ctx.lineWidth = 1;
      ctx.strokeRect(x, y, w, h);
    }

    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.strokeRect(x, y, w, h);
    drawLabel(ctx, `${sample.slot} ${sample.pred} ${sample.score.toFixed(3)}`, x, y, color);
  }

  const ng = samples.filter((sample) => sample.pred === "NG").length;
  const ok = samples.filter((sample) => sample.pred === "OK").length;
  const skip = samples.filter((sample) => sample.pred === "SKIP").length;
  els.frameText.textContent = `${frame}`;
  if (samples.length === 0) {
    els.countsText.textContent = "当前帧无检测记录";
    els.slotTable.innerHTML = '<div class="empty">请点击“跳到测试段”或“跳到 NG 片段”查看叠加框</div>';
  } else {
    els.countsText.textContent = `OK ${ok} / NG ${ng} / SKIP ${skip}`;
    els.slotTable.innerHTML = samples
      .map((sample) => `<div class="row"><span>${sample.slot}</span><span class="badge ${sample.pred}">${sample.pred}</span><span>${sample.score.toFixed(3)}</span></div>`)
      .join("");
  }

  state.raf = requestAnimationFrame(draw);
}

function selectVideo(name) {
  const videoData = state.data.videos.find((item) => item.name === name);
  if (!videoData) return;
  state.videoData = videoData;
  state.currentName = name;
  els.video.src = videoData.src;
  els.videoName.textContent = videoData.title;
  for (const button of els.videoButtons.querySelectorAll("button")) {
    button.classList.toggle("active", button.dataset.name === name);
  }
  setStatus(`${videoData.samples.length} 条检测记录`);
  const start = videoData.testFrameRange?.[0] ?? videoData.samples[0]?.frame;
  if (Number.isFinite(start)) {
    els.video.addEventListener(
      "loadedmetadata",
      () => {
        els.video.currentTime = start / videoData.fps;
      },
      { once: true },
    );
  }
}

function buildButtons() {
  els.videoButtons.innerHTML = "";
  for (const video of state.data.videos) {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.name = video.name;
    button.textContent = video.title;
    button.addEventListener("click", () => selectVideo(video.name));
    els.videoButtons.appendChild(button);
  }
}

function jumpToFrame(frame) {
  els.video.currentTime = frame / state.videoData.fps;
  els.video.play();
}

els.jumpTest.addEventListener("click", () => {
  if (!state.videoData) return;
  const start = state.videoData.testFrameRange?.[0] ?? state.videoData.samples[0]?.frame ?? 0;
  jumpToFrame(start);
});

els.jumpNg.addEventListener("click", () => {
  if (!state.videoData) return;
  const sample = state.videoData.samples.find((item) => item.pred === "NG");
  if (sample) jumpToFrame(sample.frame);
});

window.addEventListener("resize", resizeCanvas);
els.showSkip.addEventListener("change", draw);
els.showRoi.addEventListener("change", draw);

async function init() {
  try {
    if (window.DEMO_DATA) {
      state.data = window.DEMO_DATA;
    } else {
      const response = await fetch("demo_data.json", { cache: "no-store" });
      state.data = await response.json();
    }
    buildButtons();
    selectVideo(state.data.videos[0].name);
    setStatus("就绪");
    draw();
  } catch (error) {
    console.error(error);
    setStatus("加载失败，请检查 demo_data.js 和视频路径");
  }
}

init();
