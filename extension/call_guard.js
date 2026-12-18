(() => {
  if (typeof window.__veriscanCallGuardCleanup === "function") {
    try {
      window.__veriscanCallGuardCleanup();
    } catch {
      // Ignore stale instance teardown errors.
    }
  }

  const HOST_ID = "veriscan-call-guard-root";
  const TICK_INTERVAL_MS = 2000;
  const CALL_DISCOVERY_MS = 2500;
  const SESSION_CAP_MS = 10 * 60 * 1000;
  const NO_FACE_TIMEOUT_MS = 30 * 1000;
  const MAX_CANVAS_DIM = 640;
  const ROLLING_WINDOW_SIZE = 5;

  const siteLabel = window.location.hostname.includes("whatsapp")
    ? "WhatsApp Web"
    : window.location.hostname.includes("meet.google")
      ? "Google Meet"
      : "Video Call";

  let isScanning = false;
  let manuallyHidden = false;
  let tickTimerId = null;
  let discoveryTimerId = null;
  let countdownTimerId = null;
  let sessionStartMs = 0;
  let lastValidFaceMs = 0;
  let pausedReason = "";
  let latestLatencyMs = null;
  let framesAnalyzed = 0;
  let scoreQueue = [];
  let pendingRequest = false;

  let hudPos = { top: 18, right: 18, left: null };
  let isDragging = false;
  let dragOffset = { x: 0, y: 0 };

  const HUD_CSS = `
    :host {
      all: initial;
      font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
      color: #F1F5F9;
      font-size: 12px;
      line-height: 1.4;
      -webkit-font-smoothing: antialiased;
    }
    *, *::before, *::after {
      box-sizing: border-box;
      font-family: inherit;
    }
    .cg-card {
      width: 286px;
      background: rgba(15, 22, 19, 0.96);
      border: 1px solid #1C2A24;
      border-radius: 12px;
      box-shadow: 0 18px 40px rgba(0, 0, 0, 0.65), 0 0 0 1px rgba(52, 211, 153, 0.12);
      overflow: hidden;
      backdrop-filter: blur(8px);
      user-select: none;
    }
    .cg-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 9px 11px;
      background: #0B110E;
      border-bottom: 1px solid #1C2A24;
      cursor: grab;
    }
    .cg-header:active {
      cursor: grabbing;
    }
    .cg-title-wrap {
      display: flex;
      align-items: center;
      gap: 7px;
      min-width: 0;
    }
    .cg-dot {
      width: 8px;
      height: 8px;
      border-radius: 999px;
      background: #72877D;
      flex-shrink: 0;
    }
    .cg-dot.emerald { background: #34D399; box-shadow: 0 0 8px rgba(52, 211, 153, 0.7); }
    .cg-dot.amber { background: #FBBF24; box-shadow: 0 0 8px rgba(251, 191, 36, 0.65); }
    .cg-dot.crimson { background: #F43F5E; box-shadow: 0 0 9px rgba(244, 63, 94, 0.8); }
    .cg-brand {
      font-size: 11.5px;
      font-weight: 700;
      color: #F1F5F9;
      white-space: nowrap;
    }
    .cg-site {
      font-size: 10.5px;
      color: #8A9A93;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .cg-close {
      appearance: none;
      border: 1px solid #1C2A24;
      background: #070B09;
      color: #8A9A93;
      width: 22px;
      height: 22px;
      border-radius: 6px;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      font-size: 14px;
      line-height: 1;
    }
    .cg-close:hover {
      color: #F1F5F9;
      border-color: #2A4238;
    }
    .cg-body {
      padding: 10px 11px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .cg-status-row {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 8px;
    }
    .cg-status-text {
      font-size: 12px;
      font-weight: 700;
      color: #F1F5F9;
    }
    .cg-status-text.emerald { color: #34D399; }
    .cg-status-text.amber { color: #FBBF24; }
    .cg-status-text.crimson { color: #F43F5E; }
    .cg-score {
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 15px;
      font-weight: 700;
      color: #F1F5F9;
      flex-shrink: 0;
    }
    .cg-meta-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-size: 10.5px;
      color: #8A9A93;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    .cg-actions {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      padding-top: 2px;
    }
    .cg-btn {
      flex: 1;
      appearance: none;
      border: 1px solid #2A4238;
      background: rgba(52, 211, 153, 0.14);
      color: #34D399;
      font-size: 11.5px;
      font-weight: 600;
      padding: 6px 10px;
      border-radius: 8px;
      cursor: pointer;
      transition: background 140ms, border-color 140ms;
    }
    .cg-btn:hover {
      background: rgba(52, 211, 153, 0.22);
    }
    .cg-btn.active {
      background: rgba(244, 63, 94, 0.14);
      border-color: rgba(244, 63, 94, 0.45);
      color: #FDA4AF;
    }
    .cg-btn.active:hover {
      background: rgba(244, 63, 94, 0.22);
    }
    .cg-note {
      font-size: 10px;
      color: #72877D;
      line-height: 1.3;
    }
  `;

  function isExtensionContextValid() {
    try {
      return Boolean(typeof chrome !== "undefined" && chrome.runtime && chrome.runtime.id);
    } catch {
      return false;
    }
  }

  function safeSendMessage(payload) {
    return new Promise((resolve) => {
      if (!isExtensionContextValid()) {
        resolve({ error: "Extension reloaded — refresh tab." });
        return;
      }
      try {
        chrome.runtime.sendMessage(payload, (resp) => {
          if (chrome.runtime.lastError) {
            resolve({ error: chrome.runtime.lastError.message || "Extension messaging error." });
            return;
          }
          resolve(resp || {});
        });
      } catch (err) {
        resolve({ error: err instanceof Error ? err.message : "Message failed." });
      }
    });
  }

  function findRemoteCallerVideo() {
    const videos = Array.from(document.querySelectorAll("video"));
    const playable = [];

    for (const v of videos) {
      if (!v || v.paused || v.readyState < 2) continue;
      if ((v.videoWidth || 0) < 160 || (v.videoHeight || 0) < 160) continue;

      let rect;
      let style;
      try {
        rect = v.getBoundingClientRect();
        style = window.getComputedStyle(v);
      } catch {
        continue;
      }

      if (!rect || rect.width < 60 || rect.height < 60) continue;
      if (style.display === "none" || style.visibility === "hidden" || parseFloat(style.opacity || "1") <= 0.05) {
        continue;
      }

      const area = rect.width * rect.height;
      const transformStr = String(style.transform || "");
      const isMirrored =
        transformStr.includes("scaleX(-1)") ||
        /^matrix\(\s*-\d*\.?\d+/.test(transformStr);

      playable.push({ video: v, area, isMirrored });
    }

    if (playable.length === 0) return null;
    if (playable.length === 1) return playable[0].video;

    const maxArea = Math.max(...playable.map((c) => c.area));
    let best = playable[0];
    let bestScore = -1;

    for (const candidate of playable) {
      let score = candidate.area;
      if (candidate.area < 0.25 * maxArea) {
        score *= 0.1;
      }
      if (candidate.isMirrored) {
        score *= 0.15;
      }
      if (score > bestScore) {
        bestScore = score;
        best = candidate;
      }
    }

    return best.video;
  }

  function captureUsableFrame(videoEl) {
    const vw = videoEl.videoWidth || 0;
    const vh = videoEl.videoHeight || 0;
    if (vw < 160 || vh < 160) return null;

    const scale = Math.min(1, MAX_CANVAS_DIM / Math.max(vw, vh));
    const targetW = Math.max(64, Math.round(vw * scale));
    const targetH = Math.max(64, Math.round(vh * scale));

    const canvas = document.createElement("canvas");
    canvas.width = targetW;
    canvas.height = targetH;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return null;

    try {
      ctx.drawImage(videoEl, 0, 0, targetW, targetH);
      const imageData = ctx.getImageData(0, 0, targetW, targetH).data;

      // Fast strided luminance & standard deviation quality filter
      let count = 0;
      let sum = 0;
      let sumSq = 0;
      const pixelStep = 4 * 4;
      for (let i = 0; i < imageData.length; i += pixelStep) {
        const luma = 0.299 * imageData[i] + 0.587 * imageData[i + 1] + 0.114 * imageData[i + 2];
        sum += luma;
        sumSq += luma * luma;
        count += 1;
      }

      if (count === 0) return null;
      const meanLuma = sum / count;
      const variance = Math.max(0, sumSq / count - meanLuma * meanLuma);
      const stdLuma = Math.sqrt(variance);

      if (meanLuma < 18 || meanLuma > 245 || stdLuma < 10) {
        return null;
      }

      const imageDataUrl = canvas.toDataURL("image/jpeg", 0.82);
      if (!imageDataUrl || !imageDataUrl.startsWith("data:image/jpeg")) {
        return null;
      }
      return imageDataUrl;
    } catch {
      return null;
    }
  }

  function computeConsensus() {
    if (!isScanning) {
      if (pausedReason) {
        return { tone: "amber", statusText: pausedReason, avgScore: getRollingAvg(), tier: "paused" };
      }
      return { tone: "", statusText: "Live Guard: Paused", avgScore: getRollingAvg(), tier: "idle" };
    }

    if (scoreQueue.length < 3) {
      return {
        tone: "amber",
        statusText: `Analyzing (${scoreQueue.length}/3)...`,
        avgScore: getRollingAvg(),
        tier: "analyzing",
      };
    }

    const avg = getRollingAvg();
    const highFrames = scoreQueue.filter((s) => s >= 58).length;

    if (avg >= 62 && highFrames >= 3) {
      return {
        tone: "crimson",
        statusText: "Deepfake Caller Alert",
        avgScore: avg,
        tier: "alert",
      };
    }
    if (avg >= 45) {
      return {
        tone: "amber",
        statusText: "Uncertain / Monitoring",
        avgScore: avg,
        tier: "uncertain",
      };
    }
    return {
      tone: "emerald",
      statusText: "Live Guard: Looks Authentic",
      avgScore: avg,
      tier: "authentic",
    };
  }

  function getRollingAvg() {
    if (scoreQueue.length === 0) return null;
    const sum = scoreQueue.reduce((acc, val) => acc + val, 0);
    return Math.round((sum / scoreQueue.length) * 10) / 10;
  }

  function formatRemainingTime() {
    if (!isScanning || !sessionStartMs) return "10:00 max";
    const remainingMs = Math.max(0, SESSION_CAP_MS - (Date.now() - sessionStartMs));
    const totalSec = Math.ceil(remainingMs / 1000);
    const mins = Math.floor(totalSec / 60);
    const secs = totalSec % 60;
    return `${mins}:${String(secs).padStart(2, "0")} left`;
  }

  function syncBackgroundState() {
    const consensus = computeConsensus();
    safeSendMessage({
      type: "VERISCAN_CALL_GUARD_STATE",
      state: {
        enabled: isScanning,
        activeTabSite: siteLabel,
        statusText: consensus.statusText,
        smoothedScore: consensus.avgScore,
        framesCount: framesAnalyzed,
        pausedReason,
        verdictTier: consensus.tier,
      },
    });
  }

  function getOrCreateHud() {
    let host = document.getElementById(HOST_ID);
    if (!host) {
      host = document.createElement("div");
      host.id = HOST_ID;
      const shadow = host.attachShadow({ mode: "open" });

      const styleEl = document.createElement("style");
      styleEl.textContent = HUD_CSS;

      const card = document.createElement("div");
      card.className = "cg-card";

      const header = document.createElement("div");
      header.className = "cg-header";

      const titleWrap = document.createElement("div");
      titleWrap.className = "cg-title-wrap";
      const dot = document.createElement("span");
      dot.className = "cg-dot";
      dot.id = "cg-dot";
      const brand = document.createElement("span");
      brand.className = "cg-brand";
      brand.textContent = "VeriScan Guard";
      const site = document.createElement("span");
      site.className = "cg-site";
      site.textContent = siteLabel;
      titleWrap.append(dot, brand, site);

      const closeBtn = document.createElement("button");
      closeBtn.type = "button";
      closeBtn.className = "cg-close";
      closeBtn.title = "Hide Live Call Guard";
      closeBtn.textContent = "\u00D7";
      closeBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        manuallyHidden = true;
        if (isScanning) {
          stopScanning("Live Guard: Paused");
        }
        host.remove();
      });

      header.addEventListener("pointerdown", (e) => {
        if (e.target === closeBtn) return;
        isDragging = true;
        const rect = host.getBoundingClientRect();
        dragOffset = { x: e.clientX - rect.left, y: e.clientY - rect.top };
        try {
          header.setPointerCapture(e.pointerId);
        } catch {
          // Ignore unsupported pointer capture.
        }
      });
      header.addEventListener("pointermove", (e) => {
        if (!isDragging) return;
        const maxLeft = Math.max(8, window.innerWidth - 294);
        const maxTop = Math.max(8, window.innerHeight - 160);
        const nextLeft = Math.min(maxLeft, Math.max(8, e.clientX - dragOffset.x));
        const nextTop = Math.min(maxTop, Math.max(8, e.clientY - dragOffset.y));
        hudPos = { top: nextTop, left: nextLeft, right: null };
        applyHostPosition(host);
      });
      const stopDrag = () => {
        isDragging = false;
      };
      header.addEventListener("pointerup", stopDrag);
      header.addEventListener("pointercancel", stopDrag);

      header.append(titleWrap, closeBtn);

      const body = document.createElement("div");
      body.className = "cg-body";

      const statusRow = document.createElement("div");
      statusRow.className = "cg-status-row";
      const statusTextEl = document.createElement("span");
      statusTextEl.className = "cg-status-text";
      statusTextEl.id = "cg-status";
      const scoreEl = document.createElement("span");
      scoreEl.className = "cg-score";
      scoreEl.id = "cg-score";
      statusRow.append(statusTextEl, scoreEl);

      const metaRow = document.createElement("div");
      metaRow.className = "cg-meta-row";
      const framesEl = document.createElement("span");
      framesEl.id = "cg-frames";
      const timerEl = document.createElement("span");
      timerEl.id = "cg-timer";
      metaRow.append(framesEl, timerEl);

      const actions = document.createElement("div");
      actions.className = "cg-actions";
      const toggleBtn = document.createElement("button");
      toggleBtn.type = "button";
      toggleBtn.className = "cg-btn";
      toggleBtn.id = "cg-toggle-btn";
      toggleBtn.addEventListener("click", () => {
        if (isScanning) {
          stopScanning("");
        } else {
          startScanning();
        }
      });
      actions.append(toggleBtn);

      const noteEl = document.createElement("div");
      noteEl.className = "cg-note";
      noteEl.textContent = "Opt-in only \u2022 Auto-pauses after 10 min \u2022 Frames are never saved";

      body.append(statusRow, metaRow, actions, noteEl);
      card.append(header, body);
      shadow.append(styleEl, card);
      document.documentElement.appendChild(host);
    }

    applyHostPosition(host);
    return host;
  }

  function applyHostPosition(host) {
    const posCss =
      hudPos.left !== null
        ? `top: ${Math.round(hudPos.top)}px !important; left: ${Math.round(hudPos.left)}px !important; right: auto !important;`
        : `top: ${Math.round(hudPos.top)}px !important; right: ${Math.round(hudPos.right ?? 18)}px !important; left: auto !important;`;
    host.style.cssText = `all: initial; position: fixed !important; ${posCss} z-index: 2147483646 !important; display: block !important; pointer-events: auto !important;`;
  }

  function renderHud() {
    const host = document.getElementById(HOST_ID);
    if (!host || !host.shadowRoot) return;

    const shadow = host.shadowRoot;
    const dot = shadow.getElementById("cg-dot");
    const statusEl = shadow.getElementById("cg-status");
    const scoreEl = shadow.getElementById("cg-score");
    const framesEl = shadow.getElementById("cg-frames");
    const timerEl = shadow.getElementById("cg-timer");
    const toggleBtn = shadow.getElementById("cg-toggle-btn");

    const consensus = computeConsensus();
    if (dot) dot.className = `cg-dot ${consensus.tone}`.trim();
    if (statusEl) {
      statusEl.className = `cg-status-text ${consensus.tone}`.trim();
      statusEl.textContent = consensus.statusText;
    }
    if (scoreEl) {
      scoreEl.textContent = consensus.avgScore !== null ? `${consensus.avgScore.toFixed(1)}%` : "--%";
    }
    if (framesEl) {
      const latPart = typeof latestLatencyMs === "number" ? ` \u2022 ${latestLatencyMs}ms` : "";
      framesEl.textContent = `${framesAnalyzed} frames${latPart}`;
    }
    if (timerEl) {
      timerEl.textContent = formatRemainingTime();
    }
    if (toggleBtn) {
      toggleBtn.className = isScanning ? "cg-btn active" : "cg-btn";
      toggleBtn.textContent = isScanning ? "Pause Guard" : "Start Live Guard";
    }
  }

  function stopScanning(reason = "") {
    isScanning = false;
    pausedReason = reason;
    if (tickTimerId !== null) {
      clearInterval(tickTimerId);
      tickTimerId = null;
    }
    if (countdownTimerId !== null) {
      clearInterval(countdownTimerId);
      countdownTimerId = null;
    }
    renderHud();
    syncBackgroundState();
  }

  async function runTick() {
    if (!isScanning || pendingRequest) return;

    const now = Date.now();
    if (now - sessionStartMs >= SESSION_CAP_MS) {
      stopScanning("Paused (10m limit) — Click Start to resume");
      return;
    }

    const remoteVideo = findRemoteCallerVideo();
    if (!remoteVideo) {
      if (now - lastValidFaceMs >= NO_FACE_TIMEOUT_MS) {
        stopScanning("Paused (No caller face detected)");
      }
      renderHud();
      return;
    }

    const imageDataUrl = captureUsableFrame(remoteVideo);
    if (!imageDataUrl) {
      if (now - lastValidFaceMs >= NO_FACE_TIMEOUT_MS) {
        stopScanning("Paused (No caller face detected)");
      }
      renderHud();
      return;
    }

    pendingRequest = true;
    try {
      const res = await safeSendMessage({
        type: "VERISCAN_ANALYZE_CALL_FRAME",
        imageDataUrl,
        timestamp: Date.now(),
      });

      if (!isScanning) return;
      if (res?.skipped) return;
      if (res?.error) {
        latestLatencyMs = null;
        renderHud();
        return;
      }

      if (res.face_detected === true) {
        lastValidFaceMs = Date.now();
      } else if (Date.now() - lastValidFaceMs >= NO_FACE_TIMEOUT_MS) {
        stopScanning("Paused (No caller face detected)");
        return;
      }

      if (typeof res.frame_score === "number" && (res.face_detected === true || res.whole_score !== undefined)) {
        const pct = Math.min(100, Math.max(0, res.frame_score * 100));
        if (res.face_detected === true || scoreQueue.length === 0) {
          scoreQueue.push(pct);
          if (scoreQueue.length > ROLLING_WINDOW_SIZE) {
            scoreQueue.shift();
          }
        }
        framesAnalyzed += 1;
        latestLatencyMs = typeof res.latency_ms === "number" ? res.latency_ms : null;
      }

      renderHud();
      syncBackgroundState();
    } finally {
      pendingRequest = false;
    }
  }

  function startScanning() {
    manuallyHidden = false;
    getOrCreateHud();

    isScanning = true;
    pausedReason = "";
    sessionStartMs = Date.now();
    lastValidFaceMs = Date.now();
    scoreQueue = [];
    framesAnalyzed = 0;
    latestLatencyMs = null;

    if (tickTimerId !== null) clearInterval(tickTimerId);
    if (countdownTimerId !== null) clearInterval(countdownTimerId);

    tickTimerId = setInterval(runTick, TICK_INTERVAL_MS);
    countdownTimerId = setInterval(() => {
      if (!isScanning) return;
      if (Date.now() - sessionStartMs >= SESSION_CAP_MS) {
        stopScanning("Paused (10m limit) — Click Start to resume");
        return;
      }
      renderHud();
    }, 1000);

    renderHud();
    syncBackgroundState();
    runTick();
  }

  function checkForActiveCall() {
    if (manuallyHidden) return;
    const activeVideo = findRemoteCallerVideo();
    if (activeVideo && !document.getElementById(HOST_ID)) {
      getOrCreateHud();
      renderHud();
      syncBackgroundState();
    }
  }

  const onRuntimeMessage = (message, _sender, sendResponse) => {
    if (!message || !message.type) return false;
    if (message.type === "VERISCAN_TOGGLE_CALL_GUARD") {
      manuallyHidden = false;
      getOrCreateHud();
      if (isScanning) {
        stopScanning("");
      } else {
        startScanning();
      }
      sendResponse({ ok: true, enabled: isScanning, statusText: computeConsensus().statusText });
      return false;
    }
    if (message.type === "VERISCAN_GET_CALL_GUARD_STATUS") {
      const consensus = computeConsensus();
      sendResponse({
        ok: true,
        enabled: isScanning,
        activeTabSite: siteLabel,
        statusText: consensus.statusText,
        smoothedScore: consensus.avgScore,
        framesCount: framesAnalyzed,
        pausedReason,
        verdictTier: consensus.tier,
      });
      return false;
    }
    return false;
  };

  if (isExtensionContextValid()) {
    try {
      chrome.runtime.onMessage.addListener(onRuntimeMessage);
    } catch {
      // Ignore invalid runtime registration.
    }
  }

  discoveryTimerId = setInterval(checkForActiveCall, CALL_DISCOVERY_MS);
  checkForActiveCall();

  function cleanup() {
    stopScanning("");
    if (discoveryTimerId !== null) {
      clearInterval(discoveryTimerId);
      discoveryTimerId = null;
    }
    if (isExtensionContextValid()) {
      try {
        chrome.runtime.onMessage.removeListener(onRuntimeMessage);
      } catch {
        // Ignore cleanup errors.
      }
    }
    const host = document.getElementById(HOST_ID);
    if (host) host.remove();
  }

  window.addEventListener("pagehide", cleanup);
  window.__veriscanCallGuardCleanup = () => {
    window.removeEventListener("pagehide", cleanup);
    cleanup();
  };
})();
