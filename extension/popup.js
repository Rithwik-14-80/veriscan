const healthDot = document.getElementById("health-dot");
const healthText = document.getElementById("health-text");
const modeUrlLabel = document.getElementById("mode-url-label");
const btnProd = document.getElementById("btn-prod");
const btnLocal = document.getElementById("btn-local");
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const popupResult = document.getElementById("popup-result");
const historyList = document.getElementById("history-list");
const clearHistoryBtn = document.getElementById("clear-history");
const latestScanCard = document.getElementById("latest-scan-card");
const latestScanBody = document.getElementById("latest-scan-body");
const clearLatestBtn = document.getElementById("clear-latest");
const callGuardScoreEl = document.getElementById("call-guard-score");
const callGuardStatusEl = document.getElementById("call-guard-status");
const callGuardToggleBtn = document.getElementById("call-guard-toggle");

let currentHistoryItems = [];
let activeScanId = null;

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function sanitizeImageSrc(url) {
  const raw = String(url || "").trim();
  if (/^(https?:\/\/|data:image\/)/i.test(raw)) return raw;
  return "";
}

function safeNumber(val, fallback = 0) {
  const num = Number(val);
  return Number.isFinite(num) ? num : fallback;
}

function decodeFilename(raw) {
  const str = String(raw || "");
  if (!str) return "";
  try {
    return decodeURIComponent(str);
  } catch {
    return str;
  }
}

function resolveVerdictTier(verdictTier, verdict, prob) {
  const tier = String(verdictTier || "").trim().toLowerCase();
  if (tier === "ai" || tier === "partial" || tier === "uncertain" || tier === "authentic") {
    return tier;
  }
  const lower = (verdict || "").toLowerCase();
  if (lower.includes("partially")) return "partial";
  if (lower.includes("suspicious") || lower.includes("uncertain") || lower.includes("needs review")) return "uncertain";
  if (lower.includes("manipulated") || lower.includes("ai-generated") || lower.includes("deepfake")) return "ai";
  if (typeof prob === "number" && Number.isFinite(prob)) {
    if (prob >= 58) return "ai";
    if (prob >= 42) return "uncertain";
  }
  return "authentic";
}

function getToneClass(verdict, verdictTier, prob) {
  const tier = resolveVerdictTier(verdictTier, verdict, prob);
  if (tier === "partial" || tier === "uncertain") return "amber";
  if (tier === "ai") return "crimson";
  return "emerald";
}

function getFriendlyVerdict(verdict, verdictTier, prob) {
  const tier = resolveVerdictTier(verdictTier, verdict, prob);
  if (tier === "partial") return "Partially AI-Edited";
  if (tier === "uncertain") return "Uncertain / Needs Review";
  if (tier === "ai") return "Likely AI-Generated";
  return "Likely Authentic";
}

function formatScanSeconds(ms) {
  if (typeof ms !== "number" || Number.isNaN(ms) || ms <= 0) return "";
  const secs = ms / 1000;
  return secs < 1 ? `${secs.toFixed(2)}s` : `${secs.toFixed(1)}s`;
}

function getCheckPillSpec(status) {
  if (status === "AI Detected" || status === "AI Tagged") {
    return { text: "AI Detected", cls: "ai" };
  }
  if (status === "Suspicious" || status === "Needs Review") {
    return { text: "Needs Review", cls: "warn" };
  }
  if (status === "Unavailable" || status === "No Camera Data") {
    return { text: "No Camera Data", cls: "neutral" };
  }
  return { text: "Looks Real", cls: "real" };
}

function buildFallbackChecks(record) {
  const sb = record.signal_breakdown || {};
  const vLower = (record.verdict || "").toLowerCase();
  const isFullAi = !vLower.includes("partially") && (vLower.includes("manipulated") || vLower.includes("ai-generated") || vLower.includes("deepfake"));
  const isPartial = vLower.includes("partially");
  return [
    {
      label: "Whole-Image AI Check",
      status: isFullAi ? "AI Detected" : isPartial ? "Suspicious" : "Authentic",
      summary: isFullAi
        ? "Full-image detectors found strong AI synthesis signals."
        : isPartial
          ? "Mixed signals: partial manipulation detected."
          : "Overall structure matches a genuine photo.",
    },
    {
      label: "Face & Subject Check",
      status: Number(sb.face_synthetic_score || 0) >= 65 ? "AI Detected" : "Authentic",
      summary:
        Number(sb.face_synthetic_score || 0) >= 65
          ? "Facial manipulation or deepfake anomalies found."
          : "No facial deepfake anomalies detected.",
    },
    {
      label: "Background & Edges Check",
      status: Number(sb.background_synthetic_score || 0) >= 55 || isFullAi ? "AI Detected" : "Authentic",
      summary:
        Number(sb.background_synthetic_score || 0) >= 55 || isFullAi
          ? "Background or outer borders show synthetic patterns."
          : "Background textures appear natural.",
    },
    {
      label: "Camera Origin & Metadata",
      status: sb.provenance_ai_detected ? "AI Tagged" : sb.oem_camera_exif?.intact ? "Verified" : "Unavailable",
      summary: sb.provenance_ai_detected
        ? "Embedded credentials reference AI tools."
        : sb.oem_camera_exif?.intact
          ? "Original camera metadata preserved."
          : "No camera metadata found in file.",
    },
  ];
}

function renderModeUI(mode = "production") {
  const isLocal = mode === "local";
  if (btnProd) btnProd.classList.toggle("active", !isLocal);
  if (btnLocal) btnLocal.classList.toggle("active", isLocal);
  if (modeUrlLabel) {
    modeUrlLabel.textContent = isLocal ? "127.0.0.1:8001 · Local" : "Modal Cloud · v3.3.0";
  }
}

function checkHealth() {
  healthDot.className = "dot warming";
  healthText.textContent = "Checking...";
  chrome.runtime.sendMessage({ type: "VERISCAN_HEALTH_CHECK" }, (res) => {
    if (chrome.runtime.lastError || !res) {
      healthDot.className = "dot offline";
      healthText.textContent = "Offline";
      return;
    }
    if (res.status === "online") {
      healthDot.className = "dot online";
      healthText.textContent = "Online";
    } else if (res.status === "warming" || res.status === "sleeping") {
      healthDot.className = "dot warming";
      healthText.textContent = res.status === "sleeping" ? "Idle (Cold Start)" : "Warming...";
    } else {
      healthDot.className = "dot offline";
      healthText.textContent = "Offline";
    }
  });
}

function renderLatestScan(record) {
  if (!record || !record.verdict) {
    latestScanCard.style.display = "none";
    latestScanBody.innerHTML = "";
    activeScanId = null;
    return;
  }

  activeScanId = record.id || null;
  latestScanCard.style.display = "block";

  const rawProb = Number(record.synthetic_probability ?? record.ai_probability ?? 0);
  const prob = Number.isFinite(rawProb) ? Math.min(100, Math.max(0, rawProb)) : 0;
  const sb = record.signal_breakdown || {};
  const tier = record.verdict_tier || sb.verdict_tier || "";
  const tone = getToneClass(record.verdict, tier, prob);
  const friendlyTitle = getFriendlyVerdict(record.verdict, tier, prob);
  const scope = record.manipulation_scope || record.manipulation_type || "None Detected";
  const fs = record.forensic_summary || {};
  const fd = record.file_details || {};
  const thumb = sanitizeImageSrc(record.thumbnailUrl || (record.sourceUrl && record.sourceUrl !== "local_upload" ? record.sourceUrl : ""));
  const td = record.technical_details && typeof record.technical_details === "object" ? record.technical_details : {};
  const logicVersion = record.logic_version || td.logic_version || sb.logic_version || "3.3.0";
  const backendEnv = record.backend_env || td.backend_env || sb.backend_env || "modal";
  const scanTime = formatScanSeconds(record.processing_ms);
  const metaParts = [fd.resolution || "", scanTime ? `Scanned in ${scanTime}` : ""].filter(Boolean);
  const checks =
    Array.isArray(record.simple_checks) && record.simple_checks.length > 0
      ? record.simple_checks
      : buildFallbackChecks(record);

  const checksHtml = checks
    .map((item) => {
      const pill = getCheckPillSpec(item.status);
      return `
        <div class="check-item">
          <div class="row-between">
            <span style="font-size: 11.5px; font-weight: 600; color: var(--text-primary);">${escapeHtml(item.label)}</span>
            <span class="check-pill ${pill.cls}">${escapeHtml(pill.text)}</span>
          </div>
          <div class="hint" style="margin-top: 2px;">${escapeHtml(item.summary)}</div>
        </div>
      `;
    })
    .join("");

  latestScanBody.innerHTML = `
    <div class="verdict-banner ${tone}">
      <div style="display: flex; align-items: center; gap: 9px; min-width: 0;">
        ${thumb ? `<img class="latest-thumb" src="${escapeHtml(thumb)}" alt="Scanned image" />` : ""}
        <div>
          <div class="big-pct ${tone}">${prob.toFixed(1)}%</div>
          <div class="brand-sub" style="margin-top: 2px;">AI Likelihood</div>
        </div>
      </div>
      <div style="display: flex; flex-direction: column; align-items: flex-end; gap: 4px;">
        <span class="verdict-pill-tag ${tone}">${escapeHtml(friendlyTitle)}</span>
        ${scanTime ? `<span class="brand-sub" style="font-family: ui-monospace, monospace;">${escapeHtml(scanTime)}</span>` : ""}
      </div>
    </div>

    <div class="prob-box">
      <div class="row-between">
        <span class="history-name" style="max-width: 220px;">${escapeHtml(decodeFilename(record.filename) || "Scanned Image")}</span>
        <span class="brand-sub">${escapeHtml(fd.resolution || "")}</span>
      </div>
      <div class="bar-track">
        <div class="bar-fill ${tone}" style="width: ${prob.toFixed(1)}%;"></div>
      </div>
      <div class="hint" style="margin-top: 6px; color: var(--text-primary);">Scope: ${escapeHtml(scope)}</div>
    </div>

    <div class="checks-card">
      ${checksHtml}
    </div>

    <div class="details-wrap">
      <button type="button" class="details-toggle" id="popup-details-btn" aria-expanded="false">
        <span>Technical Details</span>
        <span id="popup-details-arrow">&#9662;</span>
      </button>
      <div class="details-panel" id="popup-details-panel">
        <div class="kv-row"><span>Model Verdict</span><span class="kv-val">${escapeHtml(record.verdict)}</span></div>
        <div class="kv-row"><span>Full-Image AI</span><span class="kv-val">${safeNumber(td.full_image_ai ?? sb.ai_detector_score, 0).toFixed(1)}%${sb.raw_model_scores?.full_image_ai !== undefined ? ` (raw ${safeNumber(sb.raw_model_scores.full_image_ai, 0).toFixed(1)}%)` : ""}</span></div>
        <div class="kv-row"><span>Deepfake SigLIP</span><span class="kv-val">${safeNumber(td.deepfake_siglip ?? sb.siglip_score, 0).toFixed(1)}%${sb.raw_model_scores?.deepfake_siglip !== undefined ? ` (raw ${safeNumber(sb.raw_model_scores.deepfake_siglip, 0).toFixed(1)}%)` : ""}</span></div>
        <div class="kv-row"><span>AI-vs-DF-vs-Real</span><span class="kv-val">${safeNumber(td.ai_vs_df_synthetic ?? sb.vit_ai_score, 0).toFixed(1)}%</span></div>
        <div class="kv-row"><span>RAIW Source</span><span class="kv-val">${safeNumber(td.raiw_score ?? sb.raiw_source_score, 0).toFixed(1)}% (${escapeHtml(td.raiw_status || sb.raiw_status || (sb.raiw_detected ? "AI" : "Inconclusive / Unknown"))})</span></div>
        <div class="kv-row"><span>EXIF Status</span><span class="kv-val">${escapeHtml(td.exif_status || sb.exif_status || (sb.oem_camera_exif?.intact ? "Intact OEM EXIF" : "Missing / Stripped"))}</span></div>
        <div class="kv-row"><span>Face / Border AI</span><span class="kv-val">${safeNumber(td.face_ai ?? sb.face_synthetic_score ?? record.face_score, 0).toFixed(1)}% / ${safeNumber(td.border_ai ?? sb.background_synthetic_score ?? record.background_score, 0).toFixed(1)}%</span></div>
        ${td.stage_exited ? `<div class="kv-row"><span>Stage Exited</span><span class="kv-val">${escapeHtml(String(td.stage_exited))}</span></div>` : ""}
        ${td.primary_model ? `<div class="kv-row"><span>Primary Model</span><span class="kv-val">${escapeHtml(String(td.primary_model))}${td.fallback_active ? " (Fallback)" : ""}</span></div>` : ""}
        ${(td.p_face_v2 ?? td.p_c_face ?? td.model_c_face_crop) !== undefined ? `<div class="kv-row"><span>Dual-Face (v2 / v1)</span><span class="kv-val">${typeof td.p_face_v2 === "number" ? `${(safeNumber(td.p_face_v2, 0) * 100).toFixed(1)}% / ${(safeNumber(td.p_face_v1, 0) * 100).toFixed(1)}%` : escapeHtml(String(td.p_face_v2 ?? td.p_c_face ?? td.model_c_face_crop))}</span></div>` : ""}
        ${td.face_detector_used ? `<div class="kv-row"><span>Face Detector / Area</span><span class="kv-val">${escapeHtml(String(td.face_detector_used))} (${(safeNumber(td.face_area_ratio, 0) * 100).toFixed(1)}%)</span></div>` : ""}
        ${typeof td.bg_ai_score === "number" ? `<div class="kv-row"><span>Stage 2 Textured BG AI</span><span class="kv-val">${(safeNumber(td.bg_ai_score, 0) * 100).toFixed(1)}% (ELA ${safeNumber(td.bg_ela_delta, 0).toFixed(2)})</span></div>` : ""}
        <div class="kv-row"><span>Logic / Env</span><span class="kv-val">v${escapeHtml(logicVersion)} (${escapeHtml(backendEnv)})</span></div>
        ${fs.where_ai_included ? `<div class="hint" style="margin-top: 6px;"><strong style="color: var(--text-primary);">Where AI Detected:</strong> ${escapeHtml(fs.where_ai_included)}</div>` : ""}
        ${fs.where_authentic ? `<div class="hint" style="margin-top: 4px;"><strong style="color: var(--text-primary);">Where Authentic:</strong> ${escapeHtml(fs.where_authentic)}</div>` : ""}
      </div>
    </div>
  `;

  const imgEl = latestScanBody.querySelector(".latest-thumb");
  if (imgEl) {
    imgEl.addEventListener("error", () => {
      imgEl.style.display = "none";
    });
  }

  const toggleBtn = document.getElementById("popup-details-btn");
  const detailsPanel = document.getElementById("popup-details-panel");
  const arrow = document.getElementById("popup-details-arrow");
  if (toggleBtn && detailsPanel) {
    toggleBtn.addEventListener("click", () => {
      const open = detailsPanel.classList.toggle("open");
      toggleBtn.setAttribute("aria-expanded", String(open));
      if (arrow) arrow.textContent = open ? "\u25B4" : "\u25BE";
    });
  }
}

function renderHistory(items) {
  currentHistoryItems = Array.isArray(items) ? items.slice(0, 10) : [];
  if (currentHistoryItems.length === 0) {
    historyList.innerHTML = `<div class="hint">No images scanned yet.</div>`;
    return;
  }
  historyList.innerHTML = currentHistoryItems
    .map((item, idx) => {
      const rawItemProb = safeNumber(item.synthetic_probability ?? item.ai_probability, 0);
      const prob = Math.min(100, Math.max(0, rawItemProb)).toFixed(1);
      const tone = getToneClass(item.verdict, item.verdict_tier, rawItemProb);
      const thumb = sanitizeImageSrc(item.thumbnailUrl || "");
      const isActive = activeScanId && item.id === activeScanId;
      return `
        <button type="button" class="history-item ${isActive ? "active" : ""}" data-history-idx="${idx}">
          <div class="history-left">
            ${thumb ? `<img class="history-thumb" src="${escapeHtml(thumb)}" alt="" />` : ""}
            <div style="min-width: 0;">
              <div class="history-name">${escapeHtml(decodeFilename(item.filename) || "image")}</div>
              <div class="history-scope">${escapeHtml(item.manipulation_scope || item.verdict)}</div>
            </div>
          </div>
          <span class="score-pill ${tone}">${prob}%</span>
        </button>
      `;
    })
    .join("");

  historyList.querySelectorAll(".history-thumb").forEach((imgEl) => {
    imgEl.addEventListener("error", () => {
      imgEl.style.display = "none";
    });
  });

  historyList.querySelectorAll(".history-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.getAttribute("data-history-idx"));
      const selected = currentHistoryItems[idx];
      if (!selected) return;
      renderLatestScan(selected);
      renderHistory(currentHistoryItems);
    });
  });
}

function renderCallGuard(state) {
  if (!callGuardScoreEl || !callGuardStatusEl || !callGuardToggleBtn) return;
  const st = state && typeof state === "object" ? state : {};
  const enabled = Boolean(st.enabled);
  const site = st.activeTabSite ? ` on ${st.activeTabSite}` : "";
  const statusText = st.statusText || (enabled ? `Scanning${site}` : "Idle · WhatsApp Web & Google Meet");

  callGuardStatusEl.textContent = enabled && st.activeTabSite && !statusText.includes(st.activeTabSite)
    ? `${statusText}${site}`
    : statusText;

  if (typeof st.smoothedScore === "number" && Number.isFinite(st.smoothedScore)) {
    callGuardScoreEl.textContent = `${st.smoothedScore.toFixed(1)}%`;
    const tier = st.verdictTier || "";
    const cls = tier === "alert" ? "crimson" : tier === "authentic" ? "emerald" : "amber";
    callGuardScoreEl.className = `score-pill ${cls}`;
  } else {
    callGuardScoreEl.textContent = enabled ? "Live" : "Idle";
    callGuardScoreEl.className = enabled ? "score-pill amber" : "score-pill";
  }

  callGuardToggleBtn.classList.toggle("active", enabled);
  callGuardToggleBtn.textContent = enabled ? "Pause Call Guard" : "Start Call Guard";
}

function isSupportedCallUrl(url) {
  return /^https:\/\/(web\.whatsapp\.com|meet\.google\.com)\//i.test(String(url || ""));
}

function refreshCallGuardState() {
  if (!callGuardToggleBtn) return;
  if (chrome.tabs && typeof chrome.tabs.query === "function") {
    chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
      const tab = tabs && tabs[0];
      if (tab && tab.id && isSupportedCallUrl(tab.url)) {
        chrome.tabs.sendMessage(tab.id, { type: "VERISCAN_GET_CALL_GUARD_STATUS" }, (res) => {
          if (!chrome.runtime.lastError && res && res.ok) {
            renderCallGuard(res);
            return;
          }
          chrome.runtime.sendMessage({ type: "VERISCAN_CALL_GUARD_STATE" }, (stored) => {
            if (!chrome.runtime.lastError && stored?.state) renderCallGuard(stored.state);
          });
        });
        return;
      }
      chrome.runtime.sendMessage({ type: "VERISCAN_CALL_GUARD_STATE" }, (stored) => {
        if (!chrome.runtime.lastError && stored?.state) renderCallGuard(stored.state);
      });
    });
  } else {
    chrome.runtime.sendMessage({ type: "VERISCAN_CALL_GUARD_STATE" }, (stored) => {
      if (!chrome.runtime.lastError && stored?.state) renderCallGuard(stored.state);
    });
  }
}

function setMode(mode) {
  chrome.storage.local.set({ backendMode: mode }, () => {
    renderModeUI(mode);
    checkHealth();
  });
}

if (btnProd) btnProd.addEventListener("click", () => setMode("production"));
if (btnLocal) btnLocal.addEventListener("click", () => setMode("local"));

function loadState() {
  chrome.storage.local.get(["backendMode", "latestScan", "scanHistory", "callGuardState"], (data) => {
    renderModeUI(data.backendMode === "local" ? "local" : "production");
    const items = Array.isArray(data.scanHistory) ? data.scanHistory : [];
    const activeRecord = data.latestScan || items[0] || null;
    renderLatestScan(activeRecord);
    renderHistory(items);
    renderCallGuard(data.callGuardState || null);
    checkHealth();
    refreshCallGuardState();
  });
}

clearLatestBtn.addEventListener("click", () => {
  chrome.storage.local.remove("latestScan", () => {
    renderLatestScan(null);
    renderHistory(currentHistoryItems);
    chrome.runtime.sendMessage({ type: "VERISCAN_CLEAR_BADGE" });
  });
});

clearHistoryBtn.addEventListener("click", () => {
  chrome.storage.local.set({ scanHistory: [], latestScan: null }, () => {
    renderLatestScan(null);
    renderHistory([]);
    chrome.runtime.sendMessage({ type: "VERISCAN_CLEAR_BADGE" });
  });
});

chrome.storage.onChanged.addListener((changes, areaName) => {
  if (areaName !== "local") return;
  if (changes.callGuardState) {
    renderCallGuard(changes.callGuardState.newValue || null);
  }
  if (changes.latestScan || changes.scanHistory) {
    chrome.storage.local.get(["latestScan", "scanHistory"], (data) => {
      const items = Array.isArray(data.scanHistory) ? data.scanHistory : [];
      const activeRecord = data.latestScan || null;
      renderLatestScan(activeRecord);
      renderHistory(items);
    });
  }
});

if (callGuardToggleBtn) {
  callGuardToggleBtn.addEventListener("click", () => {
    if (!chrome.tabs || typeof chrome.tabs.query !== "function") return;
    chrome.tabs.query({ active: true, currentWindow: true }, async (tabs) => {
      const tab = tabs && tabs[0];
      if (!tab || !tab.id || !isSupportedCallUrl(tab.url)) {
        if (callGuardStatusEl) {
          callGuardStatusEl.textContent = "Open a WhatsApp Web or Google Meet tab to start Live Guard.";
        }
        return;
      }
      chrome.tabs.sendMessage(tab.id, { type: "VERISCAN_TOGGLE_CALL_GUARD" }, async (res) => {
        if (!chrome.runtime.lastError && res && res.ok) {
          refreshCallGuardState();
          return;
        }
        if (chrome.scripting && typeof chrome.scripting.executeScript === "function") {
          try {
            await chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ["call_guard.js"] });
            chrome.tabs.sendMessage(tab.id, { type: "VERISCAN_TOGGLE_CALL_GUARD" }, () => {
              void chrome.runtime.lastError;
              refreshCallGuardState();
            });
          } catch {
            if (callGuardStatusEl) {
              callGuardStatusEl.textContent = "Refresh the call tab and click Start Call Guard again.";
            }
          }
        }
      });
    });
  });
}

function showInlineStatus(html, isError = false) {
  popupResult.style.display = "block";
  popupResult.className = isError ? "status-box error" : "status-box";
  popupResult.innerHTML = html;
}

async function scanLocalFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    showInlineStatus("Please select a valid image file (JPG, PNG, or WEBP).", true);
    return;
  }
  showInlineStatus(`Analyzing <strong>${escapeHtml(file.name)}</strong>...`);

  const buffer = await file.arrayBuffer();
  const bytes = Array.from(new Uint8Array(buffer));

  chrome.runtime.sendMessage(
    {
      type: "VERISCAN_SCAN_FILE",
      filename: file.name,
      mimeType: file.type,
      bytes,
    },
    (res) => {
      if (chrome.runtime.lastError || !res) {
        showInlineStatus("Extension service worker unreachable. Please retry.", true);
        return;
      }
      if (!res.ok) {
        showInlineStatus(escapeHtml(res.message || "Analysis failed."), true);
        return;
      }

      popupResult.style.display = "none";
      popupResult.innerHTML = "";
      loadState();
    }
  );
}

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer?.files?.[0]) {
    scanLocalFile(e.dataTransfer.files[0]);
  }
});
fileInput.addEventListener("change", (e) => {
  if (e.target.files?.[0]) {
    scanLocalFile(e.target.files[0]);
    e.target.value = "";
  }
});

loadState();
