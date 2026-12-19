const MENU_ID = "scan-with-veriscan";
const PRODUCTION_BASE_URL =
  "https://rithwik-14-80--veriscan-backend-fastapi-app.us-east.modal.run";
const LOCAL_BASE_URL = "http://127.0.0.1:8001";
const ANALYZE_TIMEOUT_MS = 95000;
const STREAM_FRAME_TIMEOUT_MS = 10000;
const HEALTH_TIMEOUT_MS = 12000;
const MAX_HISTORY_ITEMS = 10;

let callFrameInFlight = false;

function registerContextMenu() {
  try {
    chrome.contextMenus.removeAll(() => {
      void chrome.runtime?.lastError;
      chrome.contextMenus.create(
        {
          id: MENU_ID,
          title: "Scan image with VeriScan",
          contexts: ["image", "page", "link"],
        },
        () => {
          void chrome.runtime?.lastError;
        }
      );
    });
  } catch {
    // Ignore context menu registration errors on teardown.
  }
}

chrome.runtime.onInstalled.addListener(() => {
  registerContextMenu();
  chrome.storage.local.get(["backendMode"], (stored) => {
    if (!stored.backendMode) {
      chrome.storage.local.set({ backendMode: "production" });
    }
  });
});

chrome.runtime.onStartup.addListener(() => {
  registerContextMenu();
});

async function getBackendConfig() {
  return new Promise((resolve) => {
    chrome.storage.local.get(["backendMode"], (data) => {
      const mode = data.backendMode === "local" ? "local" : "production";
      const baseUrl = mode === "local" ? LOCAL_BASE_URL : PRODUCTION_BASE_URL;
      resolve({ mode, baseUrl });
    });
  });
}

function extractProbability(result) {
  const raw = Number(result?.synthetic_probability ?? result?.ai_probability ?? 0);
  if (!Number.isFinite(raw)) return 0;
  return Math.min(100, Math.max(0, raw));
}

function getBadgeSpec(probability, verdictTier) {
  const pct = Number.isFinite(Number(probability))
    ? Math.min(100, Math.max(0, Number(probability)))
    : 0;
  const text = `${Math.round(pct)}%`;
  const tier = String(verdictTier || "").trim().toLowerCase();
  if (tier === "ai" || (!tier && pct >= 58)) {
    return { text, color: "#EF4444" };
  }
  if (tier === "partial" || tier === "uncertain" || (!tier && pct >= 42)) {
    return { text, color: "#F59E0B" };
  }
  return { text, color: "#10B981" };
}

function updateToolbarBadge(probabilityOrNull, verdictTier = "") {
  try {
    if (!chrome.action || typeof chrome.action.setBadgeText !== "function") return;
    if (probabilityOrNull === null || probabilityOrNull === undefined || probabilityOrNull === "") {
      chrome.action.setBadgeText({ text: "" });
      return;
    }
    const { text, color } = getBadgeSpec(probabilityOrNull, verdictTier);
    chrome.action.setBadgeBackgroundColor({ color });
    if (typeof chrome.action.setBadgeTextColor === "function") {
      chrome.action.setBadgeTextColor({ color: "#FFFFFF" });
    }
    chrome.action.setBadgeText({ text });
  } catch {
    // Ignore badge update errors in unsupported contexts.
  }
}

async function createThumbnailUrl(blob, sourceUrl) {
  if (
    blob &&
    typeof createImageBitmap === "function" &&
    typeof OffscreenCanvas === "function"
  ) {
    try {
      const bitmap = await createImageBitmap(blob);
      const maxDim = 120;
      const scale = Math.min(1, maxDim / Math.max(bitmap.width || 1, bitmap.height || 1));
      const w = Math.max(1, Math.round((bitmap.width || 1) * scale));
      const h = Math.max(1, Math.round((bitmap.height || 1) * scale));
      const canvas = new OffscreenCanvas(w, h);
      const ctx = canvas.getContext("2d");
      if (ctx) {
        ctx.drawImage(bitmap, 0, 0, w, h);
        bitmap.close();
        const thumbBlob = await canvas.convertToBlob({ type: "image/jpeg", quality: 0.78 });
        const bytes = new Uint8Array(await thumbBlob.arrayBuffer());
        let binary = "";
        for (let i = 0; i < bytes.length; i += 1) {
          binary += String.fromCharCode(bytes[i]);
        }
        return `data:image/jpeg;base64,${btoa(binary)}`;
      }
      bitmap.close();
    } catch {
      // Fallback to sourceUrl below if decoding fails.
    }
  }
  return sourceUrl && !String(sourceUrl).startsWith("blob:") && sourceUrl !== "local_upload"
    ? sourceUrl
    : "";
}

async function saveScanResult(entry) {
  return new Promise((resolve) => {
    chrome.storage.local.get(["scanHistory"], (data) => {
      const current = Array.isArray(data.scanHistory) ? data.scanHistory : [];
      const updated = [entry, ...current].slice(0, MAX_HISTORY_ITEMS);
      chrome.storage.local.set(
        {
          latestScan: entry,
          scanHistory: updated,
        },
        () => resolve(updated)
      );
    });
  });
}

async function ensureContentScript(tabId) {
  try {
    await chrome.tabs.sendMessage(tabId, { type: "VERISCAN_PING" }, { frameId: 0 });
    return true;
  } catch {
    try {
      await chrome.scripting.insertCSS({
        target: { tabId },
        files: ["content.css"],
      });
      await chrome.scripting.executeScript({
        target: { tabId },
        files: ["content.js"],
      });
      return true;
    } catch {
      return false;
    }
  }
}

async function sendTabMessage(tabId, payload) {
  try {
    await chrome.tabs.sendMessage(tabId, payload, { frameId: 0 });
  } catch {
    const injected = await ensureContentScript(tabId);
    if (injected) {
      try {
        await chrome.tabs.sendMessage(tabId, payload, { frameId: 0 });
      } catch {
        // Tab may have navigated or closed.
      }
    }
  }
}

function guessFilename(srcUrl, contentType) {
  try {
    if (srcUrl && !srcUrl.startsWith("data:")) {
      const url = new URL(srcUrl);
      const last = url.pathname.split("/").filter(Boolean).pop();
      if (last && /\.(jpe?g|png|webp|bmp|gif)$/i.test(last)) {
        try {
          return decodeURIComponent(last);
        } catch {
          return last;
        }
      }
    }
  } catch {
    // Ignore malformed URLs.
  }
  if (contentType && contentType.includes("png")) return "scanned_image.png";
  if (contentType && contentType.includes("webp")) return "scanned_image.webp";
  return "scanned_image.jpg";
}

function dataUrlToBlob(dataUrl) {
  const parts = dataUrl.split(",");
  if (parts.length < 2) {
    throw new Error("Unsupported inline image encoding.");
  }
  const mimeMatch = parts[0].match(/data:([^;]+);base64/i);
  const mime = mimeMatch ? mimeMatch[1] : "image/jpeg";
  const binary = atob(parts[1]);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return new Blob([bytes], { type: mime });
}

async function fetchImageBlob(srcUrl, imageDataUrl = "") {
  if (imageDataUrl && imageDataUrl.startsWith("data:")) {
    const blob = dataUrlToBlob(imageDataUrl);
    console.log("[VeriScan] Image blob prepared from canvas/inline fallback:", blob.size, blob.type);
    return blob;
  }
  if (!srcUrl) {
    throw new Error("No image URL detected on this element.");
  }
  if (srcUrl.startsWith("data:")) {
    const blob = dataUrlToBlob(srcUrl);
    console.log("[VeriScan] Image blob decoded from data URL:", blob.size, blob.type);
    return blob;
  }
  if (srcUrl.startsWith("blob:")) {
    const err = new Error("Blob URL must be captured via page canvas fallback.");
    err.canRetryCanvas = true;
    throw err;
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 20000);
  try {
    const resp = await fetch(srcUrl, {
      credentials: "omit",
      signal: controller.signal,
    });
    if (!resp.ok) {
      const err = new Error(`Could not download image (HTTP ${resp.status}).`);
      err.canRetryCanvas = true;
      throw err;
    }
    const blob = await resp.blob();
    if (!blob || blob.size === 0) {
      const err = new Error("Downloaded image is empty.");
      err.canRetryCanvas = true;
      throw err;
    }
    console.log("[VeriScan] Image blob fetched:", blob.size, blob.type, srcUrl.slice(0, 80));
    return blob;
  } catch (err) {
    console.warn("[VeriScan] Image blob fetch failed:", err?.message || err);
    if (err && err.name === "AbortError") {
      const e = new Error("Timed out fetching the source image.");
      e.canRetryCanvas = true;
      throw e;
    }
    const retryable = new Error(
      err?.message || "Unable to fetch the clicked image directly."
    );
    retryable.canRetryCanvas = true;
    throw retryable;
  } finally {
    clearTimeout(timer);
  }
}

async function postImageToBackend(blob, filename) {
  const { mode, baseUrl } = await getBackendConfig();
  const formData = new FormData();
  formData.append("file", blob, filename || "web_image.jpg");

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), ANALYZE_TIMEOUT_MS);

  try {
    const resp = await fetch(`${baseUrl}/api/v1/extension/analyze`, {
      method: "POST",
      headers: {
        "X-VeriScan-Client": "chrome-extension",
      },
      body: formData,
      signal: controller.signal,
    });

    if (!resp.ok) {
      let detail = "";
      try {
        const errJson = await resp.json();
        detail = errJson?.detail || "";
      } catch {
        detail = "";
      }

      if (resp.status === 429) {
        throw new Error(detail || "Rate limit reached. Please try again later.");
      }
      if (resp.status === 400 || resp.status === 413 || resp.status === 415) {
        throw new Error(detail || "Unsupported or invalid image format.");
      }
      if ([502, 503, 504].includes(resp.status) && mode === "production") {
        throw new Error("Waking up AI engine, please retry in a few seconds.");
      }
      throw new Error(detail || `Analysis failed (HTTP ${resp.status}).`);
    }

    return await resp.json();
  } catch (err) {
    if (err && err.name === "AbortError") {
      throw new Error("Waking up AI engine, please retry in a few seconds.");
    }
    if (err instanceof TypeError) {
      throw new Error(
        "Could not reach VeriScan cloud engine. Please check your connection or retry."
      );
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

async function analyzeAndRecord(blob, filename, sourceUrl) {
  const result = await postImageToBackend(blob, filename);
  const prob = extractProbability(result);
  console.log("[VeriScan] Backend response received:", {
    verdict: result?.verdict,
    synthetic_probability: prob,
    processing_ms: result?.processing_ms,
  });
  const thumbnailUrl = await createThumbnailUrl(blob, sourceUrl);
  const scanId =
    typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
      ? crypto.randomUUID()
      : `${Date.now()}-${Math.random().toString(16).slice(2, 10)}`;
  const imageUrl = thumbnailUrl || (sourceUrl && sourceUrl !== "local_upload" ? sourceUrl : "");
  const normalizedResult = {
    ...result,
    verdict: result?.verdict || "Unknown",
    verdict_tier: result?.verdict_tier || "",
    synthetic_probability: prob,
    manipulation_scope: result?.manipulation_scope || result?.manipulation_type || "None Detected",
    simple_checks: Array.isArray(result?.simple_checks) ? result.simple_checks : [],
    forensic_summary: result?.forensic_summary || {},
    signal_breakdown: result?.signal_breakdown || {},
    file_details: result?.file_details || {},
  };
  const scanRecord = {
    ...normalizedResult,
    id: scanId,
    scanId,
    filename,
    sourceUrl: sourceUrl || "",
    imageUrl,
    thumbnailUrl,
    processing_ms: result?.processing_ms ?? null,
    timestamp: Date.now(),
  };
  await saveScanResult(scanRecord);
  updateToolbarBadge(prob, normalizedResult.verdict_tier);
  return { result: normalizedResult, scanRecord };
}

async function resolveImageFromTab(tabId, frameId) {
  const options = typeof frameId === "number" ? { frameId } : undefined;
  try {
    const res = options
      ? await chrome.tabs.sendMessage(tabId, { type: "VERISCAN_FIND_IMAGE_AT_LAST_POINT" }, options)
      : await chrome.tabs.sendMessage(tabId, { type: "VERISCAN_FIND_IMAGE_AT_LAST_POINT" });
    if (res && res.srcUrl) return res.srcUrl;
  } catch {
    // Fallback to main frame query below if frameId failed.
  }
  if (options) {
    try {
      const res = await chrome.tabs.sendMessage(tabId, { type: "VERISCAN_FIND_IMAGE_AT_LAST_POINT" });
      if (res && res.srcUrl) return res.srcUrl;
    } catch {
      // Ignore if tab cannot receive messages.
    }
  }
  return "";
}

async function captureImageFallbackFromTab(tabId, srcUrl) {
  try {
    const res = await chrome.tabs.sendMessage(
      tabId,
      { type: "VERISCAN_CAPTURE_IMAGE_DATA", srcUrl },
      { frameId: 0 }
    );
    if (res && typeof res.imageDataUrl === "string" && res.imageDataUrl.startsWith("data:")) {
      return res.imageDataUrl;
    }
  } catch {
    // Ignore capture errors
  }
  return "";
}

async function scanImageUrlForTab(tabId, srcUrl, ensureInjected = true) {
  console.log("[VeriScan] Context menu scan start:", { tabId, srcUrl: (srcUrl || "").slice(0, 80) });
  if (ensureInjected) {
    const ready = await ensureContentScript(tabId);
    if (!ready) return;
  }

  await sendTabMessage(tabId, {
    type: "VERISCAN_LOADING",
    srcUrl,
  });

  if (!srcUrl) {
    await sendTabMessage(tabId, {
      type: "VERISCAN_ERROR",
      srcUrl: "",
      message: "No underlying image was found at the clicked position.",
    });
    return;
  }

  try {
    let blob;
    try {
      blob = await fetchImageBlob(srcUrl);
    } catch (fetchErr) {
      if (fetchErr?.canRetryCanvas) {
        const fallbackDataUrl = await captureImageFallbackFromTab(tabId, srcUrl);
        if (fallbackDataUrl) {
          blob = await fetchImageBlob(srcUrl, fallbackDataUrl);
        } else {
          throw fetchErr;
        }
      } else {
        throw fetchErr;
      }
    }
    const filename = guessFilename(srcUrl, blob.type);
    const { result, scanRecord } = await analyzeAndRecord(blob, filename, srcUrl);
    await sendTabMessage(tabId, {
      type: "VERISCAN_SHOW_RESULT",
      data: result,
      imageUrl: scanRecord.imageUrl || srcUrl,
      scanId: scanRecord.scanId,
    });
  } catch (err) {
    await sendTabMessage(tabId, {
      type: "VERISCAN_ERROR",
      srcUrl,
      message: err instanceof Error ? err.message : "Failed to analyze image.",
    });
  }
}

chrome.contextMenus.onClicked.addListener(async (info, tab) => {
  if (info.menuItemId !== MENU_ID || !tab?.id) return;

  const ready = await ensureContentScript(tab.id);
  if (!ready) return;

  let srcUrl = info.srcUrl || "";
  if (!srcUrl) {
    srcUrl = await resolveImageFromTab(tab.id, info.frameId);
  }

  await scanImageUrlForTab(tab.id, srcUrl, false);
});

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (!message || typeof message.type !== "string") return false;

  if (message.type === "VERISCAN_SCAN_URL") {
    const srcUrl = typeof message.srcUrl === "string" ? message.srcUrl : "";
    const imageDataUrl = typeof message.imageDataUrl === "string" ? message.imageDataUrl : "";
    const tabId = sender?.tab?.id;
    console.log("[VeriScan] Hover/URL scan start:", {
      tabId,
      hasDataUrl: Boolean(imageDataUrl),
      srcUrl: srcUrl.slice(0, 80),
    });
    if (!srcUrl && !imageDataUrl) {
      sendResponse({ ok: false, message: "No image URL detected on the selected element." });
      return false;
    }
    (async () => {
      try {
        const blob = await fetchImageBlob(srcUrl, imageDataUrl);
        const filename = guessFilename(srcUrl, blob.type);
        const { result, scanRecord } = await analyzeAndRecord(blob, filename, srcUrl || "canvas_capture");
        const imageUrl = scanRecord.imageUrl || srcUrl;
        sendResponse({
          ok: true,
          data: result,
          result,
          imageUrl,
          srcUrl: imageUrl,
          scanId: scanRecord.scanId,
        });
        if (tabId) {
          await sendTabMessage(tabId, {
            type: "VERISCAN_SHOW_RESULT",
            data: result,
            imageUrl,
            scanId: scanRecord.scanId,
          });
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : "Failed to analyze image.";
        const canRetryCanvas = Boolean(err?.canRetryCanvas) && !imageDataUrl;
        sendResponse({ ok: false, canRetryCanvas, message: msg });
        if (tabId && !canRetryCanvas) {
          await sendTabMessage(tabId, {
            type: "VERISCAN_ERROR",
            srcUrl,
            message: msg,
          });
        }
      }
    })();
    return true;
  }

  if (message.type === "VERISCAN_CLEAR_BADGE") {
    updateToolbarBadge("");
    sendResponse({ ok: true });
    return false;
  }

  if (message.type === "VERISCAN_HEALTH_CHECK") {
    (async () => {
      const { mode, baseUrl } = await getBackendConfig();
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), HEALTH_TIMEOUT_MS);
      try {
        const resp = await fetch(`${baseUrl}/api/health`, {
          signal: controller.signal,
        });
        if (!resp.ok) {
          sendResponse({ ok: false, mode, status: "offline" });
          return;
        }
        const data = await resp.json();
        sendResponse({
          ok: Boolean(data?.status === "ok"),
          modelReady: Boolean(data?.model_ready),
          mode,
          status: data?.model_ready ? "online" : "warming",
        });
      } catch {
        sendResponse({
          ok: false,
          mode,
          status: mode === "production" ? "sleeping" : "offline",
        });
      } finally {
        clearTimeout(timer);
      }
    })();
    return true;
  }

  if (message.type === "VERISCAN_SCAN_FILE") {
    (async () => {
      try {
        const byteArray = new Uint8Array(message.bytes || []);
        const blob = new Blob([byteArray], {
          type: message.mimeType || "image/jpeg",
        });
        const { result } = await analyzeAndRecord(
          blob,
          message.filename || "uploaded_image.jpg",
          "local_upload"
        );
        sendResponse({ ok: true, result });
      } catch (err) {
        sendResponse({
          ok: false,
          message: err instanceof Error ? err.message : "Scan failed.",
        });
      }
    })();
    return true;
  }

  if (message.type === "VERISCAN_ANALYZE_CALL_FRAME") {
    if (callFrameInFlight) {
      sendResponse({ skipped: true, reason: "in_flight" });
      return false;
    }
    const imageDataUrl = String(message.imageDataUrl || "");
    if (!imageDataUrl.startsWith("data:image/")) {
      sendResponse({ error: "Invalid frame payload." });
      return false;
    }

    callFrameInFlight = true;
    (async () => {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), STREAM_FRAME_TIMEOUT_MS);
      try {
        const { baseUrl } = await getBackendConfig();
        const blob = dataUrlToBlob(imageDataUrl);
        const formData = new FormData();
        formData.append("file", blob, "call_frame.jpg");

        const resp = await fetch(`${baseUrl}/api/v1/stream/analyze-frame`, {
          method: "POST",
          headers: {
            "X-VeriScan-Client": "chrome-extension",
          },
          body: formData,
          signal: controller.signal,
        });

        if (!resp.ok) {
          let detail = "";
          try {
            const errBody = await resp.json();
            detail = errBody?.detail || "";
          } catch {
            detail = "";
          }
          sendResponse({
            error: detail || `Stream frame failed (HTTP ${resp.status}).`,
            status: resp.status,
          });
          return;
        }

        const data = await resp.json();
        sendResponse(data);
      } catch (err) {
        if (err && err.name === "AbortError") {
          sendResponse({ error: "Frame analysis timed out." });
        } else {
          sendResponse({
            error: err instanceof Error ? err.message : "Could not reach VeriScan stream engine.",
          });
        }
      } finally {
        clearTimeout(timer);
        callFrameInFlight = false;
      }
    })();
    return true;
  }

  if (message.type === "VERISCAN_CALL_GUARD_STATE") {
    (async () => {
      try {
        const defaultState = {
          enabled: false,
          activeTabSite: "",
          statusText: "Idle",
          smoothedScore: null,
          framesCount: 0,
          pausedReason: "",
          verdictTier: "idle",
          updatedAt: Date.now(),
        };
        if (message.state && typeof message.state === "object") {
          const current = await new Promise((resolve) => {
            chrome.storage.local.get(["callGuardState"], (data) => {
              resolve(data.callGuardState || defaultState);
            });
          });
          const nextState = {
            ...defaultState,
            ...current,
            ...message.state,
            updatedAt: Date.now(),
          };
          await new Promise((resolve) => {
            chrome.storage.local.set({ callGuardState: nextState }, resolve);
          });
          sendResponse({ ok: true, state: nextState });
        } else {
          const existing = await new Promise((resolve) => {
            chrome.storage.local.get(["callGuardState"], (data) => {
              resolve(data.callGuardState || defaultState);
            });
          });
          sendResponse({ ok: true, state: existing });
        }
      } catch {
        sendResponse({ ok: false });
      }
    })();
    return true;
  }

  return false;
});
