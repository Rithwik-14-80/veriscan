(() => {
  if (typeof window.__veriscanCleanup === "function") {
    try {
      window.__veriscanCleanup();
    } catch {
      // Ignore cleanup errors from an earlier injection.
    }
  }
  const staleFloat = document.getElementById("veriscan-floating-host");
  if (staleFloat) staleFloat.remove();
  const staleHover = document.getElementById("veriscan-hover-root");
  if (staleHover) staleHover.remove();
  window.__veriscanContentLoaded = true;

  const ROOT_ID = "veriscan-floating-host";
  const HOVER_ROOT_ID = "veriscan-hover-root";
  const WEB_APP_URL = "https://veriscan-omega.vercel.app";
  const HOVER_MIN_SIZE = 200;
  const IS_TOP_WINDOW = (() => {
    try {
      return window === window.top;
    } catch {
      return false;
    }
  })();
  const VERISCAN_LOGO_SVG = `
    <svg class="vs-logo" viewBox="0 0 24 24" width="22" height="22" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <rect width="24" height="24" rx="6" fill="#070B09" stroke="#2A4238" stroke-width="1"/>
      <path d="M5.5 8V5.5H8M16 5.5H18.5V8M5.5 16V18.5H8M16 18.5H18.5V16" stroke="#34D399" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M8.2 8.2L12 16.5L15.8 8.2" stroke="#F1F5F9" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>
  `.trim();

  let lastContextX = null;
  let lastContextY = null;
  let lastMouseX = null;
  let lastMouseY = null;
  let lastRenderedScanId = null;

  let hoverRafId = null;
  let hoverHideTimer = null;
  let isPillHovered = false;
  let currentHoverSrc = "";
  let currentHoverImg = null;

  let scanElapsedTimerId = null;
  let scanStartMs = 0;
  let scanSeq = 0;
  let dismissedScanSeq = 0;
  const listenerTeardowns = [];

  function isExtensionContextValid() {
    try {
      return Boolean(
        typeof chrome !== "undefined" &&
          chrome.runtime &&
          typeof chrome.runtime.id === "string" &&
          chrome.runtime.id.length > 0
      );
    } catch {
      return false;
    }
  }

  function isContextInvalidatedError(errOrMsg) {
    const msg = String(errOrMsg?.message || errOrMsg || "").toLowerCase();
    return msg.includes("context invalidated");
  }

  const SHADOW_CSS = `
    :host {
      font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
      color: #F1F5F9;
      font-size: 13px;
      line-height: 1.4;
      -webkit-font-smoothing: antialiased;
    }
    *, *::before, *::after {
      box-sizing: border-box;
      font-family: inherit;
    }
    .vs-panel {
      pointer-events: auto;
      width: 100%;
      background: #0F1613;
      color: #F1F5F9;
      border: 1px solid #1C2A24;
      border-radius: 12px;
      box-shadow: 0 22px 48px rgba(0, 0, 0, 0.72), 0 0 0 1px rgba(52, 211, 153, 0.12);
      overflow: hidden;
      animation: vsSlideIn 180ms cubic-bezier(0.16, 1, 0.3, 1);
    }
    @keyframes vsSlideIn {
      from { opacity: 0; transform: translateY(-10px) scale(0.98); }
      to { opacity: 1; transform: translateY(0) scale(1); }
    }
    .vs-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 11px 12px;
      background: #0F1613;
      border-bottom: 1px solid #1C2A24;
      color: #F1F5F9;
    }
    .vs-brand {
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .vs-logo {
      width: 22px;
      height: 22px;
      border-radius: 6px;
      display: block;
      flex-shrink: 0;
    }
    .vs-header-title {
      font-size: 11.5px;
      font-weight: 600;
      color: #8A9A93;
      letter-spacing: 0.01em;
    }
    .vs-close {
      appearance: none;
      border: 1px solid #1C2A24;
      background: #070B09;
      color: #8A9A93;
      width: 24px;
      height: 24px;
      border-radius: 7px;
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 15px;
      line-height: 1;
      transition: background 150ms, color 150ms, border-color 150ms;
    }
    .vs-close:hover {
      background: #141E1A;
      color: #F1F5F9;
      border-color: #2A4238;
    }
    .vs-body {
      padding: 11px 12px 12px;
      color: #F1F5F9;
    }
    .vs-loading-row {
      display: flex;
      align-items: center;
      gap: 11px;
      padding: 8px;
      border-radius: 9px;
      border: 1px solid #1C2A24;
      background: #070B09;
    }
    .vs-spinner {
      width: 20px;
      height: 20px;
      border: 2.5px solid #1C2A24;
      border-top-color: #34D399;
      border-radius: 50%;
      animation: vsSpin 0.8s linear infinite;
      flex-shrink: 0;
    }
    @keyframes vsSpin {
      to { transform: rotate(360deg); }
    }
    .vs-loading-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .vs-loading-title {
      font-size: 12.5px;
      font-weight: 600;
      color: #F1F5F9;
    }
    .vs-elapsed-timer {
      font-size: 11px;
      font-weight: 600;
      color: #34D399;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
    }
    .vs-loading-sub {
      font-size: 11px;
      color: #8A9A93;
      margin-top: 2px;
    }
    .vs-preview-strip {
      display: flex;
      align-items: center;
      gap: 9px;
      padding: 8px;
      border-radius: 9px;
      background: #070B09;
      border: 1px solid #1C2A24;
      margin-bottom: 8px;
    }
    .vs-thumb {
      width: 46px;
      height: 46px;
      border-radius: 8px;
      border: 1px solid #2A4238;
      object-fit: cover;
      flex-shrink: 0;
      background: #0F1613;
    }
    .vs-preview-meta {
      min-width: 0;
      flex: 1;
    }
    .vs-preview-name {
      font-size: 11.5px;
      font-weight: 600;
      color: #F1F5F9;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .vs-preview-sub {
      margin-top: 2px;
      font-size: 10.5px;
      color: #8A9A93;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    .vs-verdict-banner {
      padding: 9px 10px;
      border-radius: 10px;
      border: 1px solid #1C2A24;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 9px;
    }
    .vs-hero-left {
      display: flex;
      align-items: center;
      gap: 9px;
      min-width: 0;
    }
    .vs-hero-thumb {
      width: 46px;
      height: 46px;
      border-radius: 8px;
      border: 1px solid #2A4238;
      object-fit: cover;
      flex-shrink: 0;
      background: #0F1613;
    }
    .vs-big-pct {
      font-size: 24px;
      font-weight: 800;
      line-height: 1;
      letter-spacing: -0.03em;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    .vs-hero-label {
      font-size: 11px;
      color: #8A9A93;
      margin-top: 2px;
    }
    .vs-hero-right {
      display: flex;
      flex-direction: column;
      align-items: flex-end;
      gap: 4px;
      flex-shrink: 0;
    }
    .vs-tone-emerald {
      border-color: rgba(52, 211, 153, 0.40);
      background: rgba(52, 211, 153, 0.12);
    }
    .vs-tone-amber {
      border-color: rgba(251, 191, 36, 0.40);
      background: rgba(251, 191, 36, 0.12);
    }
    .vs-tone-crimson {
      border-color: rgba(244, 63, 94, 0.40);
      background: rgba(244, 63, 94, 0.12);
    }
    .vs-verdict-pill {
      padding: 3px 8px;
      border-radius: 999px;
      font-size: 10.5px;
      font-weight: 700;
      white-space: nowrap;
      border: 1px solid currentColor;
      background: rgba(7, 11, 9, 0.55);
    }
    .vs-verdict-time {
      font-size: 10.5px;
      color: #8A9A93;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    .vs-text-emerald { color: #34D399; }
    .vs-text-amber { color: #FBBF24; }
    .vs-text-crimson { color: #F43F5E; }
    .vs-text-muted { color: #8A9A93; }
    .vs-prob-card {
      background: #070B09;
      border: 1px solid #1C2A24;
      border-radius: 10px;
      padding: 9px 10px;
      margin-top: 8px;
    }
    .vs-file-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
    }
    .vs-file-name {
      font-size: 11.5px;
      font-weight: 500;
      color: #F1F5F9;
      max-width: 230px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .vs-file-res {
      font-size: 10.5px;
      color: #8A9A93;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      white-space: nowrap;
    }
    .vs-bar-track {
      height: 7px;
      width: 100%;
      background: #1C2A24;
      border-radius: 999px;
      overflow: hidden;
      margin-top: 6px;
    }
    .vs-bar-fill {
      height: 100%;
      border-radius: 999px;
      transition: width 350ms ease;
    }
    .vs-fill-emerald { background: linear-gradient(90deg, #34D399, #22D3EE); }
    .vs-fill-amber { background: linear-gradient(90deg, #34D399, #FBBF24); }
    .vs-fill-crimson { background: linear-gradient(90deg, #FBBF24, #F43F5E); }
    .vs-scope-line {
      margin-top: 6px;
      font-size: 11px;
      line-height: 1.4;
      color: #F1F5F9;
    }
    .vs-checks-box {
      background: #070B09;
      border: 1px solid #1C2A24;
      border-radius: 10px;
      padding: 8px 10px;
      margin-top: 8px;
    }
    .vs-check-row {
      padding: 6px 0;
      border-bottom: 1px solid #1C2A24;
    }
    .vs-check-row:last-child {
      border-bottom: none;
      padding-bottom: 0;
    }
    .vs-check-row:first-child {
      padding-top: 0;
    }
    .vs-check-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .vs-check-label {
      font-size: 11.5px;
      font-weight: 600;
      color: #F1F5F9;
    }
    .vs-check-pill {
      font-size: 9.5px;
      font-weight: 600;
      padding: 2px 6px;
      border-radius: 999px;
      white-space: nowrap;
      border: 1px solid currentColor;
    }
    .vs-pill-real {
      color: #34D399;
      background: rgba(52, 211, 153, 0.12);
    }
    .vs-pill-warn {
      color: #FBBF24;
      background: rgba(251, 191, 36, 0.12);
    }
    .vs-pill-ai {
      color: #F87171;
      background: rgba(248, 113, 113, 0.12);
    }
    .vs-pill-neutral {
      color: #94A3B8;
      background: rgba(148, 163, 184, 0.10);
    }
    .vs-check-desc {
      margin-top: 2px;
      font-size: 11px;
      line-height: 1.4;
      color: #8A9A93;
    }
    .vs-details-wrap {
      background: #070B09;
      border: 1px solid #1C2A24;
      border-radius: 9px;
      margin-top: 8px;
      overflow: hidden;
    }
    .vs-details-btn {
      appearance: none;
      width: 100%;
      background: transparent;
      border: none;
      color: #8A9A93;
      padding: 8px 10px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-size: 11px;
      font-weight: 600;
      cursor: pointer;
      transition: color 150ms, background 150ms;
    }
    .vs-details-btn:hover {
      color: #F1F5F9;
      background: #141E1A;
    }
    .vs-details-chevron {
      font-size: 11px;
      transition: transform 180ms ease;
    }
    .vs-details-chevron.open {
      transform: rotate(180deg);
    }
    .vs-details-body {
      display: none;
      padding: 0 10px 9px;
      border-top: 1px solid #1C2A24;
      font-size: 11px;
      color: #8A9A93;
    }
    .vs-details-body.open {
      display: block;
    }
    .vs-kv-row {
      display: flex;
      justify-content: space-between;
      gap: 8px;
      padding: 4px 0;
      border-bottom: 1px solid #1C2A24;
    }
    .vs-kv-key { color: #8A9A93; }
    .vs-kv-val {
      color: #F1F5F9;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      text-align: right;
    }
    .vs-callout {
      border-radius: 8px;
      padding: 7px 9px;
      border: 1px solid #1C2A24;
      background: #0F1613;
      margin-top: 7px;
    }
    .vs-callout-head {
      font-size: 11px;
      font-weight: 600;
      margin-bottom: 2px;
      color: #F1F5F9;
    }
    .vs-callout-body {
      font-size: 11px;
      line-height: 1.4;
      color: #8A9A93;
    }
    .vs-footer {
      display: flex;
      margin-top: 10px;
    }
    .vs-cta {
      flex: 1;
      text-align: center;
      text-decoration: none;
      background: #34D399;
      color: #070B09;
      font-size: 12px;
      font-weight: 600;
      padding: 9px 12px;
      border-radius: 10px;
      transition: background 150ms;
    }
    .vs-cta:hover {
      background: #2BB885;
      color: #070B09;
    }
    .vs-error-box {
      padding: 10px 12px;
      border-radius: 10px;
      border: 1px solid rgba(244, 63, 94, 0.42);
      background: rgba(244, 63, 94, 0.13);
      color: #FDA4AF;
      font-size: 12px;
      line-height: 1.45;
    }
    .vs-notice-box {
      padding: 10px 12px;
      border-radius: 10px;
      border: 1px solid rgba(251, 191, 36, 0.42);
      background: rgba(251, 191, 36, 0.12);
      color: #FDE68A;
      font-size: 12px;
      line-height: 1.45;
    }
    .vs-notice-title {
      font-weight: 700;
      color: #FBBF24;
      margin-bottom: 3px;
    }
    .vs-refresh-btn {
      appearance: none;
      border: none;
      cursor: pointer;
    }
  `;

  function getOrCreateShadow() {
    let host = document.getElementById(ROOT_ID);
    if (!host) {
      host = document.createElement("div");
      host.id = ROOT_ID;
      host.attachShadow({ mode: "open" });
      document.documentElement.appendChild(host);
    }
    host.style.cssText =
      "all: initial; position: fixed !important; top: 16px !important; right: 16px !important; width: 360px !important; max-width: calc(100vw - 32px) !important; max-height: calc(100vh - 32px) !important; overflow-y: auto !important; z-index: 2147483647 !important; display: block !important; opacity: 1 !important; visibility: visible !important; pointer-events: auto !important;";
    return host.shadowRoot;
  }

  function stopElapsedTimer() {
    if (scanElapsedTimerId !== null) {
      clearInterval(scanElapsedTimerId);
      scanElapsedTimerId = null;
    }
  }

  function clearOverlay() {
    stopElapsedTimer();
    dismissedScanSeq = scanSeq;
    const host = document.getElementById(ROOT_ID);
    if (host) host.remove();
  }

  function decodeFilename(raw) {
    const str = String(raw || "Scanned Image");
    try {
      return decodeURIComponent(str);
    } catch {
      return str;
    }
  }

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

  function resolveTier(verdictTier, verdict, prob) {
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

  function getTone(verdict, verdictTier, prob) {
    const tier = resolveTier(verdictTier, verdict, prob);
    if (tier === "partial") {
      return { key: "amber", tier, badge: "PARTIAL EDIT", friendlyTitle: "Partially AI-Edited" };
    }
    if (tier === "uncertain") {
      return { key: "amber", tier, badge: "NEEDS REVIEW", friendlyTitle: "Uncertain / Needs Review" };
    }
    if (tier === "ai") {
      return { key: "crimson", tier, badge: "HIGH RISK", friendlyTitle: "Likely AI-Generated" };
    }
    return { key: "emerald", tier: "authentic", badge: "AUTHENTIC", friendlyTitle: "Likely Authentic" };
  }

  function getPlainExplanation(tier, scope) {
    const s = (scope || "").toLowerCase();
    if (tier === "partial") {
      return "The central subject looks real, while the outer background shows AI replacement or outpainting.";
    }
    if (tier === "uncertain") {
      return "Whole-image neural detectors showed moderate or mixed synthetic signals; manual review is recommended.";
    }
    if (tier === "ai") {
      if (s.includes("face-swap") || s.includes("facial deepfake")) {
        return "Strong signs of facial replacement or deepfake blending were found on the subject's face.";
      }
      return "Our detectors found strong signs that this entire image was generated or heavily altered by AI.";
    }
    return "No signs of AI generation or manipulation were found across this image.";
  }

  function getCheckPillSpec(status) {
    if (status === "AI Detected" || status === "AI Tagged") {
      return { text: "AI Detected", cls: "vs-pill-ai" };
    }
    if (status === "Suspicious" || status === "Needs Review") {
      return { text: "Needs Review", cls: "vs-pill-warn" };
    }
    if (status === "Unavailable" || status === "No Camera Data") {
      return { text: "No Camera Data", cls: "vs-pill-neutral" };
    }
    return { text: "Looks Real", cls: "vs-pill-real" };
  }

  function formatScanSeconds(ms) {
    if (typeof ms !== "number" || Number.isNaN(ms) || ms <= 0) return "";
    const secs = ms / 1000;
    if (secs < 1) return `${secs.toFixed(2)}s`;
    return `${secs.toFixed(1)}s`;
  }

  function buildFallbackSimpleChecks(result, scope) {
    const sb = result?.signal_breakdown || {};
    const verdict = (result?.verdict || "").toLowerCase();
    const isFullAi = !verdict.includes("partially") && (verdict.includes("manipulated") || verdict.includes("ai-generated") || verdict.includes("deepfake"));
    const isPartial = verdict.includes("partially");
    const exif = sb.oem_camera_exif || {};
    return [
      {
        id: "whole_image",
        label: "Whole-Image AI Check",
        status: isFullAi ? "AI Detected" : isPartial ? "Suspicious" : "Authentic",
        summary: isFullAi
          ? "Full-image AI detectors found strong signs that this image was generated by AI."
          : isPartial
            ? "Parts of this image show synthetic editing while other regions look authentic."
            : "The overall image structure matches natural camera capture.",
      },
      {
        id: "face",
        label: "Face & Subject Check",
        status: Number(sb.face_synthetic_score || 0) >= 65 ? "AI Detected" : "Authentic",
        summary:
          Number(sb.face_synthetic_score || 0) >= 65
            ? "Synthetic artifacts or facial manipulation were detected on the central subject."
            : "No facial deepfake or face-swap anomalies were detected.",
      },
      {
        id: "background",
        label: "Background & Edges Check",
        status: Number(sb.background_synthetic_score || 0) >= 55 || isFullAi ? "AI Detected" : "Authentic",
        summary:
          Number(sb.background_synthetic_score || 0) >= 55 || isFullAi
            ? "Background textures or outer borders show synthetic generation patterns."
            : "Background textures and borders look consistent with a real photo.",
      },
      {
        id: "provenance",
        label: "Camera Origin & Metadata",
        status: sb.provenance_ai_detected ? "AI Tagged" : exif.intact ? "Verified" : "Unavailable",
        summary: sb.provenance_ai_detected
          ? `Embedded credentials identify AI tools (${sb.provenance_tool || "Generative AI"}).`
          : exif.intact
            ? `Original camera details preserved (${[exif.make, exif.model].filter(Boolean).join(" ")}).`
            : "No camera metadata found — common in AI images and social media downloads.",
      },
    ];
  }

  function renderPanel(innerHtml, headerTitle = "Latest Scan Result") {
    try {
      const shadow = getOrCreateShadow();
      shadow.innerHTML = `
        <style>${SHADOW_CSS}</style>
        <div class="vs-panel" role="dialog" aria-label="VeriScan Latest Scan Result">
          <div class="vs-header">
            <div class="vs-brand">
              ${VERISCAN_LOGO_SVG}
              <span class="vs-header-title">${escapeHtml(headerTitle)}</span>
            </div>
            <button class="vs-close" type="button" aria-label="Close VeriScan panel">&times;</button>
          </div>
          <div class="vs-body">${innerHtml}</div>
        </div>
      `;
      const panelEl = shadow.querySelector(".vs-panel");
      if (panelEl) {
        for (const evtName of ["click", "mousedown", "pointerdown"]) {
          panelEl.addEventListener(evtName, (e) => e.stopPropagation());
        }
      }
      const closeBtn = shadow.querySelector(".vs-close");
      if (closeBtn) {
        closeBtn.addEventListener("click", (e) => {
          e.preventDefault();
          e.stopPropagation();
          clearOverlay();
        });
      }
      const thumbImgs = shadow.querySelectorAll ? shadow.querySelectorAll(".vs-thumb, .vs-hero-thumb") : [];
      thumbImgs.forEach((imgEl) => {
        imgEl.addEventListener("error", () => {
          imgEl.style.display = "none";
        });
      });
      const detailsBtn = shadow.querySelector(".vs-details-btn");
      const detailsBody = shadow.querySelector(".vs-details-body");
      const detailsChevron = shadow.querySelector(".vs-details-chevron");
      if (detailsBtn && detailsBody) {
        detailsBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          const isOpen = detailsBody.classList.toggle("open");
          detailsBtn.setAttribute("aria-expanded", String(isOpen));
          if (detailsChevron) detailsChevron.classList.toggle("open", isOpen);
        });
      }
      const refreshBtn = shadow.querySelector(".vs-refresh-btn");
      if (refreshBtn) {
        refreshBtn.addEventListener("click", (e) => {
          e.preventDefault();
          e.stopPropagation();
          window.location.reload();
        });
      }
      console.log("[VeriScan] Floating card mounted to #" + ROOT_ID);
    } catch (err) {
      console.error("[VeriScan] Failed to render Shadow DOM panel:", err);
    }
  }

  function showContextInvalidated() {
    if (!IS_TOP_WINDOW) return;
    stopElapsedTimer();
    try {
      renderPanel(
        `
          <div class="vs-notice-box">
            <div class="vs-notice-title">VeriScan Update Required</div>
            <div>VeriScan was updated — press F5 to refresh this page and scan again</div>
          </div>
          <div class="vs-footer">
            <button class="vs-cta vs-refresh-btn" type="button">Refresh Page</button>
          </div>
        `,
        "VeriScan Notice"
      );
    } catch (err) {
      console.error("[VeriScan Extension] Failed to render update notice:", err);
    }
  }

  function showLoading(srcUrl = "") {
    if (!IS_TOP_WINDOW) return;
    stopElapsedTimer();
    scanSeq += 1;
    const currentSeq = scanSeq;
    scanStartMs = Date.now();
    try {
      const thumbHtml = srcUrl
        ? `<div class="vs-preview-strip">
             <img class="vs-thumb" src="${escapeHtml(srcUrl)}" alt="Scanning target" />
             <div class="vs-preview-meta">
               <div class="vs-preview-name">Target Image Queued</div>
               <div class="vs-preview-sub">Persistent scan session active</div>
             </div>
           </div>`
        : "";
      renderPanel(
        `
          ${thumbHtml}
          <div class="vs-loading-row">
            <div class="vs-spinner" aria-hidden="true"></div>
            <div style="flex: 1; min-width: 0;">
              <div class="vs-loading-head">
                <span class="vs-loading-title">Scanning...</span>
                <span class="vs-elapsed-timer">0.0s</span>
              </div>
              <div class="vs-loading-sub">Analyzing image with VeriScan AI...</div>
            </div>
          </div>
        `,
        "VeriScan Analysis"
      );
      scanElapsedTimerId = setInterval(() => {
        if (currentSeq !== scanSeq || dismissedScanSeq === currentSeq) {
          stopElapsedTimer();
          return;
        }
        const host = document.getElementById(ROOT_ID);
        const timerEl = host?.shadowRoot?.querySelector(".vs-elapsed-timer");
        if (!host || !timerEl) {
          stopElapsedTimer();
          return;
        }
        const elapsedSec = Math.max(0, (Date.now() - scanStartMs) / 1000);
        timerEl.textContent = `${elapsedSec.toFixed(1)}s`;
      }, 100);
    } catch (err) {
      stopElapsedTimer();
      console.error("[VeriScan Extension] Failed to show loading card:", err);
    }
  }

  function showError(message) {
    if (!IS_TOP_WINDOW) return;
    stopElapsedTimer();
    try {
      renderPanel(
        `
          <div class="vs-error-box">${escapeHtml(message || "Scan failed.")}</div>
          <div class="vs-footer" style="margin-top: 10px;">
            <a class="vs-cta" href="${WEB_APP_URL}" target="_blank" rel="noopener noreferrer">Open Full VeriScan Web App</a>
          </div>
        `,
        "Scan Error"
      );
    } catch (err) {
      console.error("[VeriScan Extension] Failed to render error panel:", err);
    }
  }

  function safeNumber(val, fallback = 0) {
    const num = Number(val);
    return Number.isFinite(num) ? num : fallback;
  }

  function showResult(result, srcUrl = "", scanId = null) {
    if (!IS_TOP_WINDOW) return;
    stopElapsedTimer();
    try {
      if (!result || typeof result !== "object") {
        console.error("[VeriScan] Missing or invalid result payload:", result);
        showError("Received an incomplete analysis response from the backend.");
        return;
      }
      const resolvedScanId = scanId || result.scanId || result.id || null;
      if (resolvedScanId && lastRenderedScanId === resolvedScanId) {
        return;
      }
      if (resolvedScanId) {
        lastRenderedScanId = resolvedScanId;
      }

      const verdict = String(result.verdict || "Unknown");
      const rawProb = safeNumber(result.synthetic_probability ?? result.ai_probability, 0);
      const prob = Math.min(100, Math.max(0, rawProb));
      const scope = String(result.manipulation_scope || result.manipulation_type || "None Detected");
      const summary = (result.forensic_summary && typeof result.forensic_summary === "object") ? result.forensic_summary : {};
      const sb = (result.signal_breakdown && typeof result.signal_breakdown === "object") ? result.signal_breakdown : {};
      const fileDetails = (result.file_details && typeof result.file_details === "object") ? result.file_details : {};
      const whereAi = String(summary.where_ai_included || "No localized synthetic signals reported.");
      const whereAuth = String(summary.where_authentic || "Authentic photographic consistency check complete.");
      const verdictTier = String(result.verdict_tier || sb.verdict_tier || "");
      const tone = getTone(verdict, verdictTier, prob);
      const plainDesc = getPlainExplanation(tone.tier, scope);
      const scanTime = formatScanSeconds(result.processing_ms);
      const simpleChecks =
        Array.isArray(result.simple_checks) && result.simple_checks.length > 0
          ? result.simple_checks
          : buildFallbackSimpleChecks(result, scope);

      console.log("[VeriScan] Rendering floating verdict card:", { verdict, prob, scanId: resolvedScanId });

      const td = result.technical_details && typeof result.technical_details === "object" ? result.technical_details : {};
      const fullAiVal = safeNumber(td.full_image_ai ?? sb.ai_detector_score, 0).toFixed(1);
      const siglipVal = safeNumber(td.deepfake_siglip ?? sb.siglip_score, 0).toFixed(1);
      const vitVal = safeNumber(td.ai_vs_df_synthetic ?? sb.vit_ai_score ?? sb.global_raw?.p_vit_combined, 0).toFixed(1);
      const raiwVal = safeNumber(td.raiw_score ?? sb.raiw_source_score, 0).toFixed(1);
      const raiwStatusText = String(
        td.raiw_status || sb.raiw_status || (sb.raiw_detected ? "AI" : "Inconclusive / Unknown")
      );
      const exifStatusText = String(
        td.exif_status || sb.exif_status || (sb.oem_camera_exif?.intact ? "Intact OEM EXIF" : "Missing / Stripped")
      );
      const logicVersionText = String(result.logic_version || td.logic_version || sb.logic_version || "3.3.0");
      const backendEnvText = String(result.backend_env || td.backend_env || sb.backend_env || "modal");
      const rawScores = sb.raw_model_scores && typeof sb.raw_model_scores === "object" ? sb.raw_model_scores : null;
      const filename = decodeFilename(fileDetails.filename || result.filename || "Scanned Web Image");
      const resolution = fileDetails.resolution || "";
      const previewSrc = sanitizeImageSrc(srcUrl || result.imageUrl || result.thumbnailUrl || "");
      const pctText = `${prob.toFixed(1)}%`;

      const checksHtml = simpleChecks
        .map((item) => {
          const pill = getCheckPillSpec(item.status);
          return `
            <div class="vs-check-row">
              <div class="vs-check-top">
                <span class="vs-check-label">${escapeHtml(item.label)}</span>
                <span class="vs-check-pill ${pill.cls}">${escapeHtml(pill.text)}</span>
              </div>
              <div class="vs-check-desc">${escapeHtml(item.summary)}</div>
            </div>
          `;
        })
        .join("");

      renderPanel(`
        <div class="vs-verdict-banner vs-tone-${tone.key}">
          <div class="vs-hero-left">
            ${
              previewSrc && !String(previewSrc).startsWith("blob:")
                ? `<img class="vs-hero-thumb" src="${escapeHtml(previewSrc)}" alt="Scanned preview" />`
                : ""
            }
            <div>
              <div class="vs-big-pct vs-text-${tone.key}">${escapeHtml(pctText)}</div>
              <div class="vs-hero-label">AI Likelihood</div>
            </div>
          </div>
          <div class="vs-hero-right">
            <span class="vs-verdict-pill vs-text-${tone.key}">${escapeHtml(tone.friendlyTitle)}</span>
            ${scanTime ? `<span class="vs-verdict-time">${escapeHtml(scanTime)}</span>` : ""}
          </div>
        </div>

        <div class="vs-prob-card">
          <div class="vs-file-row">
            <span class="vs-file-name" title="${escapeHtml(filename)}">${escapeHtml(filename)}</span>
            ${resolution ? `<span class="vs-file-res">${escapeHtml(resolution)}</span>` : ""}
          </div>
          <div class="vs-bar-track">
            <div class="vs-bar-fill vs-fill-${tone.key}" style="width: ${prob.toFixed(1)}%;"></div>
          </div>
          <div class="vs-scope-line">Scope: ${escapeHtml(scope)}</div>
        </div>

        <div class="vs-checks-box">
          ${checksHtml}
        </div>

      <div class="vs-details-wrap">
        <button class="vs-details-btn" type="button" aria-expanded="false">
          <span>Technical Details</span>
          <span class="vs-details-chevron">&#9662;</span>
        </button>
        <div class="vs-details-body">
          <div class="vs-kv-row"><span class="vs-kv-key">Model Verdict</span><span class="vs-kv-val">${escapeHtml(verdict)} (${prob.toFixed(2)}%)</span></div>
          <div class="vs-kv-row"><span class="vs-kv-key">Manipulation Scope</span><span class="vs-kv-val">${escapeHtml(scope)}</span></div>
          <div class="vs-kv-row"><span class="vs-kv-key">Full-Image AI</span><span class="vs-kv-val">${fullAiVal}%${rawScores?.full_image_ai !== undefined ? ` (raw ${safeNumber(rawScores.full_image_ai, 0).toFixed(1)}%)` : ""}</span></div>
          <div class="vs-kv-row"><span class="vs-kv-key">Deepfake SigLIP</span><span class="vs-kv-val">${siglipVal}%${rawScores?.deepfake_siglip !== undefined ? ` (raw ${safeNumber(rawScores.deepfake_siglip, 0).toFixed(1)}%)` : ""}</span></div>
          <div class="vs-kv-row"><span class="vs-kv-key">AI-vs-DF-vs-Real</span><span class="vs-kv-val">${vitVal}%</span></div>
          <div class="vs-kv-row"><span class="vs-kv-key">RAIW Source</span><span class="vs-kv-val">${raiwVal}% (${escapeHtml(raiwStatusText)})</span></div>
          <div class="vs-kv-row"><span class="vs-kv-key">EXIF Status</span><span class="vs-kv-val">${escapeHtml(exifStatusText)}</span></div>
          <div class="vs-kv-row"><span class="vs-kv-key">Face / Border AI</span><span class="vs-kv-val">${safeNumber(td.face_ai ?? sb.face_synthetic_score ?? result?.face_score, 0).toFixed(1)}% / ${safeNumber(td.border_ai ?? sb.background_synthetic_score ?? result?.background_score, 0).toFixed(1)}%</span></div>
          ${td.stage_exited ? `<div class="vs-kv-row"><span class="vs-kv-key">Stage Exited</span><span class="vs-kv-val">${escapeHtml(String(td.stage_exited))}</span></div>` : ""}
          ${td.primary_model ? `<div class="vs-kv-row"><span class="vs-kv-key">Primary Model</span><span class="vs-kv-val">${escapeHtml(String(td.primary_model))}${td.fallback_active ? " (Fallback)" : ""}</span></div>` : ""}
          ${(td.p_face_v2 ?? td.p_c_face ?? td.model_c_face_crop) !== undefined ? `<div class="vs-kv-row"><span class="vs-kv-key">Dual-Face (v2 / v1)</span><span class="vs-kv-val">${typeof td.p_face_v2 === "number" ? `${(safeNumber(td.p_face_v2, 0) * 100).toFixed(1)}% / ${(safeNumber(td.p_face_v1, 0) * 100).toFixed(1)}%` : escapeHtml(String(td.p_face_v2 ?? td.p_c_face ?? td.model_c_face_crop))}</span></div>` : ""}
          ${td.face_detector_used ? `<div class="vs-kv-row"><span class="vs-kv-key">Face Detector / Area</span><span class="vs-kv-val">${escapeHtml(String(td.face_detector_used))} (${(safeNumber(td.face_area_ratio, 0) * 100).toFixed(1)}%)</span></div>` : ""}
          ${typeof td.bg_ai_score === "number" ? `<div class="vs-kv-row"><span class="vs-kv-key">Stage 2 Textured BG AI</span><span class="vs-kv-val">${(safeNumber(td.bg_ai_score, 0) * 100).toFixed(1)}% (ELA ${safeNumber(td.bg_ela_delta, 0).toFixed(2)})</span></div>` : ""}
          <div class="vs-kv-row"><span class="vs-kv-key">Logic Version / Env</span><span class="vs-kv-val">v${escapeHtml(logicVersionText)} (${escapeHtml(backendEnvText)})</span></div>
          ${scanTime ? `<div class="vs-kv-row"><span class="vs-kv-key">Scan Time</span><span class="vs-kv-val">${escapeHtml(scanTime)}</span></div>` : ""}
          <div class="vs-callout">
            <div class="vs-callout-head ${tone.key === "crimson" ? "vs-text-crimson" : tone.key === "amber" ? "vs-text-amber" : "vs-text-muted"}">Where AI Was Detected</div>
            <div class="vs-callout-body">${escapeHtml(whereAi)}</div>
          </div>
          <div class="vs-callout">
            <div class="vs-callout-head vs-text-emerald">Where Image Looks Authentic</div>
            <div class="vs-callout-body">${escapeHtml(whereAuth)}</div>
          </div>
        </div>
      </div>

      <div class="vs-footer">
        <a class="vs-cta" href="${WEB_APP_URL}" target="_blank" rel="noopener noreferrer">Open Full VeriScan Web App</a>
      </div>
    `);
    } catch (err) {
      console.error("[VeriScan Extension] Failed to render result panel:", err);
      showError("Unable to render scan verdict card.");
    }
  }

  function getOrCreateHoverShadow() {
    let host = document.getElementById(HOVER_ROOT_ID);
    if (!host) {
      host = document.createElement("div");
      host.id = HOVER_ROOT_ID;
      host.attachShadow({ mode: "open" });
      document.documentElement.appendChild(host);
    }
    host.style.cssText =
      "all: initial; position: fixed !important; top: 0 !important; left: 0 !important; width: 0 !important; height: 0 !important; display: block !important; visibility: visible !important; opacity: 1 !important; pointer-events: none !important; z-index: 2147483646 !important;";
    return host.shadowRoot;
  }

  function hideHoverBadge() {
    if (hoverHideTimer) {
      clearTimeout(hoverHideTimer);
      hoverHideTimer = null;
    }
    isPillHovered = false;
    currentHoverSrc = "";
    currentHoverImg = null;
    const host = document.getElementById(HOVER_ROOT_ID);
    if (host) host.remove();
  }

  function scheduleHideHoverBadge() {
    if (hoverHideTimer || isPillHovered) return;
    hoverHideTimer = setTimeout(() => {
      hoverHideTimer = null;
      if (!isPillHovered) {
        hideHoverBadge();
      }
    }, 140);
  }

  function resolveAbsoluteUrl(rawUrl) {
    if (!rawUrl) return "";
    const trimmed = rawUrl.trim();
    if (!trimmed) return "";
    if (trimmed.startsWith("data:") || trimmed.startsWith("blob:")) return trimmed;
    try {
      const resolved = new URL(trimmed, window.location.href).href;
      return /^https?:/i.test(resolved) ? resolved : "";
    } catch {
      return "";
    }
  }

  async function captureImgAsDataUrl(imgEl, fallbackUrl = "") {
    // Try raw byte fetch FIRST (including page cookies / blob URLs) so JPEG/PNG frequency artifacts stay intact.
    const urlToFetch = fallbackUrl || (imgEl ? extractBestImageSrc(imgEl) : "");
    if (urlToFetch && typeof fetch === "function") {
      try {
        const resp = await fetch(urlToFetch, { credentials: "include" });
        if (resp.ok) {
          const blob = await resp.blob();
          if (blob && blob.size > 0 && typeof FileReader === "function") {
            const rawDataUrl = await new Promise((resolve) => {
              const reader = new FileReader();
              reader.onloadend = () => resolve(typeof reader.result === "string" ? reader.result : "");
              reader.onerror = () => resolve("");
              reader.readAsDataURL(blob);
            });
            if (rawDataUrl && rawDataUrl.startsWith("data:")) {
              console.log("[VeriScan] Preserved raw image bytes via authenticated fetch.");
              return rawDataUrl;
            }
          }
        }
      } catch (err) {
        console.warn("[VeriScan] Raw page fetch failed, falling back to canvas:", err?.message || err);
      }
    }

    // Only fall back to offscreen canvas re-encoding if direct raw fetch is blocked.
    if (imgEl) {
      try {
        const w = imgEl.naturalWidth || imgEl.width || 0;
        const h = imgEl.naturalHeight || imgEl.height || 0;
        if (w > 0 && h > 0) {
          const maxSide = 1600;
          const scale = Math.min(1, maxSide / Math.max(w, h));
          const canvas = document.createElement("canvas");
          canvas.width = Math.max(1, Math.round(w * scale));
          canvas.height = Math.max(1, Math.round(h * scale));
          const ctx = canvas.getContext("2d");
          if (ctx) {
            ctx.drawImage(imgEl, 0, 0, canvas.width, canvas.height);
            const dataUrl = canvas.toDataURL("image/png");
            if (dataUrl && dataUrl.startsWith("data:image/")) {
              console.log("[VeriScan] Captured image via lossless PNG canvas fallback.");
              return dataUrl;
            }
          }
        }
      } catch (err) {
        console.warn("[VeriScan] Direct canvas read blocked/tainted:", err?.message || err);
      }
    }
    return "";
  }

  function extractBestImageSrc(img) {
    if (!img) return "";
    const srcset = (img.getAttribute("srcset") || img.srcset || "").trim();
    if (srcset) {
      // Split between descriptor and next URL so commas inside CDN query/path params stay intact.
      const entries = srcset.split(/,\s+(?=(?:https?:|data:|\/|\.\.?\/))/i);
      let bestUrl = "";
      let bestWeight = -1;
      for (const entry of entries) {
        const match = entry.trim().match(/^(\S+)(?:\s+(\d+(?:\.\d+)?)(w|x))?/i);
        if (!match) continue;
        const candidateUrl = resolveAbsoluteUrl(match[1]);
        if (!candidateUrl) continue;
        const num = match[2] ? parseFloat(match[2]) : 1;
        const unit = (match[3] || "w").toLowerCase();
        const weight = unit === "x" ? num * 1000 : num;
        if (weight > bestWeight) {
          bestWeight = weight;
          bestUrl = candidateUrl;
        }
      }
      if (bestUrl) return bestUrl;
    }
    return resolveAbsoluteUrl(img.currentSrc || img.src || img.getAttribute("src") || "");
  }

  function isOwnExtensionElement(el) {
    if (!el) return false;
    return Boolean(
      el.id === ROOT_ID ||
        el.id === HOVER_ROOT_ID ||
        (typeof el.closest === "function" &&
          (el.closest(`#${ROOT_ID}`) || el.closest(`#${HOVER_ROOT_ID}`)))
    );
  }

  function rectContainsPoint(rect, x, y, pad = 6) {
    return (
      x >= rect.left - pad &&
      x <= rect.right + pad &&
      y >= rect.top - pad &&
      y <= rect.bottom + pad
    );
  }

  function pointDistanceToRect(rect, x, y) {
    const dx = Math.max(rect.left - x, 0, x - rect.right);
    const dy = Math.max(rect.top - y, 0, y - rect.bottom);
    return Math.hypot(dx, dy);
  }

  function isHeaderOrNavElement(el) {
    if (!el || typeof el.closest !== "function") return false;
    return Boolean(el.closest("header, nav, [role='banner'], [role='navigation']"));
  }

  function isVisibleLargeImage(img, minWidth, minHeight, options = {}) {
    const { excludeNavHeader = false } = options;
    if (!img || isOwnExtensionElement(img)) return null;
    if (excludeNavHeader && isHeaderOrNavElement(img)) return null;
    if (img.complete && img.naturalWidth === 0) return null;
    const rect = img.getBoundingClientRect();
    if (rect.width < minWidth || rect.height < minHeight) return null;
    const style = window.getComputedStyle(img);
    if (
      style.display === "none" ||
      style.visibility === "hidden" ||
      parseFloat(style.opacity || "1") === 0
    ) {
      return null;
    }
    const srcUrl = extractBestImageSrc(img);
    if (!srcUrl) return null;
    const naturalArea = (img.naturalWidth || 0) * (img.naturalHeight || 0);
    const displayArea = rect.width * rect.height;
    return {
      img,
      rect,
      srcUrl,
      score: naturalArea > 0 ? naturalArea : displayArea,
    };
  }

  function findBestImageAtPoint(x, y, minWidth = 48, minHeight = 48, options = {}) {
    const { allowNearFallback = true, excludeNavHeader = false } = options;
    if (typeof x !== "number" || typeof y !== "number") return null;
    const stack = document.elementsFromPoint(x, y);
    const seen = new Set();
    const directOverlapMatches = [];
    const nearContainerMatches = [];
    const overlapPad = allowNearFallback ? 8 : 0;

    const considerImg = (img, allowNear) => {
      if (!img || seen.has(img)) return;
      seen.add(img);
      const info = isVisibleLargeImage(img, minWidth, minHeight, { excludeNavHeader });
      if (!info) return;
      if (rectContainsPoint(info.rect, x, y, overlapPad)) {
        directOverlapMatches.push(info);
      } else if (allowNearFallback && allowNear && pointDistanceToRect(info.rect, x, y) <= 32) {
        nearContainerMatches.push(info);
      }
    };

    for (const el of stack) {
      if (isOwnExtensionElement(el)) continue;
      if (excludeNavHeader && isHeaderOrNavElement(el)) return null;
      if (el.tagName === "IMG") {
        considerImg(el, false);
      }
      // Walk up nearby parent wrappers (handles Instagram / Kaggle overlay divs).
      let parent = el;
      for (let depth = 0; depth < 6 && parent && parent !== document.body; depth += 1) {
        if (parent.tagName === "IMG") {
          considerImg(parent, depth <= 3);
        } else if (typeof parent.querySelectorAll === "function") {
          const imgs = parent.querySelectorAll("img");
          for (let i = 0; i < imgs.length && i < 24; i += 1) {
            considerImg(imgs[i], depth <= 3);
          }
        }
        parent = parent.parentElement;
      }
      if (directOverlapMatches.length > 0 && stack.indexOf(el) >= 3) break;
    }

    const pool =
      directOverlapMatches.length > 0 ? directOverlapMatches : nearContainerMatches;
    if (pool.length === 0) return null;

    pool.sort((a, b) => b.score - a.score);
    return pool[0];
  }

  function showHoverBadge(candidate) {
    if (!candidate?.img || !candidate.srcUrl) return;
    if (hoverHideTimer) {
      clearTimeout(hoverHideTimer);
      hoverHideTimer = null;
    }

    // Strictly use live viewport getBoundingClientRect() (never scrollX/scrollY) and verify visible top corner.
    const rect = candidate.img.getBoundingClientRect();
    if (
      rect.width < HOVER_MIN_SIZE ||
      rect.height < HOVER_MIN_SIZE ||
      rect.top < 0 ||
      rect.bottom <= 40 ||
      rect.top >= window.innerHeight - 40 ||
      rect.left >= window.innerWidth - 40 ||
      rect.right <= 40
    ) {
      hideHoverBadge();
      return;
    }

    const clampedTop = Math.min(Math.max(8, rect.top + 10), Math.max(8, rect.bottom - 36));
    const clampedLeft = Math.min(
      Math.max(8, rect.left + 10),
      Math.max(8, Math.min(rect.right - 152, window.innerWidth - 158))
    );

    // Do not float the pill over sticky headers, navbars, or dataset title banners covering the corner.
    const topLayerAtPill = document.elementsFromPoint(clampedLeft + 10, clampedTop + 10);
    if (
      topLayerAtPill.some(
        (el) => !isOwnExtensionElement(el) && isHeaderOrNavElement(el)
      )
    ) {
      hideHoverBadge();
      return;
    }

    currentHoverSrc = candidate.srcUrl;
    currentHoverImg = candidate.img;

    const shadow = getOrCreateHoverShadow();
    let pill = shadow.querySelector(".vs-hover-pill");
    if (!pill) {
      shadow.innerHTML = `
        <style>
          :host { all: initial !important; }
          .vs-hover-pill {
            pointer-events: auto;
            position: fixed;
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 5px 10px 5px 8px;
            border-radius: 999px;
            border: 1px solid rgba(52, 211, 153, 0.55);
            background: rgba(7, 11, 9, 0.88);
            backdrop-filter: blur(8px);
            -webkit-backdrop-filter: blur(8px);
            color: #F8FAFC;
            font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: -0.01em;
            line-height: 1;
            cursor: pointer;
            box-shadow: 0 6px 18px rgba(0, 0, 0, 0.45), 0 0 0 1px rgba(52, 211, 153, 0.12);
            transition: background 150ms ease, border-color 150ms ease, transform 150ms ease, opacity 150ms ease;
            user-select: none;
            opacity: 0.94;
          }
          .vs-hover-pill:hover {
            opacity: 1;
            background: rgba(15, 22, 19, 0.96);
            border-color: #34D399;
            color: #34D399;
            transform: translateY(-1px);
          }
          .vs-hover-dot {
            width: 7px;
            height: 7px;
            border-radius: 999px;
            background: #34D399;
            box-shadow: 0 0 6px rgba(52, 211, 153, 0.8);
            flex-shrink: 0;
          }
        </style>
        <button class="vs-hover-pill" type="button" aria-label="Scan image with VeriScan">
          <span class="vs-hover-dot"></span>
          <span>Scan with VeriScan</span>
        </button>
      `;
      pill = shadow.querySelector(".vs-hover-pill");
      pill.addEventListener("mouseenter", () => {
        isPillHovered = true;
        if (hoverHideTimer) {
          clearTimeout(hoverHideTimer);
          hoverHideTimer = null;
        }
      });
      pill.addEventListener("mouseleave", () => {
        isPillHovered = false;
        scheduleHideHoverBadge();
      });
      for (const evtName of ["mousedown", "pointerdown", "mouseup"]) {
        pill.addEventListener(evtName, (event) => {
          event.stopPropagation();
          if (typeof event.stopImmediatePropagation === "function") {
            event.stopImmediatePropagation();
          }
        });
      }
      pill.addEventListener("click", (event) => {
        event.preventDefault();
        event.stopPropagation();
        if (typeof event.stopImmediatePropagation === "function") {
          event.stopImmediatePropagation();
        }
        const targetUrl = currentHoverSrc;
        const targetImg = currentHoverImg;
        hideHoverBadge();
        if (!targetUrl && !targetImg) return;

        if (!isExtensionContextValid()) {
          showContextInvalidated();
          return;
        }

        const mySeq = scanSeq + 1;
        console.log("[VeriScan] Hover scan started:", (targetUrl || "").slice(0, 80));
        showLoading(targetUrl);

        (async () => {
          try {
            let initialDataUrl = "";
            if (targetUrl.startsWith("blob:") || targetUrl.startsWith("data:")) {
              initialDataUrl = targetUrl.startsWith("data:")
                ? targetUrl
                : await captureImgAsDataUrl(targetImg, targetUrl);
              if (!initialDataUrl) {
                if (dismissedScanSeq !== mySeq) {
                  showError("Could not capture blob image from page canvas. Please try downloading and scanning in the popup.");
                }
                return;
              }
            }

            const dispatchScan = (dataUrlToSend) => {
              if (dismissedScanSeq === mySeq) return;
              if (!isExtensionContextValid()) {
                showContextInvalidated();
                return;
              }
              try {
                const maybePromise = chrome.runtime.sendMessage(
                  {
                    type: "VERISCAN_SCAN_URL",
                    srcUrl: targetUrl,
                    imageDataUrl: dataUrlToSend || "",
                  },
                  (res) => {
                    try {
                      if (!isExtensionContextValid()) {
                        showContextInvalidated();
                        return;
                      }
                      let lastErr = null;
                      try {
                        lastErr = chrome.runtime?.lastError || null;
                      } catch (e) {
                        if (isContextInvalidatedError(e)) {
                          showContextInvalidated();
                          return;
                        }
                      }
                      if (lastErr) {
                        console.error("[VeriScan] Runtime sendMessage error:", lastErr.message);
                        if (isContextInvalidatedError(lastErr.message)) {
                          showContextInvalidated();
                        } else if (dismissedScanSeq !== mySeq) {
                          showError("Extension background worker did not respond. Please retry.");
                        }
                        return;
                      }
                      if (dismissedScanSeq === mySeq) return;
                      if (!res || !res.ok) {
                        if (res?.canRetryCanvas && !dataUrlToSend) {
                          console.log("[VeriScan] Direct fetch blocked; retrying with canvas/page capture...");
                          captureImgAsDataUrl(targetImg, targetUrl)
                            .then((captured) => {
                              if (captured) {
                                dispatchScan(captured);
                              } else if (dismissedScanSeq !== mySeq) {
                                showError(res?.message || "Failed to analyze image.");
                              }
                            })
                            .catch(() => {
                              if (dismissedScanSeq !== mySeq) {
                                showError(res?.message || "Failed to analyze image.");
                              }
                            });
                          return;
                        }
                        showError(res?.message || "Failed to analyze image.");
                        return;
                      }
                      const payload = res.data || res.result;
                      console.log("[VeriScan] Hover scan verdict received:", payload?.verdict, payload?.synthetic_probability);
                      showResult(payload, res.imageUrl || res.srcUrl || targetUrl, res.scanId || payload?.scanId || null);
                    } catch (innerErr) {
                      if (isContextInvalidatedError(innerErr) || !isExtensionContextValid()) {
                        showContextInvalidated();
                      } else if (dismissedScanSeq !== mySeq) {
                        showError("Unable to process scan response.");
                      }
                    }
                  }
                );
                if (maybePromise && typeof maybePromise.catch === "function") {
                  maybePromise.catch((err) => {
                    if (isContextInvalidatedError(err) || !isExtensionContextValid()) {
                      showContextInvalidated();
                    } else if (dismissedScanSeq !== mySeq) {
                      showError("Extension background worker did not respond. Please retry.");
                    }
                  });
                }
              } catch (err) {
                if (isContextInvalidatedError(err) || !isExtensionContextValid()) {
                  showContextInvalidated();
                } else if (dismissedScanSeq !== mySeq) {
                  showError("Failed to contact VeriScan background worker. Please retry.");
                }
              }
            };

            dispatchScan(initialDataUrl);
          } catch (err) {
            if (isContextInvalidatedError(err) || !isExtensionContextValid()) {
              showContextInvalidated();
            } else if (dismissedScanSeq !== mySeq) {
              showError(err?.message || "Failed to start image scan.");
            }
          }
        })();
      });
    }

    pill.style.left = `${Math.round(clampedLeft)}px`;
    pill.style.top = `${Math.round(clampedTop)}px`;
  }

  function addManagedListener(target, type, fn, options) {
    if (!target || typeof target.addEventListener !== "function") return;
    target.addEventListener(type, fn, options);
    listenerTeardowns.push(() => {
      try {
        if (typeof target.removeEventListener === "function") {
          target.removeEventListener(type, fn, options);
        }
      } catch {
        // Ignore teardown errors.
      }
    });
  }

  addManagedListener(
    document,
    "contextmenu",
    (event) => {
      lastContextX = event.clientX;
      lastContextY = event.clientY;
      hideHoverBadge();
    },
    true
  );

  addManagedListener(
    document,
    "mousemove",
    (event) => {
      lastMouseX = event.clientX;
      lastMouseY = event.clientY;
      if (isPillHovered) return;
      if (hoverRafId !== null) return;
      let syncCompleted = false;
      hoverRafId = window.requestAnimationFrame(() => {
        syncCompleted = true;
        hoverRafId = null;
        if (isPillHovered || lastMouseX === null || lastMouseY === null) return;
        const candidate = findBestImageAtPoint(
          lastMouseX,
          lastMouseY,
          HOVER_MIN_SIZE,
          HOVER_MIN_SIZE,
          { allowNearFallback: false, excludeNavHeader: true }
        );
        if (candidate) {
          showHoverBadge(candidate);
        } else {
          if (currentHoverImg) {
            const curRect = currentHoverImg.getBoundingClientRect();
            if (!rectContainsPoint(curRect, lastMouseX, lastMouseY, 0)) {
              hideHoverBadge();
            } else {
              scheduleHideHoverBadge();
            }
          }
        }
      });
      if (syncCompleted) hoverRafId = null;
    },
    { passive: true }
  );

  addManagedListener(document, "mouseleave", () => {
    hideHoverBadge();
  });

  // Capture scroll events across nested containers (Kaggle, Instagram feeds, modals) too; never close the result card.
  addManagedListener(
    document,
    "scroll",
    () => {
      if (currentHoverImg) hideHoverBadge();
    },
    { capture: true, passive: true }
  );

  addManagedListener(
    window,
    "resize",
    () => {
      if (currentHoverImg) hideHoverBadge();
    },
    { passive: true }
  );

  addManagedListener(window, "blur", () => {
    if (currentHoverImg) hideHoverBadge();
  });

  addManagedListener(document, "visibilitychange", () => {
    if (document.hidden && currentHoverImg) hideHoverBadge();
  });

  addManagedListener(document, "keydown", (event) => {
    // Only close hover pill on Escape; keep the Verdict Card open until user clicks Close.
    if (event.key === "Escape" && document.getElementById(HOVER_ROOT_ID)) {
      hideHoverBadge();
    }
  });

  const onRuntimeMessage = (message, _sender, sendResponse) => {
    if (!isExtensionContextValid()) return false;
    if (!message || typeof message.type !== "string") return false;
    try {
      if (message.type === "VERISCAN_PING") {
        sendResponse({ ok: true });
        return false;
      }
      if (message.type === "VERISCAN_FIND_IMAGE_AT_LAST_POINT") {
        const x = lastContextX !== null ? lastContextX : lastMouseX;
        const y = lastContextY !== null ? lastContextY : lastMouseY;
        const candidate = findBestImageAtPoint(x, y, 48, 48, {
          allowNearFallback: true,
          excludeNavHeader: false,
        });
        sendResponse({
          ok: Boolean(candidate?.srcUrl),
          srcUrl: candidate?.srcUrl || "",
          width: candidate?.img?.naturalWidth || Math.round(candidate?.rect?.width || 0),
          height: candidate?.img?.naturalHeight || Math.round(candidate?.rect?.height || 0),
        });
        return false;
      }
      if (message.type === "VERISCAN_CAPTURE_IMAGE_DATA") {
        const x = lastContextX !== null ? lastContextX : lastMouseX;
        const y = lastContextY !== null ? lastContextY : lastMouseY;
        const candidate =
          x !== null && y !== null
            ? findBestImageAtPoint(x, y, 48, 48, { allowNearFallback: true, excludeNavHeader: false })
            : null;
        (async () => {
          try {
            const dataUrl = await captureImgAsDataUrl(candidate?.img || null, message.srcUrl || candidate?.srcUrl || "");
            if (isExtensionContextValid()) {
              sendResponse({ ok: Boolean(dataUrl), imageDataUrl: dataUrl });
            }
          } catch {
            if (isExtensionContextValid()) {
              sendResponse({ ok: false, imageDataUrl: "" });
            }
          }
        })();
        return true;
      }
      if (message.type === "VERISCAN_LOADING") {
        hideHoverBadge();
        showLoading(message.srcUrl || "");
        return false;
      }
      if (message.type === "VERISCAN_SHOW_RESULT" || message.type === "VERISCAN_RESULT") {
        const payload = message.data || message.result;
        showResult(
          payload,
          message.imageUrl || message.srcUrl || "",
          message.scanId || payload?.scanId || null
        );
        return false;
      }
      if (message.type === "VERISCAN_ERROR") {
        showError(message.message || "Scan failed.");
        return false;
      }
    } catch (err) {
      if (isContextInvalidatedError(err) || !isExtensionContextValid()) {
        showContextInvalidated();
      }
    }
    return false;
  };

  if (isExtensionContextValid() && chrome.runtime?.onMessage?.addListener) {
    try {
      chrome.runtime.onMessage.addListener(onRuntimeMessage);
      listenerTeardowns.push(() => {
        try {
          if (isExtensionContextValid() && chrome.runtime?.onMessage?.removeListener) {
            chrome.runtime.onMessage.removeListener(onRuntimeMessage);
          }
        } catch {
          // Ignore invalidated context during teardown.
        }
      });
    } catch {
      // Ignore context invalidated on registration.
    }
  }

  const onStorageChanged = (changes, areaName) => {
    try {
      if (!isExtensionContextValid()) return;
      if (areaName !== "local" || !changes.latestScan?.newValue) return;
      if (document.visibilityState !== "visible") return;
      const latest = changes.latestScan.newValue;
      if (!latest || !latest.verdict || latest.sourceUrl === "local_upload") return;
      showResult(
        latest,
        latest.imageUrl || latest.thumbnailUrl || latest.sourceUrl || "",
        latest.scanId || latest.id || null
      );
    } catch (err) {
      if (isContextInvalidatedError(err) || !isExtensionContextValid()) {
        showContextInvalidated();
      }
    }
  };

  if (IS_TOP_WINDOW && isExtensionContextValid() && chrome.storage?.onChanged?.addListener) {
    try {
      chrome.storage.onChanged.addListener(onStorageChanged);
      listenerTeardowns.push(() => {
        try {
          if (isExtensionContextValid() && chrome.storage?.onChanged?.removeListener) {
            chrome.storage.onChanged.removeListener(onStorageChanged);
          }
        } catch {
          // Ignore invalidated context during teardown.
        }
      });
    } catch {
      // Ignore context invalidated on registration.
    }
  }

  window.__veriscanCleanup = () => {
    stopElapsedTimer();
    hideHoverBadge();
    clearOverlay();
    while (listenerTeardowns.length > 0) {
      const fn = listenerTeardowns.pop();
      if (typeof fn === "function") fn();
    }
    window.__veriscanContentLoaded = false;
  };
})();
