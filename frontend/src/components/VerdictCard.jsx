import { useState } from "react";
import {
  AlertTriangle,
  ChevronDown,
  FileDown,
  Loader2,
  ScanSearch,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import LocalizationSummaryPanel from "./LocalizationSummaryPanel.jsx";
import ReactiveButton from "./ReactiveButton.jsx";

function resolveVerdictTier(verdictTier, verdict, syntheticProbability) {
  const tier = String(verdictTier || "").trim().toLowerCase();
  if (tier === "ai" || tier === "partial" || tier === "uncertain" || tier === "authentic") {
    return tier;
  }
  const lower = String(verdict || "").toLowerCase();
  if (lower.includes("partially")) return "partial";
  if (lower.includes("uncertain") || lower.includes("needs review") || lower.includes("suspicious")) {
    return "uncertain";
  }
  if (lower.includes("manipulated") || lower.includes("ai-generated") || lower.includes("deepfake")) {
    return "ai";
  }
  if (typeof syntheticProbability === "number" && !Number.isNaN(syntheticProbability)) {
    if (syntheticProbability >= 58) return "ai";
    if (syntheticProbability >= 42) return "uncertain";
  }
  return "authentic";
}

function getVerdictTheme(verdictTier, verdict, isVideo, syntheticProbability) {
  const tier = resolveVerdictTier(verdictTier, verdict, syntheticProbability);
  if (tier === "partial") {
    return {
      tier,
      tone: "amber",
      friendlyTitle: "Partially AI-Edited",
      badgeText: "PARTIAL EDIT",
      cardClass: "border-[#FBBF24]/40 bg-[#FBBF24]/14",
      iconWrapClass: "border border-[#FBBF24]/30 bg-[#FBBF24]/15 text-[#FBBF24]",
      titleClass: "text-[#FBBF24]",
      pillClass: "border border-[#FBBF24]/40 bg-[#FBBF24]/14 text-[#FBBF24]",
      barClass: "bg-gradient-to-r from-[#34D399] via-[#FBBF24] to-[#FBBF24]",
      scoreClass: "text-[#FBBF24]",
      Icon: AlertTriangle,
    };
  }
  if (tier === "uncertain") {
    return {
      tier,
      tone: "amber",
      friendlyTitle: "Uncertain / Needs Review",
      badgeText: "NEEDS REVIEW",
      cardClass: "border-[#FBBF24]/40 bg-[#FBBF24]/14",
      iconWrapClass: "border border-[#FBBF24]/30 bg-[#FBBF24]/15 text-[#FBBF24]",
      titleClass: "text-[#FBBF24]",
      pillClass: "border border-[#FBBF24]/40 bg-[#FBBF24]/14 text-[#FBBF24]",
      barClass: "bg-gradient-to-r from-[#34D399] via-[#FBBF24] to-[#FBBF24]",
      scoreClass: "text-[#FBBF24]",
      Icon: AlertTriangle,
    };
  }
  if (tier === "ai") {
    return {
      tier,
      tone: "crimson",
      friendlyTitle: "Likely AI-Generated",
      badgeText: "HIGH RISK",
      cardClass: "border-[#F43F5E]/40 bg-[#F43F5E]/14",
      iconWrapClass: "border border-[#F43F5E]/30 bg-[#F43F5E]/15 text-[#F43F5E]",
      titleClass: "text-[#F43F5E]",
      pillClass: "border border-[#F43F5E]/40 bg-[#F43F5E]/14 text-[#F43F5E]",
      barClass: "bg-gradient-to-r from-[#FBBF24] to-[#F43F5E]",
      scoreClass: "text-[#F43F5E]",
      Icon: ShieldAlert,
    };
  }
  return {
    tier: "authentic",
    tone: "emerald",
    friendlyTitle: isVideo ? "Likely Authentic Video" : "Likely Authentic Photo",
    badgeText: "AUTHENTIC",
    cardClass: "border-[#34D399]/40 bg-[#34D399]/14",
    iconWrapClass: "border border-[#34D399]/30 bg-[#34D399]/15 text-[#34D399]",
    titleClass: "text-[#34D399]",
    pillClass: "border border-[#34D399]/40 bg-[#34D399]/14 text-[#34D399]",
    barClass: "bg-gradient-to-r from-[#34D399] to-[#22D3EE]",
    scoreClass: "text-[#34D399]",
    Icon: ShieldCheck,
  };
}

function getFriendlyExplanation(tier, manipulationType, isVideo) {
  const scope = (manipulationType || "").toLowerCase();

  if (tier === "uncertain") {
    return "Whole-image neural detectors showed moderate or mixed synthetic signals; manual review is recommended.";
  }

  if (tier === "partial") {
    return "The central subject looks real, while outer background regions show strong signs of AI replacement or outpainting.";
  }

  if (tier === "ai") {
    if (scope.includes("face-swap") || scope.includes("facial deepfake")) {
      return "Strong signs of facial replacement or deepfake blending were found on the subject's face.";
    }
    if (isVideo) {
      return "Our detectors found strong signs of synthetic manipulation across sampled video frames.";
    }
    return "Our detectors found strong signs that this entire image was generated or heavily altered by AI.";
  }

  return isVideo
    ? "No signs of deepfake manipulation were found across the sampled video frames."
    : "No signs of AI generation or manipulation were found across the photo.";
}

function getCheckPillProps(status) {
  if (status === "AI Detected" || status === "AI Tagged") {
    return {
      text: "AI Detected",
      cls: "border-[#F43F5E]/40 bg-[#F43F5E]/14 text-[#F43F5E]",
    };
  }
  if (status === "Suspicious" || status === "Needs Review") {
    return {
      text: "Needs Review",
      cls: "border-[#FBBF24]/40 bg-[#FBBF24]/14 text-[#FBBF24]",
    };
  }
  if (status === "Unavailable" || status === "No Camera Data") {
    return {
      text: "No Camera Data",
      cls: "border-[var(--border-active)] bg-[var(--bg-surface)] text-[var(--text-secondary)]",
    };
  }
  return {
    text: "Looks Real",
    cls: "border-[#34D399]/40 bg-[#34D399]/14 text-[#34D399]",
  };
}

function buildFallbackChecks({ verdict, manipulationType, signalBreakdown }) {
  const lower = (verdict || "").toLowerCase();
  const isPartial = lower.includes("partially");
  const isFake = !isPartial && (lower.includes("manipulated") || lower.includes("ai-generated") || lower.includes("deepfake"));
  const isFaceSwap = (manipulationType || "").toLowerCase().includes("face-swap");

  return [
    {
      id: "whole_image",
      label: "Whole-Image AI Check",
      status: isFake && !isFaceSwap ? "AI Detected" : isPartial || isFaceSwap ? "Suspicious" : "Authentic",
      summary:
        isFake && !isFaceSwap
          ? "Full-image AI detectors found strong signs that this entire photo was generated by AI."
          : isPartial || isFaceSwap
            ? "Parts of this image show signs of manipulation while other areas appear real."
            : "The overall image structure looks consistent with a genuine photograph.",
    },
    {
      id: "face",
      label: "Face & Subject Check",
      status: isFaceSwap || (isFake && !isPartial) ? "AI Detected" : "Authentic",
      summary: isFaceSwap
        ? "Strong signs of facial replacement or deepfake blending were found around the face."
        : isFake
          ? "Facial and subject details match a synthetic AI-generated scene."
          : "No facial deepfake or face-swap anomalies were found on the subject.",
    },
    {
      id: "background",
      label: "Background & Edges Check",
      status: isFake && !isFaceSwap ? "AI Detected" : isPartial ? "AI Detected" : "Authentic",
      summary:
        isFake && !isFaceSwap
          ? "Background textures appear consistent with full-frame AI generation."
          : isPartial
            ? "The background or outer edges show signs of AI generation or frame extension."
            : "The background and outer borders look natural with no signs of AI fill.",
    },
    {
      id: "provenance",
      label: "Camera Origin & Metadata",
      status: signalBreakdown?.provenance_ai_detected
        ? "AI Tagged"
        : signalBreakdown?.oem_camera_exif?.intact
          ? "Verified"
          : "Unavailable",
      summary: signalBreakdown?.provenance_ai_detected
        ? `Embedded credentials identify AI tool usage (${signalBreakdown.provenance_tool || "C2PA"}).`
        : signalBreakdown?.oem_camera_exif?.intact
          ? `Original camera details preserved (${signalBreakdown.oem_camera_exif.model || signalBreakdown.oem_camera_exif.make}).`
          : "No camera metadata found — common in AI images and social media downloads.",
    },
  ];
}

export default function VerdictCard({
  verdict,
  verdictTier,
  syntheticProbability,
  manipulationType,
  averageFakeScore,
  highestFakeScore,
  signalBreakdown,
  simpleChecks,
  forensicSummary,
  spectrumSummary,
  processingMs,
  isVideo,
  isLoading,
  onDownloadPdf,
  isExportingPdf,
}) {
  const [showExpertDetails, setShowExpertDetails] = useState(false);

  const formattedScanSeconds =
    typeof processingMs === "number" && !Number.isNaN(processingMs) && processingMs > 0
      ? `${(processingMs / 1000).toFixed(processingMs < 1000 ? 2 : 1)}s`
      : null;

  const hasResult = verdict !== null && verdict !== undefined;
  const theme = getVerdictTheme(verdictTier, verdict, isVideo, syntheticProbability);
  const VerdictIcon = theme.Icon;
  const clampedProb =
    typeof syntheticProbability === "number"
      ? Math.max(0, Math.min(100, syntheticProbability))
      : 0;

  const checksToRender =
    Array.isArray(simpleChecks) && simpleChecks.length > 0
      ? simpleChecks
      : buildFallbackChecks({ verdict, manipulationType, signalBreakdown });

  const plainExplanation = getFriendlyExplanation(theme.tier, manipulationType, isVideo);

  return (
    <section className="cyber-card rounded-2xl p-5">
      <div className="mb-4 flex items-center justify-between">
        <div className="flex items-center gap-2.5">
          <span className="mint-step-badge flex h-6 w-6 items-center justify-center rounded-full font-mono text-xs font-semibold">
            2
          </span>
          <h2 className="font-display text-sm font-semibold text-[var(--text-primary)]">
            Authenticity Verdict
          </h2>
        </div>
        <span className="font-mono text-[11px] font-medium tracking-[0.04em] text-[var(--text-secondary)]">
          {formattedScanSeconds ? `Scanned in ${formattedScanSeconds}` : "Multi-Signal Check"}
        </span>
      </div>

      {!hasResult ? (
        <div className="cyber-inset flex min-h-[132px] flex-col items-center justify-center rounded-xl px-4 py-6 text-center">
          <ScanSearch className="mb-2 h-6 w-6 text-[var(--text-muted)]" />
          <p className="text-sm font-medium text-[var(--text-primary)]">
            {isLoading ? "Checking photo authenticity..." : "Awaiting media upload"}
          </p>
          <p className="mt-1 text-xs text-[var(--text-secondary)]">
            Upload an image or short clip to inspect whether it is real or AI-generated
          </p>
        </div>
      ) : (
        <div className="space-y-4">
          {/* Crystal-Clear Friendly Verdict Banner */}
          <div
            className={`flex items-center justify-between gap-2 rounded-xl border px-4 py-3.5 ${theme.cardClass}`}
          >
            <div className="flex min-w-0 items-center gap-3">
              <div
                className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg ${theme.iconWrapClass}`}
              >
                <VerdictIcon className="h-5 w-5" />
              </div>
              <div className="min-w-0">
                <p className="text-[11px] font-medium text-[var(--text-secondary)]">
                  Scan Result
                </p>
                <p className={`font-display text-base font-semibold leading-snug ${theme.titleClass}`}>
                  {theme.friendlyTitle}
                </p>
              </div>
            </div>

            <span
              className={`shrink-0 rounded-full px-2.5 py-1 font-mono text-[11px] font-semibold ${theme.pillClass}`}
            >
              {theme.badgeText}
            </span>
          </div>

          {/* Simple AI Likelihood Score Bar + Plain-English Sentence */}
          <div className="cyber-inset rounded-xl p-4">
            <div className="mb-2 flex items-baseline justify-between">
              <span className="text-xs font-medium text-[var(--text-secondary)]">
                {isVideo ? "Peak AI Likelihood" : "AI Likelihood"}
              </span>
              <span className={`font-mono text-xl font-semibold tabular-nums ${theme.scoreClass}`}>
                {Math.round(clampedProb)}%
              </span>
            </div>

            <div className="relative h-3 w-full overflow-hidden rounded-full bg-[var(--border-subtle)]">
              <div
                className={`h-full rounded-full transition-all duration-500 ${theme.barClass}`}
                style={{ width: `${clampedProb}%` }}
              />
              <div
                title="42% review threshold"
                className="absolute top-0 bottom-0 left-[42%] w-px bg-[var(--text-primary)]/25"
              />
              <div
                title="58% AI threshold"
                className="absolute top-0 bottom-0 left-[58%] w-px bg-[var(--text-primary)]/25"
              />
            </div>

            <div className="mt-2 flex justify-between font-mono text-[10px] text-[var(--text-muted)]">
              <span>0% Real</span>
              <span>42% Review</span>
              <span>58% AI</span>
              <span>100%</span>
            </div>

            <p className="mt-3 border-t border-[var(--border-subtle)] pt-3 text-xs leading-relaxed text-[var(--text-primary)]">
              {plainExplanation}
            </p>

            {isVideo &&
              typeof averageFakeScore === "number" &&
              typeof highestFakeScore === "number" && (
                <div className="mt-3 grid grid-cols-2 gap-2 border-t border-[var(--border-subtle)] pt-3">
                  <div>
                    <p className="text-[11px] text-[var(--text-muted)]">Average Frame Risk</p>
                    <p className="mt-0.5 font-mono text-xs font-semibold tabular-nums text-[var(--text-primary)]">
                      {averageFakeScore.toFixed(1)}%
                    </p>
                  </div>
                  <div>
                    <p className="text-[11px] text-[var(--text-muted)]">Highest Frame Risk</p>
                    <p className={`mt-0.5 font-mono text-xs font-semibold tabular-nums ${theme.scoreClass}`}>
                      {highestFakeScore.toFixed(1)}%
                    </p>
                  </div>
                </div>
              )}
          </div>

          {/* 4 Simple Plain-English Check Rows */}
          <div className="cyber-inset rounded-xl p-3.5">
            <p className="mb-2.5 text-xs font-medium text-[var(--text-secondary)]">
              What We Checked
            </p>
            <div className="space-y-2.5">
              {checksToRender.map((item) => {
                const pill = getCheckPillProps(item.status);
                return (
                  <div
                    key={item.id}
                    className="border-b border-[var(--border-subtle)] pb-2.5 last:border-b-0 last:pb-0"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-medium text-[var(--text-primary)]">
                        {item.label}
                      </span>
                      <span
                        className={`shrink-0 rounded-full border px-2 py-0.5 text-[10px] font-semibold ${pill.cls}`}
                      >
                        {pill.text}
                      </span>
                    </div>
                    <p className="mt-1 text-[11px] leading-relaxed text-[var(--text-secondary)]">
                      {item.summary}
                    </p>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Prominent In-Depth PDF Forensic Report Button */}
          {typeof onDownloadPdf === "function" && (
            <ReactiveButton
              type="button"
              disabled={isLoading || isExportingPdf}
              onClick={onDownloadPdf}
              className="cyber-btn-primary flex w-full cursor-pointer items-center justify-center gap-2 rounded-xl px-4 py-2.5 text-xs font-semibold"
            >
              {isExportingPdf ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <FileDown className="h-4 w-4" />
              )}
              <span>
                {isExportingPdf
                  ? "Generating Forensic Report..."
                  : "Download In-Depth Forensic Report (PDF)"}
              </span>
            </ReactiveButton>
          )}

          {/* Collapsed Expert Technical Details Dropdown */}
          {signalBreakdown && (
            <div className="cyber-inset rounded-xl">
              <button
                type="button"
                onClick={() => setShowExpertDetails((prev) => !prev)}
                aria-expanded={showExpertDetails}
                className="flex w-full cursor-pointer items-center justify-between px-3.5 py-2.5 text-left text-xs font-medium text-[var(--text-secondary)] transition-colors hover:text-[var(--text-primary)]"
              >
                <span>View Technical Details (For Experts)</span>
                <ChevronDown
                  className={`h-4 w-4 transition-transform duration-200 ${
                    showExpertDetails ? "rotate-180" : ""
                  }`}
                />
              </button>

              {showExpertDetails && (
                <div className="border-t border-[var(--border-subtle)] px-3.5 pb-3.5 pt-2.5 text-xs">
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-1.5">
                      <span className="text-[var(--text-secondary)]">Technical Verdict</span>
                      <span className={`font-mono text-[11px] font-semibold ${theme.scoreClass}`}>
                        {verdict} ({clampedProb.toFixed(2)}%)
                      </span>
                    </div>
                    <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-1.5">
                      <span className="text-[var(--text-secondary)]">Manipulation Scope</span>
                      <span className="truncate font-mono text-[11px] text-[var(--text-primary)]">
                        {signalBreakdown.manipulation_type || manipulationType || "None Detected"}
                      </span>
                    </div>
                    <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-1.5">
                      <span className="text-[var(--text-secondary)]">Full-Image AI Detector</span>
                      <span className="font-mono text-[11px] tabular-nums text-[var(--text-primary)]">
                        {Number(signalBreakdown.ai_detector_score ?? 0).toFixed(2)}%
                        {signalBreakdown.raw_model_scores?.full_image_ai !== undefined
                          ? ` (raw ${Number(signalBreakdown.raw_model_scores.full_image_ai).toFixed(1)}%)`
                          : ""}
                      </span>
                    </div>
                    <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-1.5">
                      <span className="text-[var(--text-secondary)]">Deepfake Model (SigLIP)</span>
                      <span className="font-mono text-[11px] tabular-nums text-[var(--text-primary)]">
                        {Number(signalBreakdown.siglip_score ?? 0).toFixed(2)}%
                        {signalBreakdown.raw_model_scores?.deepfake_siglip !== undefined
                          ? ` (raw ${Number(signalBreakdown.raw_model_scores.deepfake_siglip).toFixed(1)}%)`
                          : ""}
                      </span>
                    </div>
                    <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-1.5">
                      <span className="text-[var(--text-secondary)]">AI-vs-Deepfake-vs-Real (ViT)</span>
                      <span className="font-mono text-[11px] tabular-nums text-[var(--text-primary)]">
                        {Number(signalBreakdown.vit_ai_score ?? 0).toFixed(2)}%
                      </span>
                    </div>
                    {typeof signalBreakdown.raiw_source_score === "number" && (
                      <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-1.5">
                        <span className="text-[var(--text-secondary)]">RAIW Source</span>
                        <span className="font-mono text-[11px] tabular-nums text-[var(--text-primary)]">
                          {Number(signalBreakdown.raiw_source_score).toFixed(2)}% (
                          {signalBreakdown.raiw_status || (signalBreakdown.raiw_detected ? "AI" : "Inconclusive / Unknown")})
                        </span>
                      </div>
                    )}
                    <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-1.5">
                      <span className="text-[var(--text-secondary)]">Logic Version / Env</span>
                      <span className="font-mono text-[11px] text-[var(--text-primary)]">
                        v{signalBreakdown.logic_version || signalBreakdown.technical_details?.logic_version || "3.3.0"} (
                        {signalBreakdown.backend_env || signalBreakdown.technical_details?.backend_env || "local"})
                      </span>
                    </div>
                    {signalBreakdown.technical_details?.primary_model && (
                      <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-1.5">
                        <span className="text-[var(--text-secondary)]">Primary Detector</span>
                        <span className="truncate font-mono text-[11px] text-[var(--text-primary)]">
                          {signalBreakdown.technical_details.primary_model}
                          {signalBreakdown.technical_details.fallback_active ? " (Fallback)" : ""}
                        </span>
                      </div>
                    )}
                    {signalBreakdown.technical_details?.stage_exited && (
                      <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-1.5">
                        <span className="text-[var(--text-secondary)]">Waterfall Stage Exited</span>
                        <span className="font-mono text-[11px] text-[var(--text-primary)]">
                          {signalBreakdown.technical_details.stage_exited}
                        </span>
                      </div>
                    )}
                    {(signalBreakdown.technical_details?.p_face_v2 ?? signalBreakdown.technical_details?.p_c_face ?? signalBreakdown.technical_details?.model_c_face_crop) !== undefined && (
                      <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-1.5">
                        <span className="text-[var(--text-secondary)]">Dual-Face Specialist (v2 / v1)</span>
                        <span className="truncate font-mono text-[11px] text-[var(--text-primary)]">
                          {typeof signalBreakdown.technical_details.p_face_v2 === "number"
                            ? `${(Number(signalBreakdown.technical_details.p_face_v2) * 100).toFixed(1)}% / ${(Number(signalBreakdown.technical_details.p_face_v1 ?? 0) * 100).toFixed(1)}%`
                            : String(signalBreakdown.technical_details.p_face_v2 ?? signalBreakdown.technical_details.p_c_face ?? signalBreakdown.technical_details.model_c_face_crop)}
                        </span>
                      </div>
                    )}
                    {signalBreakdown.technical_details?.face_detector_used && (
                      <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-1.5">
                        <span className="text-[var(--text-secondary)]">Face Detector / Area</span>
                        <span className="font-mono text-[11px] tabular-nums text-[var(--text-primary)]">
                          {signalBreakdown.technical_details.face_detector_used} (
                          {(Number(signalBreakdown.technical_details.face_area_ratio ?? 0) * 100).toFixed(1)}%)
                        </span>
                      </div>
                    )}
                    {typeof signalBreakdown.technical_details?.bg_ai_score === "number" && (
                      <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-1.5">
                        <span className="text-[var(--text-secondary)]">Stage 2 Textured BG AI</span>
                        <span className="font-mono text-[11px] tabular-nums text-[var(--text-primary)]">
                          {(Number(signalBreakdown.technical_details.bg_ai_score) * 100).toFixed(1)}% (ELA{" "}
                          {Number(signalBreakdown.technical_details.bg_ela_delta ?? 0).toFixed(2)})
                        </span>
                      </div>
                    )}
                    {typeof (signalBreakdown.technical_details?.face_min_px ?? signalBreakdown.face_min_px) === "number" && (
                      <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-1.5">
                        <span className="text-[var(--text-secondary)]">Face Resolution / Weight</span>
                        <span className="font-mono text-[11px] tabular-nums text-[var(--text-primary)]">
                          {Number(signalBreakdown.technical_details?.face_min_px ?? signalBreakdown.face_min_px)}px (
                          {(Number(signalBreakdown.technical_details?.face_area_ratio ?? signalBreakdown.face_area_ratio ?? 0) * 100).toFixed(1)}% area, wt{" "}
                          {Number(signalBreakdown.technical_details?.face_weight ?? 1).toFixed(2)})
                        </span>
                      </div>
                    )}
                    {Array.isArray(signalBreakdown.technical_details?.ignored_low_texture_strips) &&
                      signalBreakdown.technical_details.ignored_low_texture_strips.length > 0 && (
                      <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-1.5">
                        <span className="text-[var(--text-secondary)]">Filtered Smooth Strips</span>
                        <span className="truncate font-mono text-[11px] text-[var(--text-primary)]">
                          {signalBreakdown.technical_details.ignored_low_texture_strips.join(", ")}
                        </span>
                      </div>
                    )}
                    {typeof signalBreakdown.technical_details?.border_ela_delta === "number" && (
                      <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-1.5">
                        <span className="text-[var(--text-secondary)]">Border ELA Delta</span>
                        <span className="font-mono text-[11px] tabular-nums text-[var(--text-primary)]">
                          {Number(signalBreakdown.technical_details.border_ela_delta).toFixed(2)}
                        </span>
                      </div>
                    )}
                    <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-1.5">
                      <span className="text-[var(--text-secondary)]">EXIF Status</span>
                      <span className="font-mono text-[11px] text-[var(--text-primary)]">
                        {signalBreakdown.exif_status || (signalBreakdown.oem_camera_exif?.intact ? "Intact OEM EXIF" : "Missing / Stripped")}
                      </span>
                    </div>
                    {typeof signalBreakdown.face_synthetic_score === "number" && (
                      <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-1.5">
                        <span className="text-[var(--text-secondary)]">Face Region Score</span>
                        <span className="font-mono text-[11px] tabular-nums text-[var(--text-primary)]">
                          {Number(signalBreakdown.face_synthetic_score).toFixed(2)}%
                        </span>
                      </div>
                    )}
                    {typeof signalBreakdown.background_synthetic_score === "number" && (
                      <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-1.5">
                        <span className="text-[var(--text-secondary)]">Background Region Score</span>
                        <span className="font-mono text-[11px] tabular-nums text-[var(--text-primary)]">
                          {Number(signalBreakdown.background_synthetic_score).toFixed(2)}%
                        </span>
                      </div>
                    )}
                    {typeof signalBreakdown.boundary_ela_ratio === "number" && (
                      <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-1.5">
                        <span className="text-[var(--text-secondary)]">Boundary ELA Ratio</span>
                        <span className="font-mono text-[11px] tabular-nums text-[var(--text-primary)]">
                          {Number(signalBreakdown.boundary_ela_ratio).toFixed(3)}
                        </span>
                      </div>
                    )}
                    {typeof signalBreakdown.fft_high_low_ratio === "number" && (
                      <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-1.5">
                        <span className="text-[var(--text-secondary)]">2D FFT Ratio</span>
                        <span className="font-mono text-[11px] tabular-nums text-[var(--text-primary)]">
                          {Number(signalBreakdown.fft_high_low_ratio).toFixed(3)}
                          {spectrumSummary?.mean_magnitude
                            ? ` (mean ${spectrumSummary.mean_magnitude})`
                            : ""}
                        </span>
                      </div>
                    )}
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[var(--text-secondary)]">C2PA / AI Provenance</span>
                      <span className="truncate font-mono text-[11px] text-[var(--text-primary)]">
                        {signalBreakdown.provenance_status || "No Manifest / Stripped"}
                      </span>
                    </div>
                  </div>

                  <LocalizationSummaryPanel
                    forensicSummary={forensicSummary}
                    verdict={verdict}
                  />
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
