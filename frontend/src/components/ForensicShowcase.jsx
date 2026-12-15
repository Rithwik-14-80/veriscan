import { useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  FileCheck2,
  Film,
  Layers,
  ShieldAlert,
  Video,
} from "lucide-react";
import TiltCard3D from "./TiltCard3D.jsx";
import { THEME_COLORS } from "../theme/colors.js";

function buildSmoothSpectrumPaths(values) {
  const width = 260;
  const height = 46;
  const padTop = 5;
  const padBottom = 4;
  const usableH = height - padTop - padBottom;
  const stepX = width / (values.length - 1);

  const coords = values.map((val, i) => ({
    x: Number((i * stepX).toFixed(2)),
    y: Number((height - padBottom - (val / 100) * usableH).toFixed(2)),
  }));

  let linePath = `M ${coords[0].x} ${coords[0].y}`;
  for (let i = 0; i < coords.length - 1; i += 1) {
    const p0 = coords[i];
    const p1 = coords[i + 1];
    const cpOffset = (p1.x - p0.x) * 0.45;
    const cp1x = Number((p0.x + cpOffset).toFixed(2));
    const cp2x = Number((p1.x - cpOffset).toFixed(2));
    linePath += ` C ${cp1x} ${p0.y}, ${cp2x} ${p1.y}, ${p1.x} ${p1.y}`;
  }

  const areaPath = `${linePath} L ${width} ${height} L 0 ${height} Z`;
  return { linePath, areaPath };
}

const SAMPLE_MODES = [
  {
    id: "authentic",
    label: "Authentic Photo",
    mediaKind: "image",
    frameBadge: "IMAGE · JPG",
    image: "/samples/authentic.png",
    verdict: "Authentic",
    badgeText: "Verified",
    tone: "emerald",
    primaryMetricLabel: "Face Region",
    primaryScore: 4.2,
    secondaryMetricLabel: "Background Region",
    secondaryScore: 6.1,
    provenanceTag: "C2PA: Camera EXIF Verified",
    detail: "Consistent camera EXIF provenance with natural optical grain across face and scene.",
    fftCurves: buildSmoothSpectrumPaths([88, 72, 58, 46, 36, 28, 22, 17, 14, 11]),
    elaOverlay: "radial-gradient(circle at 50% 42%, rgba(52, 211, 153, 0.14), rgba(52, 211, 153, 0.04) 68%)",
  },
  {
    id: "partial",
    label: "AI Background Edit",
    mediaKind: "image",
    frameBadge: "IMAGE · JPG",
    image: "/samples/partial-edit.png",
    verdict: "Partial Edit",
    badgeText: "Composite",
    tone: "amber",
    primaryMetricLabel: "Face Region",
    primaryScore: 8.8,
    secondaryMetricLabel: "Background Region",
    secondaryScore: 68.4,
    provenanceTag: null,
    detail: "Real face, synthetic background replacement identified in perimeter regions.",
    fftCurves: buildSmoothSpectrumPaths([90, 76, 63, 52, 48, 44, 51, 43, 39, 36]),
    elaOverlay: "radial-gradient(circle at 50% 42%, rgba(52, 211, 153, 0.05) 34%, rgba(251, 191, 36, 0.44) 72%, rgba(244, 63, 94, 0.5) 100%)",
  },
  {
    id: "full_ai",
    label: "Full AI Deepfake",
    mediaKind: "image",
    frameBadge: "IMAGE · PNG",
    image: "/samples/full-deepfake.png",
    verdict: "AI-Generated",
    badgeText: "Synthetic",
    tone: "crimson",
    primaryMetricLabel: "Face Region",
    primaryScore: 94.6,
    secondaryMetricLabel: "Background Region",
    secondaryScore: 91.2,
    provenanceTag: null,
    detail: "Full-frame diffusion artifacts across facial skin texture and studio backdrop.",
    fftCurves: buildSmoothSpectrumPaths([94, 82, 72, 65, 62, 69, 60, 68, 57, 54]),
    elaOverlay: "radial-gradient(circle at 50% 42%, rgba(244, 63, 94, 0.52), rgba(251, 191, 36, 0.34) 62%, rgba(34, 211, 238, 0.28) 100%)",
  },
  {
    id: "video",
    label: "Video Clip",
    mediaKind: "video",
    frameBadge: "VIDEO · 00:04.2 / 00:12.0 · 24 FPS",
    image: "/samples/video-frame.png",
    verdict: "Manipulated Video",
    badgeText: "Temporal",
    tone: "crimson",
    primaryMetricLabel: "Face Region",
    primaryScore: 89.4,
    secondaryMetricLabel: "Temporal Flicker",
    secondaryScore: 76.0,
    provenanceTag: null,
    detail: "12 frames sampled · Peak anomaly at 00:04.2",
    fftCurves: buildSmoothSpectrumPaths([92, 78, 70, 63, 74, 58, 72, 55, 66, 51]),
    elaOverlay: "radial-gradient(circle at 50% 40%, rgba(244, 63, 94, 0.56) 28%, rgba(251, 191, 36, 0.32) 66%, rgba(34, 211, 238, 0.2) 100%)",
    temporalFrames: [
      { time: "00:01.0", score: 28.4, peak: false },
      { time: "00:04.2", score: 89.4, peak: true },
      { time: "00:07.8", score: 71.2, peak: false },
      { time: "00:10.5", score: 54.0, peak: false },
    ],
  },
];

const TONE_MAP = {
  emerald: {
    pill: "border-[#34D399]/35 bg-[#34D399]/14 text-[#34D399]",
    bar: "from-[#34D399] to-[#22D3EE]",
    text: "text-[#34D399]",
    Icon: CheckCircle2,
  },
  amber: {
    pill: "border-[#FBBF24]/35 bg-[#FBBF24]/14 text-[#FBBF24]",
    bar: "from-[#34D399] via-[#FBBF24] to-[#FBBF24]",
    text: "text-[#FBBF24]",
    Icon: AlertTriangle,
  },
  crimson: {
    pill: "border-[#F43F5E]/35 bg-[#F43F5E]/14 text-[#F43F5E]",
    bar: "from-[#FBBF24] to-[#F43F5E]",
    text: "text-[#F43F5E]",
    Icon: ShieldAlert,
  },
};

const FEATURE_TILES = [
  {
    title: "Image & Video Forensics",
    desc: "Frame-by-frame temporal analysis for up to 15s clips alongside spatial face and background separation.",
    Icon: Video,
  },
  {
    title: "ELA Heatmaps & 2D FFT",
    desc: "Compression variance mapping and frequency-domain spectral analysis to expose diffusion and edit seams.",
    Icon: Layers,
  },
  {
    title: "C2PA Provenance & PDF Reports",
    desc: "Raw-byte Content Credentials inspection and audit-ready PDF reports exported in one click.",
    Icon: FileCheck2,
  },
];

export default function ForensicShowcase() {
  const [selectedId, setSelectedId] = useState("partial");
  const activeMode = SAMPLE_MODES.find((m) => m.id === selectedId) || SAMPLE_MODES[0];
  const tone = TONE_MAP[activeMode.tone];
  const VerdictIcon = tone.Icon;

  return (
    <div className="space-y-4">
      <TiltCard3D
        maxTilt={3}
        className="cyber-glass-card rounded-2xl p-5 sm:p-6"
      >
        <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
          {/* Card 1: Multi-Modal Media Input */}
          <div className="flex flex-col">
            <div className="mb-3.5 flex items-center justify-between gap-2">
              <div className="flex items-center gap-2.5">
                <span className="mint-step-badge flex h-6 w-6 items-center justify-center rounded-full font-mono text-xs font-semibold">
                  1
                </span>
                <h2 className="font-display text-sm font-semibold text-[var(--text-primary)]">
                  Media Input Preview
                </h2>
              </div>
              <span className="text-[11px] font-medium tracking-[0.04em] text-[var(--text-secondary)]">
                Interactive Samples
              </span>
            </div>

            <div className="cyber-inset relative aspect-[16/10] w-full overflow-hidden rounded-xl">
              <img
                src={activeMode.image}
                alt={activeMode.label}
                className="h-full w-full scale-[1.09] object-cover object-[50%_22%] transition-transform duration-300"
              />

              {/* Subtle 1px face detection corner reticle */}
              <div
                aria-hidden="true"
                className="pointer-events-none absolute top-[14%] left-[37%] h-[46%] w-[26%]"
              >
                <span className="absolute top-0 left-0 h-3 w-3 border-t border-l border-[#34D399]/80" />
                <span className="absolute top-0 right-0 h-3 w-3 border-t border-r border-[#34D399]/80" />
                <span className="absolute bottom-0 left-0 h-3 w-3 border-b border-l border-[#34D399]/80" />
                <span className="absolute right-0 bottom-0 h-3 w-3 border-r border-b border-[#34D399]/80" />
              </div>

              {/* Ultra-thin 1px scanning hairline */}
              <motion.div
                aria-hidden="true"
                animate={{ y: ["4%", "92%", "4%"] }}
                transition={{ duration: 4.8, repeat: Infinity, ease: "easeInOut" }}
                className="pointer-events-none absolute inset-x-0 top-0 h-px bg-gradient-to-r from-transparent via-[#34D399]/75 to-transparent"
              />

              {/* Minimal top-left translucent media badge */}
              <div className="absolute top-2.5 left-2.5 inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[#070B09]/80 px-2.5 py-1 text-[11px] font-medium text-[var(--text-primary)] backdrop-blur-sm">
                <span className="h-1.5 w-1.5 rounded-full bg-[#34D399]" />
                <span className="font-mono tabular-nums tracking-[0.02em]">
                  {activeMode.frameBadge}
                </span>
              </div>

              {/* Subtle bottom video timeline bar when Video Clip is selected */}
              {activeMode.mediaKind === "video" && (
                <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-[#070B09]/95 via-[#070B09]/65 to-transparent px-3 pt-4 pb-2.5">
                  <div className="relative h-1.5 w-full overflow-hidden rounded-full bg-white/15">
                    <div className="h-full w-[35%] rounded-full bg-[#34D399]" />
                    <span
                      title="Peak anomaly frame at 00:04.2"
                      className="absolute top-0 bottom-0 left-[35%] w-1 -translate-x-1/2 rounded-full bg-[#F43F5E]"
                    />
                  </div>
                </div>
              )}
            </div>

            {/* Balanced 2x2 sample mode selector */}
            <div className="mt-3 grid grid-cols-2 gap-2">
              {SAMPLE_MODES.map((mode) => {
                const isSelected = mode.id === activeMode.id;
                return (
                  <button
                    key={mode.id}
                    type="button"
                    onClick={() => setSelectedId(mode.id)}
                    aria-pressed={isSelected}
                    className={`flex h-10 cursor-pointer items-center justify-center rounded-xl border px-3 text-xs font-medium transition-all duration-150 ${
                      isSelected
                        ? "border-[var(--accent-primary)] bg-[var(--accent-primary-muted)] text-[var(--text-primary)]"
                        : "border-[var(--border-subtle)] bg-[var(--bg-base)] text-[var(--text-secondary)] hover:border-[var(--border-active)] hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)]"
                    }`}
                  >
                    {mode.label}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Card 2: Forensic Verdict Panel */}
          <div className="flex flex-col">
            <div className="mb-3.5 flex items-center justify-between gap-2">
              <div className="flex items-center gap-2.5">
                <span className="mint-step-badge flex h-6 w-6 items-center justify-center rounded-full font-mono text-xs font-semibold">
                  2
                </span>
                <h2 className="font-display text-sm font-semibold text-[var(--text-primary)]">
                  Forensic Verdict
                </h2>
              </div>
              <span className="text-[11px] font-medium tracking-[0.04em] text-[var(--text-secondary)]">
                ELA &amp; 2D FFT
              </span>
            </div>

            <AnimatePresence mode="wait">
              <motion.div
                key={activeMode.id}
                initial={{ opacity: 0, y: 6 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -6 }}
                transition={{ duration: 0.2 }}
                className="cyber-inset flex flex-1 flex-col justify-between gap-3.5 rounded-xl p-4"
              >
                {/* ELA Thumbnail + Unclipped Verdict Summary */}
                <div className="space-y-2.5">
                  <div className="flex items-center gap-3">
                    <div className="relative h-14 w-22 shrink-0 overflow-hidden rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
                      <img
                        src={activeMode.image}
                        alt={`${activeMode.label} ELA preview`}
                        className="h-full w-full scale-[1.12] object-cover object-[50%_22%] brightness-75 contrast-125"
                      />
                      <div
                        aria-hidden="true"
                        style={{ background: activeMode.elaOverlay }}
                        className="pointer-events-none absolute inset-0"
                      />
                      <span className="absolute right-1 bottom-1 rounded border border-[var(--border-subtle)] bg-[#070B09]/85 px-1.5 py-0.5 font-mono text-[9px] font-medium text-[var(--text-primary)]">
                        ELA
                      </span>
                    </div>

                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center justify-between gap-1.5">
                        <div className="flex items-center gap-1.5">
                          <VerdictIcon className={`h-4 w-4 shrink-0 ${tone.text}`} />
                          <span className={`font-display text-sm font-semibold ${tone.text}`}>
                            {activeMode.verdict}
                          </span>
                        </div>
                        <span
                          className={`rounded-full border px-2 py-0.5 text-[11px] font-medium ${tone.pill}`}
                        >
                          {activeMode.badgeText}
                        </span>
                      </div>
                      {activeMode.provenanceTag && (
                        <p className="mt-1 font-mono text-[11px] text-[var(--accent-primary)]">
                          {activeMode.provenanceTag}
                        </p>
                      )}
                    </div>
                  </div>

                  <p className="text-xs leading-snug text-[var(--text-secondary)]">
                    {activeMode.detail}
                  </p>
                </div>

                {/* Spatial / Temporal Probability Bars */}
                <div className="space-y-2.5 border-t border-[var(--border-subtle)] pt-3">
                  <div>
                    <div className="mb-1 flex justify-between text-xs">
                      <span className="text-[var(--text-secondary)]">
                        {activeMode.primaryMetricLabel}
                      </span>
                      <span className="font-mono font-medium tabular-nums text-[var(--text-primary)]">
                        {activeMode.primaryScore.toFixed(1)}%
                      </span>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--border-subtle)]">
                      <motion.div
                        initial={{ width: 0 }}
                        animate={{ width: `${activeMode.primaryScore}%` }}
                        transition={{ duration: 0.4, ease: "easeOut" }}
                        className={`h-full rounded-full bg-gradient-to-r ${tone.bar}`}
                      />
                    </div>
                  </div>

                  <div>
                    <div className="mb-1 flex justify-between text-xs">
                      <span className="text-[var(--text-secondary)]">
                        {activeMode.secondaryMetricLabel}
                      </span>
                      <span className="font-mono font-medium tabular-nums text-[var(--text-primary)]">
                        {activeMode.secondaryScore.toFixed(1)}%
                      </span>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--border-subtle)]">
                      <motion.div
                        initial={{ width: 0 }}
                        animate={{ width: `${activeMode.secondaryScore}%` }}
                        transition={{ duration: 0.4, ease: "easeOut", delay: 0.05 }}
                        className={`h-full rounded-full bg-gradient-to-r ${tone.bar}`}
                      />
                    </div>
                  </div>
                </div>

                {/* Mini 4-Frame Temporal Strip Indicator (Video Clip mode only) */}
                {activeMode.temporalFrames && (
                  <div className="border-t border-[var(--border-subtle)] pt-2.5">
                    <div className="mb-1.5 flex items-center justify-between text-[11px] font-medium text-[var(--text-secondary)]">
                      <span className="inline-flex items-center gap-1.5">
                        <Film className="h-3.5 w-3.5 text-[var(--accent-primary)]" />
                        <span>Sampled Frame Anomalies</span>
                      </span>
                      <span className="font-mono text-[11px] tabular-nums text-[var(--text-muted)]">
                        12 frames
                      </span>
                    </div>
                    <div className="grid grid-cols-4 gap-1.5">
                      {activeMode.temporalFrames.map((tf) => (
                        <div
                          key={tf.time}
                          className={`rounded-lg border px-2 py-1 text-center ${
                            tf.peak
                              ? "border-[#F43F5E]/40 bg-[#F43F5E]/14"
                              : "border-[var(--border-subtle)] bg-[var(--bg-surface)]"
                          }`}
                        >
                          <p className="font-mono text-[10px] tabular-nums text-[var(--text-secondary)]">
                            {tf.time}
                          </p>
                          <p
                            className={`font-mono text-[11px] font-semibold tabular-nums ${
                              tf.score >= 60 ? "text-[#F43F5E]" : "text-[#34D399]"
                            }`}
                          >
                            {tf.score.toFixed(1)}%
                          </p>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* Smooth Morphing SVG 2D FFT Spectrum Graph */}
                <div className="border-t border-[var(--border-subtle)] pt-3">
                  <div className="mb-1.5 flex items-center justify-between text-[11px] font-medium text-[var(--text-secondary)]">
                    <span className="inline-flex items-center gap-1.5">
                      <Activity className="h-3.5 w-3.5 text-[#22D3EE]" />
                      <span>2D FFT Spectrum</span>
                    </span>
                    <span className="font-mono text-[11px] text-[var(--text-muted)]">
                      DC → Nyquist
                    </span>
                  </div>
                  <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2">
                    <svg
                      viewBox="0 0 260 46"
                      className="h-11 w-full overflow-visible"
                      preserveAspectRatio="none"
                      aria-label="2D FFT spectral magnitude curve"
                    >
                      <defs>
                        <linearGradient id="showcaseFftFill" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="0%" stopColor={THEME_COLORS.accentSecondary} stopOpacity="0.3" />
                          <stop offset="100%" stopColor={THEME_COLORS.accentSecondary} stopOpacity="0.0" />
                        </linearGradient>
                      </defs>
                      <line
                        x1="0"
                        y1="16"
                        x2="260"
                        y2="16"
                        stroke="rgba(28, 42, 36, 0.9)"
                        strokeWidth="1"
                        strokeDasharray="3 3"
                      />
                      <line
                        x1="0"
                        y1="32"
                        x2="260"
                        y2="32"
                        stroke="rgba(28, 42, 36, 0.9)"
                        strokeWidth="1"
                        strokeDasharray="3 3"
                      />
                      <motion.path
                        initial={false}
                        animate={{ d: activeMode.fftCurves.areaPath }}
                        transition={{ duration: 0.45, ease: "easeInOut" }}
                        fill="url(#showcaseFftFill)"
                      />
                      <motion.path
                        initial={false}
                        animate={{ d: activeMode.fftCurves.linePath }}
                        transition={{ duration: 0.45, ease: "easeInOut" }}
                        fill="none"
                        stroke={THEME_COLORS.accentSecondary}
                        strokeWidth="1.5"
                        strokeLinecap="round"
                      />
                    </svg>
                  </div>
                </div>
              </motion.div>
            </AnimatePresence>
          </div>
        </div>
      </TiltCard3D>

      {/* 3 Compact Feature Cards */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        {FEATURE_TILES.map((tile) => {
          const TileIcon = tile.Icon;
          return (
            <TiltCard3D
              key={tile.title}
              maxTilt={4}
              className="cyber-card h-full rounded-xl p-4"
            >
              <div className="mb-2.5 flex h-8 w-8 items-center justify-center rounded-lg border border-[var(--accent-primary)]/30 bg-[var(--accent-primary-muted)] text-[var(--accent-primary)]">
                <TileIcon className="h-4 w-4" />
              </div>
              <h3 className="font-display text-[13px] font-semibold text-[var(--text-primary)]">
                {tile.title}
              </h3>
              <p className="mt-1.5 text-xs leading-relaxed text-[var(--text-secondary)]">
                {tile.desc}
              </p>
            </TiltCard3D>
          );
        })}
      </div>
    </div>
  );
}
