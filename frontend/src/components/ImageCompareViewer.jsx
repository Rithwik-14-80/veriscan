import { useState } from "react";
import { Eye, Layers, MoveHorizontal } from "lucide-react";

const VIEW_MODES = [
  { id: "split", label: "Split Slider" },
  { id: "original", label: "Original" },
  { id: "heatmap", label: "ELA Heatmap" },
];

export default function ImageCompareViewer({
  originalUrl,
  heatmapUrl,
  frameLabel,
  isLoading,
}) {
  const [viewMode, setViewMode] = useState("split");
  const [sliderPos, setSliderPos] = useState(50);

  const hasImages = Boolean(originalUrl);

  return (
    <section className="cyber-card flex h-full flex-col rounded-2xl p-5">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <span className="mint-step-badge flex h-6 w-6 items-center justify-center rounded-full font-mono text-xs font-semibold">
            3
          </span>
          <div>
            <h2 className="font-display text-sm font-semibold text-[var(--text-primary)]">
              Forensic Image Viewer
            </h2>
          </div>
        </div>

        <div className="cyber-inset inline-flex rounded-xl p-1">
          {VIEW_MODES.map((mode) => {
            const active = viewMode === mode.id;
            return (
              <button
                key={mode.id}
                type="button"
                disabled={!hasImages}
                onClick={() => setViewMode(mode.id)}
                className={`cursor-pointer rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors duration-200 ${
                  active
                    ? "bg-[var(--accent-primary)] text-[var(--bg-base)]"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)] disabled:cursor-not-allowed disabled:opacity-40"
                }`}
              >
                {mode.label}
              </button>
            );
          })}
        </div>
      </div>

      <div className="cyber-inset relative flex min-h-[340px] flex-1 items-center justify-center overflow-hidden rounded-xl">
        {!hasImages ? (
          <div className="flex flex-col items-center px-6 py-12 text-center">
            <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-secondary)]">
              <Layers className="h-6 w-6" />
            </div>
            <p className="text-sm font-medium text-[var(--text-primary)]">
              Original vs. Error Level Analysis Overlay
            </p>
            <p className="mt-1 max-w-sm text-xs text-[var(--text-secondary)]">
              Once analyzed, use the interactive split slider or mode toggle to
              inspect suspicious compression and manipulation regions.
            </p>
          </div>
        ) : (
          <div className="relative flex h-full w-full items-center justify-center p-3">
            <div className="relative inline-block max-h-[430px] overflow-hidden rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-base)]">
              {/* Base layer: Original photo */}
              <img
                src={originalUrl}
                alt="Original uploaded image"
                className="block max-h-[430px] w-auto max-w-full select-none object-contain"
              />

              {/* Overlay layer: ELA Heatmap */}
              {heatmapUrl && viewMode !== "original" && (
                <img
                  src={heatmapUrl}
                  alt="Error Level Analysis heatmap overlay"
                  style={
                    viewMode === "split"
                      ? { clipPath: `inset(0 0 0 ${sliderPos}%)` }
                      : undefined
                  }
                  className="pointer-events-none absolute inset-0 h-full w-full select-none object-contain"
                />
              )}

              {/* Split divider line and handle */}
              {heatmapUrl && viewMode === "split" && (
                <div
                  style={{ left: `${sliderPos}%` }}
                  className="pointer-events-none absolute inset-y-0 w-0.5 -translate-x-1/2 bg-[var(--accent-primary)] shadow-[0_0_10px_rgba(52,211,153,0.55)]"
                >
                  <div className="absolute top-1/2 left-1/2 flex h-8 w-8 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-[var(--accent-primary)] bg-[var(--bg-surface)]/95 text-[var(--accent-primary)] shadow-lg">
                    <MoveHorizontal className="h-4 w-4" />
                  </div>
                </div>
              )}

              {/* Interactive invisible range overlay for direct dragging on the image */}
              {heatmapUrl && viewMode === "split" && (
                <input
                  type="range"
                  min={0}
                  max={100}
                  value={sliderPos}
                  aria-label="Compare original photo and ELA heatmap overlay"
                  onChange={(e) => setSliderPos(Number(e.target.value))}
                  className="absolute inset-0 h-full w-full cursor-ew-resize opacity-0"
                />
              )}

              {/* Corner tags */}
              {(viewMode === "split" || viewMode === "original") && (
                <span className="pointer-events-none absolute top-2.5 left-2.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-surface)]/90 px-2 py-0.5 font-mono text-[10px] font-medium tracking-wider text-[var(--text-primary)] backdrop-blur-sm">
                  ORIGINAL
                </span>
              )}
              {heatmapUrl &&
                (viewMode === "split" || viewMode === "heatmap") && (
                  <span className="pointer-events-none absolute top-2.5 right-2.5 rounded-md border border-[var(--accent-primary)]/40 bg-[var(--bg-surface)]/90 px-2 py-0.5 font-mono text-[10px] font-medium tracking-wider text-[var(--accent-primary)] backdrop-blur-sm">
                    ELA HEATMAP
                  </span>
                )}
            </div>

            {isLoading && (
              <div className="absolute inset-0 flex items-center justify-center bg-[var(--bg-base)]/70 backdrop-blur-[2px]">
                <span className="rounded-lg border border-[var(--border-active)] bg-[var(--bg-surface)] px-3.5 py-2 font-mono text-xs text-[var(--accent-primary)]">
                  Updating heatmap overlay...
                </span>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Explicit accessible slider control bar */}
      <div className="cyber-inset mt-3 flex flex-wrap items-center justify-between gap-3 rounded-xl px-3.5 py-2.5">
        <div className="flex items-center gap-2 text-xs text-[var(--text-secondary)]">
          <Eye className="h-3.5 w-3.5 text-[var(--accent-primary)]" />
          <span>
            {frameLabel
              ? frameLabel
              : viewMode === "split"
                ? "Drag slider to reveal ELA heatmap"
                : viewMode === "heatmap"
                  ? "Viewing Error Level Analysis overlay"
                  : "Viewing unmodified source image"}
          </span>
        </div>

        {hasImages && heatmapUrl && viewMode === "split" && (
          <div className="flex items-center gap-2.5">
            <input
              type="range"
              min={0}
              max={100}
              value={sliderPos}
              aria-label="Heatmap split percentage"
              onChange={(e) => setSliderPos(Number(e.target.value))}
              className="h-1.5 w-28 cursor-pointer accent-[var(--accent-primary)]"
            />
            <span className="w-10 text-right font-mono text-xs text-[var(--accent-primary)]">
              {sliderPos}%
            </span>
          </div>
        )}
      </div>
    </section>
  );
}
