import { Film } from "lucide-react";

export default function TemporalAnalysisStrip({
  frames,
  selectedIndex,
  onSelectFrame,
}) {
  if (!frames || frames.length === 0) return null;

  return (
    <section className="cyber-card rounded-2xl p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Film className="h-4 w-4 text-[var(--accent-primary)]" />
          <h3 className="font-display text-xs font-semibold tracking-[0.02em] text-[var(--text-primary)]">
            Temporal Analysis
          </h3>
        </div>
        <span className="text-[11px] font-medium text-[var(--text-secondary)]">
          <span className="font-mono tabular-nums">{frames.length}</span> extracted{" "}
          {frames.length === 1 ? "frame" : "frames"} — click any frame to inspect heatmap
        </span>
      </div>

      <div className="flex gap-2.5 overflow-x-auto pb-1.5">
        {frames.map((frame, idx) => {
          const isSelected = idx === selectedIndex;
          const isDanger = frame.score >= 70;
          const isWarn = frame.score >= 40 && frame.score < 70;
          return (
            <button
              key={`${frame.frame_index}-${idx}`}
              type="button"
              onClick={() => onSelectFrame(idx)}
              aria-pressed={isSelected}
              className={`group relative w-28 shrink-0 cursor-pointer overflow-hidden rounded-xl border text-left transition-all duration-150 ${
                isSelected
                  ? "border-[var(--accent-primary)] bg-[var(--accent-primary-muted)] ring-1 ring-[var(--accent-primary)]/50"
                  : "border-[var(--border-subtle)] bg-[var(--bg-base)] hover:border-[var(--border-active)] hover:bg-[var(--bg-surface-hover)]"
              }`}
            >
              <div className="relative aspect-video w-full overflow-hidden bg-[var(--bg-base)]">
                <img
                  src={frame.thumbnail}
                  alt={`Video frame at ${frame.timestamp}`}
                  className="h-full w-full object-cover transition-transform duration-200 group-hover:scale-105"
                />
                <span className="absolute top-1 left-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-surface)]/90 px-1.5 py-0.5 font-mono text-[10px] text-[var(--text-primary)]">
                  {frame.timestamp}
                </span>
              </div>

              <div className="flex items-center justify-between px-2 py-1.5">
                <span className="font-mono text-[10px] text-[var(--text-secondary)]">
                  #{idx + 1}
                </span>
                <span
                  className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                    isDanger
                      ? "border-[#F43F5E]/40 bg-[#F43F5E]/14 text-[#F43F5E]"
                      : isWarn
                        ? "border-[#FBBF24]/40 bg-[#FBBF24]/14 text-[#FBBF24]"
                        : "border-[#34D399]/40 bg-[#34D399]/14 text-[#34D399]"
                  }`}
                >
                  {frame.score.toFixed(1)}%
                </span>
              </div>
            </button>
          );
        })}
      </div>
    </section>
  );
}
