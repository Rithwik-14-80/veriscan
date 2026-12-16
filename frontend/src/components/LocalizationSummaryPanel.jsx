import { AlertTriangle, CheckCircle2, MapPin, ShieldAlert } from "lucide-react";

function getZoneBadgeClasses(status) {
  if (status === "AI Detected") {
    return "border-[#F43F5E]/40 bg-[#F43F5E]/14 text-[#F43F5E]";
  }
  if (status === "Mild Re-encoding / Noise") {
    return "border-[#FBBF24]/40 bg-[#FBBF24]/14 text-[#FBBF24]";
  }
  return "border-[#34D399]/40 bg-[#34D399]/14 text-[#34D399]";
}

export default function LocalizationSummaryPanel({ forensicSummary, verdict }) {
  if (!forensicSummary) return null;

  const isFullFake =
    (verdict || "").toLowerCase().includes("manipulated") &&
    !(verdict || "").toLowerCase().includes("partially");
  const isAuthentic = (verdict || "").toLowerCase() === "authentic";

  const aiCalloutClasses = isFullFake
    ? "border-[#F43F5E]/35 bg-[#F43F5E]/12"
    : isAuthentic
      ? "border-[var(--border-subtle)] bg-[var(--bg-base)]"
      : "border-[#FBBF24]/35 bg-[#FBBF24]/12";

  const aiHeadingClasses = isFullFake
    ? "text-[#F43F5E]"
    : isAuthentic
      ? "text-[var(--text-secondary)]"
      : "text-[#FBBF24]";

  const AiIcon = isFullFake ? ShieldAlert : AlertTriangle;
  const zones = forensicSummary.zone_breakdown || [];

  return (
    <section className="cyber-card rounded-2xl p-5">
      <div className="mb-3.5 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <div className="flex h-6 w-6 items-center justify-center rounded-full border border-[var(--accent-primary)]/35 bg-[var(--accent-primary-muted)] text-[var(--accent-primary)]">
            <MapPin className="h-3.5 w-3.5" />
          </div>
          <h2 className="font-display text-sm font-semibold text-[var(--text-primary)]">
            AI Localization Summary
          </h2>
        </div>
        <span className="text-[11px] font-medium tracking-[0.04em] text-[var(--text-secondary)]">
          Zone Breakdown
        </span>
      </div>

      {forensicSummary.headline && (
        <p className="mb-3.5 text-xs leading-relaxed text-[var(--text-primary)]">
          {forensicSummary.headline}
        </p>
      )}

      {/* Side-by-side / stacked callout boxes */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <div className={`rounded-xl border p-3.5 ${aiCalloutClasses}`}>
          <div className="mb-1.5 flex items-center gap-1.5">
            <AiIcon className={`h-3.5 w-3.5 shrink-0 ${aiHeadingClasses}`} />
            <h3 className={`font-display text-xs font-semibold ${aiHeadingClasses}`}>
              Where AI Was Detected
            </h3>
          </div>
          <p className="text-xs leading-relaxed text-[var(--text-secondary)]">
            {forensicSummary.where_ai_included}
          </p>
        </div>

        <div className="rounded-xl border border-[#34D399]/35 bg-[#34D399]/12 p-3.5">
          <div className="mb-1.5 flex items-center gap-1.5">
            <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-[#34D399]" />
            <h3 className="font-display text-xs font-semibold text-[#34D399]">
              Where Image Looks Authentic
            </h3>
          </div>
          <p className="text-xs leading-relaxed text-[var(--text-secondary)]">
            {forensicSummary.where_authentic}
          </p>
        </div>
      </div>

      {/* Compact Spatial Zone Map / Breakdown list */}
      {zones.length > 0 && (
        <div className="cyber-inset mt-3.5 rounded-xl p-3.5">
          <p className="mb-2.5 text-xs font-medium tracking-[0.04em] text-[var(--text-secondary)]">
            Spatial Zone Breakdown
          </p>
          <div className="space-y-2.5">
            {zones.map((item) => (
              <div
                key={item.zone}
                className="border-b border-[var(--border-subtle)] pb-2.5 last:border-b-0 last:pb-0"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-medium text-[var(--text-primary)]">
                    {item.zone}
                  </span>
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-xs font-semibold tabular-nums text-[var(--text-primary)]">
                      {Number(item.ai_score).toFixed(1)}%
                    </span>
                    <span
                      className={`rounded-md border px-2 py-0.5 text-[11px] font-medium ${getZoneBadgeClasses(
                        item.status
                      )}`}
                    >
                      {item.status}
                    </span>
                  </div>
                </div>
                <p className="mt-1 text-[11px] leading-snug text-[var(--text-secondary)]">
                  {item.reason}
                </p>
              </div>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
