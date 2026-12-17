import { AlertTriangle, CheckCircle2, ShieldAlert } from "lucide-react";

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

  const lower = (verdict || "").toLowerCase();
  const isFullFake =
    (lower.includes("manipulated") || lower.includes("ai-generated") || lower.includes("deepfake")) &&
    !lower.includes("partially");
  const isAuthentic = lower === "authentic";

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
    <div className="space-y-3 pt-2">
      <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
        <div className={`rounded-xl border p-3 ${aiCalloutClasses}`}>
          <div className="mb-1 flex items-center gap-1.5">
            <AiIcon className={`h-3.5 w-3.5 shrink-0 ${aiHeadingClasses}`} />
            <h3 className={`font-display text-[11px] font-semibold ${aiHeadingClasses}`}>
              Where AI Was Detected
            </h3>
          </div>
          <p className="text-[11px] leading-relaxed text-[var(--text-secondary)]">
            {forensicSummary.where_ai_included}
          </p>
        </div>

        <div className="rounded-xl border border-[#34D399]/35 bg-[#34D399]/12 p-3">
          <div className="mb-1 flex items-center gap-1.5">
            <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-[#34D399]" />
            <h3 className="font-display text-[11px] font-semibold text-[#34D399]">
              Where Image Looks Authentic
            </h3>
          </div>
          <p className="text-[11px] leading-relaxed text-[var(--text-secondary)]">
            {forensicSummary.where_authentic}
          </p>
        </div>
      </div>

      {zones.length > 0 && (
        <div className="cyber-inset rounded-xl p-3">
          <p className="mb-2 text-[11px] font-medium tracking-[0.04em] text-[var(--text-secondary)]">
            Spatial Zone Breakdown
          </p>
          <div className="space-y-2">
            {zones.map((item) => (
              <div
                key={item.zone}
                className="border-b border-[var(--border-subtle)] pb-2 last:border-b-0 last:pb-0"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-[11px] font-medium text-[var(--text-primary)]">
                    {item.zone}
                  </span>
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-[11px] tabular-nums text-[var(--text-secondary)]">
                      {Number(item.ai_score ?? 0).toFixed(1)}%
                    </span>
                    <span
                      className={`rounded-full border px-2 py-0.5 text-[10px] font-medium ${getZoneBadgeClasses(
                        item.status
                      )}`}
                    >
                      {item.status}
                    </span>
                  </div>
                </div>
                {item.reason && (
                  <p className="mt-0.5 text-[11px] leading-relaxed text-[var(--text-muted)]">
                    {item.reason}
                  </p>
                )}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
