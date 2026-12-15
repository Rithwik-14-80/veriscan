import { AlertTriangle, ShieldAlert, ShieldCheck, ScanSearch } from "lucide-react";

function getVerdictTheme(verdict) {
  const lower = (verdict || "").toLowerCase();
  if (lower.includes("partially")) {
    return {
      tone: "amber",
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
  if (lower.includes("manipulated") || lower.includes("ai-generated") || lower.includes("deepfake")) {
    return {
      tone: "crimson",
      badgeText: lower.includes("provenance") ? "PROVENANCE AI" : "HIGH RISK",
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
    tone: "emerald",
    badgeText: "VERIFIED",
    cardClass: "border-[#34D399]/40 bg-[#34D399]/14",
    iconWrapClass: "border border-[#34D399]/30 bg-[#34D399]/15 text-[#34D399]",
    titleClass: "text-[#34D399]",
    pillClass: "border border-[#34D399]/40 bg-[#34D399]/14 text-[#34D399]",
    barClass: "bg-gradient-to-r from-[#34D399] to-[#22D3EE]",
    scoreClass: "text-[#34D399]",
    Icon: ShieldCheck,
  };
}

export default function VerdictCard({
  verdict,
  syntheticProbability,
  averageFakeScore,
  highestFakeScore,
  signalBreakdown,
  isVideo,
  isLoading,
}) {
  const hasResult = verdict !== null && verdict !== undefined;
  const theme = getVerdictTheme(verdict);
  const VerdictIcon = theme.Icon;
  const clampedProb =
    typeof syntheticProbability === "number"
      ? Math.max(0, Math.min(100, syntheticProbability))
      : 0;

  return (
    <section className="cyber-card rounded-2xl p-5">
      <div className="mb-4 flex items-center justify-between">
        <div className="flex items-center gap-2.5">
          <span className="mint-step-badge flex h-6 w-6 items-center justify-center rounded-full font-mono text-xs font-semibold">
            2
          </span>
          <h2 className="font-display text-sm font-semibold text-[var(--text-primary)]">
            Detection Verdict
          </h2>
        </div>
        <span className="text-[11px] font-medium tracking-[0.04em] text-[var(--text-secondary)]">
          Dual-Model + C2PA
        </span>
      </div>

      {!hasResult ? (
        <div className="cyber-inset flex min-h-[132px] flex-col items-center justify-center rounded-xl px-4 py-6 text-center">
          <ScanSearch className="mb-2 h-6 w-6 text-[var(--text-muted)]" />
          <p className="text-sm font-medium text-[var(--text-primary)]">
            {isLoading ? "Evaluating authenticity..." : "Awaiting media analysis"}
          </p>
          <p className="mt-1 text-xs text-[var(--text-secondary)]">
            Upload an image or video to run dual-model and provenance inspection
          </p>
        </div>
      ) : (
        <div className="space-y-4">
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
                <p className="text-[11px] font-medium tracking-[0.04em] text-[var(--text-secondary)]">
                  Classification Result
                </p>
                <p className={`font-display text-sm font-semibold leading-snug sm:text-base ${theme.titleClass}`}>
                  {verdict}
                </p>
              </div>
            </div>

            <span
              className={`shrink-0 rounded-full px-2.5 py-1 font-mono text-[11px] font-semibold ${theme.pillClass}`}
            >
              {theme.badgeText}
            </span>
          </div>

          <div className="cyber-inset rounded-xl p-4">
            <div className="mb-2 flex items-baseline justify-between">
              <span className="text-xs font-medium text-[var(--text-secondary)]">
                {isVideo ? "Peak Synthetic Probability" : "Synthetic Probability"}
              </span>
              <span className={`font-mono text-lg font-semibold ${theme.scoreClass}`}>
                {clampedProb.toFixed(2)}%
              </span>
            </div>

            <div className="relative h-3 w-full overflow-hidden rounded-full bg-[var(--border-subtle)]">
              <div
                className={`h-full rounded-full transition-all duration-500 ${theme.barClass}`}
                style={{ width: `${clampedProb}%` }}
              />
              <div
                title="35% partial threshold"
                className="absolute top-0 bottom-0 left-[35%] w-px bg-[var(--text-primary)]/25"
              />
              <div
                title="65% deepfake threshold"
                className="absolute top-0 bottom-0 left-[65%] w-px bg-[var(--text-primary)]/25"
              />
            </div>

            <div className="mt-2 flex justify-between font-mono text-[10px] text-[var(--text-muted)]">
              <span>0% Authentic</span>
              <span>35% Partial</span>
              <span>65% Fake</span>
              <span>100%</span>
            </div>

            {isVideo &&
              typeof averageFakeScore === "number" &&
              typeof highestFakeScore === "number" && (
                <div className="mt-3 grid grid-cols-2 gap-2 border-t border-[var(--border-subtle)] pt-3">
                  <div>
                    <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                      Avg Frame Score
                    </p>
                    <p className="mt-0.5 font-mono text-xs font-semibold text-[var(--text-primary)]">
                      {averageFakeScore.toFixed(2)}%
                    </p>
                  </div>
                  <div>
                    <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                      Highest Frame Score
                    </p>
                    <p className={`mt-0.5 font-mono text-xs font-semibold ${theme.scoreClass}`}>
                      {highestFakeScore.toFixed(2)}%
                    </p>
                  </div>
                </div>
              )}
          </div>

          {signalBreakdown && (
            <div className="cyber-inset rounded-xl p-3.5">
              <p className="mb-2.5 text-xs font-medium tracking-[0.04em] text-[var(--text-secondary)]">
                Signal Breakdown
              </p>
              <div className="space-y-1.5 text-xs">
                <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-1.5">
                  <span className="text-[var(--text-secondary)]">Manipulation Scope</span>
                  <span className={`truncate font-mono text-[11px] font-semibold ${theme.scoreClass}`}>
                    {signalBreakdown.manipulation_type || "None Detected"}
                  </span>
                </div>
                {typeof signalBreakdown.face_synthetic_score === "number" && (
                  <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-1.5">
                    <span className="text-[var(--text-secondary)]">Face Region Score</span>
                    <span className="font-mono text-[11px] text-[var(--text-primary)]">
                      {Number(signalBreakdown.face_synthetic_score).toFixed(2)}%
                    </span>
                  </div>
                )}
                {typeof signalBreakdown.background_synthetic_score === "number" && (
                  <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-1.5">
                    <span className="text-[var(--text-secondary)]">Background Region Score</span>
                    <span className="font-mono text-[11px] text-[var(--text-primary)]">
                      {Number(signalBreakdown.background_synthetic_score).toFixed(2)}%
                    </span>
                  </div>
                )}
                <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-1.5">
                  <span className="text-[var(--text-secondary)]">Full-Image AI Detector</span>
                  <span className="font-mono text-[11px] text-[var(--text-primary)]">
                    {Number(
                      signalBreakdown.ai_detector_score ?? signalBreakdown.vit_ai_score ?? 0
                    ).toFixed(2)}
                    %
                  </span>
                </div>
                <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-1.5">
                  <span className="text-[var(--text-secondary)]">Deepfake Model (SigLIP)</span>
                  <span className="font-mono text-[11px] text-[var(--text-primary)]">
                    {Number(signalBreakdown.siglip_score ?? 0).toFixed(2)}%
                  </span>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[var(--text-secondary)]">C2PA / AI Provenance</span>
                  <span
                    className={`truncate font-mono text-[11px] font-medium ${
                      signalBreakdown.provenance_ai_detected
                        ? "text-[#F43F5E]"
                        : "text-[var(--text-primary)]"
                    }`}
                  >
                    {signalBreakdown.provenance_status}
                  </span>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
