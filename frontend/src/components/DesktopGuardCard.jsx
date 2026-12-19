import { Download, ExternalLink, Monitor, ShieldCheck } from "lucide-react";
import { DESKTOP_GUARD_DOWNLOAD_URL, EXTENSION_RELEASE_URL } from "../config.js";

const FEATURE_PILLS = [
  "v3.3.0 Smaug Cloud Accuracy",
  "Always-On-Top Floating HUD",
  "Live Guard + 1-Click Deep Scan",
  "Zero Frames Saved",
];

const QUICK_STEPS = [
  {
    step: "1",
    text: "Download VeriScanGuard.exe",
  },
  {
    step: "2",
    text: 'Run & click "More info -> Run anyway" if Windows SmartScreen prompts',
  },
  {
    step: "3",
    text: "Pick your WhatsApp call window & click Start",
  },
];

export default function DesktopGuardCard({ className = "" }) {
  return (
    <section
      id="desktop-guard-companion"
      aria-labelledby="desktop-guard-heading"
      className={`cyber-card relative overflow-hidden rounded-2xl border-[var(--border-active)] p-5 sm:p-6 ${className}`}
    >
      <div
        aria-hidden="true"
        className="pointer-events-none absolute -top-24 right-0 h-56 w-72 rounded-full bg-[radial-gradient(circle,rgba(52,211,153,0.14),transparent_70%)]"
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-x-10 top-0 h-px bg-gradient-to-r from-transparent via-[var(--accent-primary)]/60 to-transparent"
      />

      <div className="relative flex flex-col justify-between gap-6 lg:flex-row lg:items-center">
        <div className="max-w-2xl space-y-3">
          <div className="inline-flex items-center gap-2 rounded-full border border-[var(--accent-primary)]/35 bg-[var(--accent-primary-muted)] px-3 py-1 text-[11px] font-medium tracking-[0.03em] text-[var(--accent-primary)]">
            <Monitor className="h-3.5 w-3.5" />
            <span>VeriScan Desktop Guard · Windows Companion</span>
          </div>

          <h2
            id="desktop-guard-heading"
            className="font-display text-lg font-semibold tracking-tight text-[var(--text-primary)] sm:text-xl"
          >
            Protect WhatsApp Desktop, Zoom &amp; Teams Calls in Real Time
          </h2>

          <div className="flex flex-wrap items-center gap-2">
            {FEATURE_PILLS.map((pill) => (
              <span
                key={pill}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-base)] px-2.5 py-1 text-xs font-medium text-[var(--text-secondary)]"
              >
                <ShieldCheck className="h-3 w-3 shrink-0 text-[var(--accent-primary)]" />
                <span>{pill}</span>
              </span>
            ))}
          </div>
        </div>

        <div className="flex shrink-0 flex-col gap-2.5 sm:flex-row lg:flex-col xl:flex-row">
          <a
            href={DESKTOP_GUARD_DOWNLOAD_URL}
            target="_blank"
            rel="noopener noreferrer"
            download="VeriScanGuard.exe"
            className="cyber-btn-primary inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-xl px-4 py-2.5 text-xs font-semibold shadow-[0_0_24px_rgba(52,211,153,0.22)]"
          >
            <Download className="h-4 w-4 shrink-0" />
            <span>Download VeriScanGuard.exe (Windows)</span>
          </a>

          <a
            href={EXTENSION_RELEASE_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="cyber-btn-secondary inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-xl px-4 py-2.5 text-xs font-medium"
          >
            <ExternalLink className="h-3.5 w-3.5 shrink-0 text-[var(--accent-secondary)]" />
            <span>Chrome Extension Release</span>
          </a>
        </div>
      </div>

      <div className="relative mt-5 border-t border-[var(--border-subtle)] pt-4">
        <div className="grid grid-cols-1 gap-2.5 text-xs text-[var(--text-secondary)] md:grid-cols-3">
          {QUICK_STEPS.map((item) => (
            <div
              key={item.step}
              className="flex items-start gap-2.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-base)]/80 px-3 py-2"
            >
              <span className="mt-0.5 flex h-4 w-4 shrink-0 items-center justify-center rounded-full border border-[var(--accent-primary)]/40 bg-[var(--accent-primary-muted)] font-mono text-[10px] font-semibold text-[var(--accent-primary)]">
                {item.step}
              </span>
              <span className="leading-relaxed">{item.text}</span>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
