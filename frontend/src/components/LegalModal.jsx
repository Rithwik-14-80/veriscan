import { X } from "lucide-react";

const LEGAL_SECTIONS = {
  terms: {
    title: "Terms of Service",
    updated: "Effective December 2026",
    paragraphs: [
      "VeriScan Forensics provides AI-assisted synthetic media, Error Level Analysis (ELA), 2D FFT spectral inspection, and C2PA provenance verification for authorized forensic and educational workflows.",
      "Probabilistic model outputs are advisory forensic indicators and must be reviewed by qualified human analysts alongside corroborating provenance evidence before making high-stakes decisions.",
      "Users may only upload media they own or are legally authorized to inspect. Automated abuse or attempts to bypass per-user rate limits (15 scans per hour) are prohibited.",
    ],
  },
  privacy: {
    title: "Privacy Policy",
    updated: "Effective December 2026",
    paragraphs: [
      "Authentication is powered by Google Firebase Authentication. VeriScan stores only your immutable Firebase UID, display name, email address, and compact scan summary metadata (filename, verdict, probability, SHA-256 hash, timestamp) in an isolated per-user database scope.",
      "Uploaded images and short videos are processed strictly in memory and short-lived temporary files that are deleted immediately inside finally blocks after analysis completes. No raw user media is shared across accounts or exposed via static endpoints.",
    ],
  },
  cookies: {
    title: "Cookie & Session Notice",
    updated: "Effective December 2026",
    paragraphs: [
      "VeriScan uses strictly necessary browser storage managed by the Firebase Authentication SDK solely to maintain your verified operator session across refreshes.",
      "No third-party advertising trackers, cross-site profiling pixels, or marketing cookies are used anywhere in the application.",
    ],
  },
};

export default function LegalModal({ activeDoc, onClose }) {
  if (!activeDoc || !LEGAL_SECTIONS[activeDoc]) return null;
  const doc = LEGAL_SECTIONS[activeDoc];

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-[#070B09]/80 p-4 backdrop-blur-xs"
      role="dialog"
      aria-modal="true"
      aria-label={doc.title}
    >
      <div className="cyber-glass-card w-full max-w-lg rounded-2xl p-6 text-[var(--text-primary)]">
        <div className="mb-4 flex items-center justify-between border-b border-[var(--border-subtle)] pb-3.5">
          <div className="flex items-center gap-2.5">
            <img
              src="/logo.png"
              alt="VeriScan"
              className="h-7 w-7 rounded-lg border border-[var(--accent-primary)]/35 object-contain"
            />
            <div>
              <h2 className="font-display text-base font-semibold text-[var(--text-primary)]">
                {doc.title}
              </h2>
              <p className="text-[11px] font-medium text-[var(--text-muted)]">{doc.updated}</p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label={`Close ${doc.title}`}
            className="cyber-btn-secondary cursor-pointer rounded-lg p-1.5"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-3 text-xs leading-relaxed text-[var(--text-secondary)]">
          {doc.paragraphs.map((text, idx) => (
            <p key={idx}>{text}</p>
          ))}
        </div>

        <div className="mt-5 flex justify-end border-t border-[var(--border-subtle)] pt-3.5">
          <button
            type="button"
            onClick={onClose}
            className="cyber-btn-primary cursor-pointer rounded-xl px-4 py-2 text-xs font-semibold"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
