import { ArrowLeft, Database, ExternalLink, Lock, ShieldCheck, Trash2 } from "lucide-react";

export default function PrivacyPolicy({ onBack, user }) {
  const handleBack = (event) => {
    if (onBack) {
      event.preventDefault();
      onBack();
    }
  };

  return (
    <div className="bg-cyber-grid min-h-screen text-[var(--text-primary)]">
      <header className="cyber-header sticky top-0 z-20 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-4xl items-center justify-between gap-3 px-4 sm:px-6">
          <div className="flex items-center gap-3">
            <img
              src="/logo.png"
              alt="VeriScan"
              className="h-9 w-9 rounded-lg border border-[var(--border-active)] object-contain"
            />
            <div>
              <span className="font-display text-base font-semibold tracking-tight text-[var(--text-primary)]">
                VeriScan
              </span>
              <span className="ml-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-base)] px-2 py-0.5 text-[11px] font-medium text-[var(--text-secondary)]">
                Privacy Policy
              </span>
            </div>
          </div>

          <a
            href="/"
            onClick={handleBack}
            className="cyber-btn-secondary inline-flex items-center gap-1.5 rounded-xl px-3.5 py-2 text-xs font-medium"
          >
            <ArrowLeft className="h-3.5 w-3.5 text-[var(--accent-primary)]" />
            <span>{user ? "Back to Dashboard" : "Back to VeriScan"}</span>
          </a>
        </div>
      </header>

      <main className="mx-auto max-w-4xl px-4 py-10 sm:px-6">
        <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-6 sm:p-8">
          <div className="border-b border-[var(--border-subtle)] pb-6">
            <p className="text-xs font-medium uppercase tracking-[0.08em] text-[var(--accent-primary)]">
              VeriScan Trust Center
            </p>
            <h1 className="mt-2 font-display text-2xl font-bold tracking-[-0.025em] text-[var(--text-primary)] sm:text-3xl">
              Privacy Policy &amp; Data Handling
            </h1>
            <p className="mt-2 text-sm leading-relaxed text-[var(--text-secondary)]">
              Effective Date: December 2026. This policy explains what information VeriScan
              processes across the web application, API backend, and Chrome Extension, how your
              media is protected, and how you can permanently erase your account.
            </p>
          </div>

          <div className="mt-8 space-y-8 text-sm leading-relaxed text-[var(--text-secondary)]">
            <section className="space-y-2.5">
              <div className="flex items-center gap-2 text-[var(--text-primary)]">
                <ShieldCheck className="h-4 w-4 text-[var(--accent-primary)]" />
                <h2 className="font-display text-base font-semibold">
                  1. On-Demand Media Analysis (No Raw Media Retention)
                </h2>
              </div>
              <p>
                When you upload an image (up to 10 MB, JPG/PNG/WEBP) or short video (up to 25 MB
                and 15 seconds, MP4/MOV/WEBM) or scan a web image through the Chrome Extension, the
                media bytes are transmitted strictly to run neural deepfake detection, Error Level
                Analysis (ELA), 2D FFT spectral inspection, and C2PA provenance verification.
              </p>
              <p>
                Raw uploaded images and video files are processed in memory or short-lived temporary
                files that are immediately deleted in guaranteed cleanup blocks once inference
                completes. VeriScan never stores your raw photos or videos on disk and never uses
                user uploads to train machine-learning models.
              </p>
            </section>

            <section className="space-y-2.5">
              <div className="flex items-center gap-2 text-[var(--text-primary)]">
                <Database className="h-4 w-4 text-[var(--accent-secondary)]" />
                <h2 className="font-display text-base font-semibold">
                  2. Account &amp; Scan History Metadata
                </h2>
              </div>
              <p>
                Signing in through Firebase Authentication (Google Sign-In or verified
                email/password) creates a private operator record keyed solely by your immutable
                Firebase UID. We store only your email address, display name, optional Google
                avatar URL at login time, and account creation timestamp.
              </p>
              <p>
                For authenticated web dashboard scans, VeriScan stores lightweight summary metadata
                in your isolated scan history: original filename, media type, verdict label,
                synthetic probability percentage, manipulation scope, SHA-256 content hash, and
                timestamp. Every database query enforces strict user-ID scoping so no other account
                can view or delete your scan history.
              </p>
            </section>

            <section className="space-y-2.5">
              <div className="flex items-center gap-2 text-[var(--text-primary)]">
                <Lock className="h-4 w-4 text-[var(--accent-primary)]" />
                <h2 className="font-display text-base font-semibold">
                  3. VeriScan Chrome Extension Local Storage
                </h2>
              </div>
              <p>
                The VeriScan Chrome Extension runs strictly on demand when you click the{" "}
                <span className="text-[var(--text-primary)]">Scan with VeriScan</span> pill, choose
                the right-click context menu action, or upload a file inside the extension popup. It
                does not monitor browsing history, collect page analytics, or run background tracking
                across tabs.
              </p>
              <p>
                Recent scan summaries (up to your last 10 results) and extension preferences are kept
                locally inside <span className="font-mono text-xs text-[var(--text-primary)]">chrome.storage.local</span>{" "}
                on your device and can be cleared anytime from the extension popup.
              </p>
            </section>

            <section className="space-y-2.5">
              <div className="flex items-center gap-2 text-[var(--text-primary)]">
                <Trash2 className="h-4 w-4 text-[var(--status-danger)]" />
                <h2 className="font-display text-base font-semibold">
                  4. Permanent Account &amp; Data Deletion
                </h2>
              </div>
              <p>
                You retain complete ownership over your records. You can delete individual scan
                entries at any time from the My Scan History drawer, or permanently delete your
                entire account by clicking your profile badge in the top navigation bar and opening{" "}
                <span className="text-[var(--text-primary)]">Danger Zone — Delete Account</span>.
              </p>
              <p>
                Confirming deletion immediately removes all saved scan records, erases your user row
                from VeriScan&apos;s PostgreSQL database inside an atomic transaction, and deletes
                your Firebase Authentication credentials.
              </p>
            </section>

            <section className="space-y-2.5">
              <h2 className="font-display text-base font-semibold text-[var(--text-primary)]">
                5. Infrastructure Security &amp; Contact
              </h2>
              <p>
                All network traffic between the web app, Chrome Extension, Firebase, and cloud
                inference backend uses HTTPS/TLS encryption. API endpoints enforce verified bearer
                tokens with revocation checks, per-user and per-IP rate limits, pixel-bomb guards,
                and strict cross-origin rules.
              </p>
              <p>
                For security reports, source code review, or data removal inquiries, visit the
                official repository:{" "}
                <a
                  href="https://github.com/Rithwik-14-80/veriscan"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1 text-[var(--accent-primary)] underline underline-offset-2 hover:opacity-90"
                >
                  <span>github.com/Rithwik-14-80/veriscan</span>
                  <ExternalLink className="h-3 w-3" />
                </a>
                .
              </p>
            </section>
          </div>
        </div>
      </main>
    </div>
  );
}
