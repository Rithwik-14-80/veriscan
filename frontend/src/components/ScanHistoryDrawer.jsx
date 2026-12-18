import { useState } from "react";
import { Film, FileImage, History, Loader2, RefreshCw, Trash2, X } from "lucide-react";

function verdictBadgeClasses(verdict) {
  const lower = (verdict || "").toLowerCase();
  if (
    lower.includes("partially") ||
    lower.includes("suspicious") ||
    lower.includes("uncertain") ||
    lower.includes("needs review")
  ) {
    return "border-[#FBBF24]/40 bg-[#FBBF24]/14 text-[#FBBF24]";
  }
  if (lower.includes("manipulated") || lower.includes("ai-generated") || lower.includes("deepfake")) {
    return "border-[#F43F5E]/40 bg-[#F43F5E]/14 text-[#F43F5E]";
  }
  return "border-[#34D399]/40 bg-[#34D399]/14 text-[#34D399]";
}

export default function ScanHistoryDrawer({
  isOpen,
  onClose,
  scans,
  isLoading,
  onRefresh,
  onDelete,
}) {
  const [deletingId, setDeletingId] = useState(null);

  if (!isOpen) return null;

  const handleDelete = async (scanId) => {
    setDeletingId(scanId);
    try {
      await onDelete(scanId);
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <div
      className="fixed inset-0 z-40 flex justify-end bg-[#070B09]/75 backdrop-blur-xs"
      role="dialog"
      aria-modal="true"
      aria-label="My Scan History"
    >
      <div className="flex h-full w-full max-w-md flex-col border-l border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-2xl">
        <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-5 py-4">
          <div className="flex items-center gap-2.5">
            <History className="h-4 w-4 text-[var(--accent-primary)]" />
            <h2 className="text-sm font-semibold tracking-wide text-[var(--text-primary)]">
              My Scan History
            </h2>
            <span className="rounded-full border border-[var(--accent-primary)]/30 bg-[var(--accent-primary-muted)] px-2 py-0.5 font-mono text-[11px] text-[var(--accent-primary)]">
              {scans.length}
            </span>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onRefresh}
              disabled={isLoading}
              aria-label="Refresh scan history"
              className="cyber-btn-secondary cursor-pointer rounded-lg p-1.5 disabled:opacity-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${isLoading ? "animate-spin" : ""}`} />
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label="Close scan history"
              className="cyber-btn-secondary cursor-pointer rounded-lg p-1.5"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-4">
          {isLoading && scans.length === 0 ? (
            <div className="flex h-48 items-center justify-center gap-2 text-xs text-[var(--text-secondary)]">
              <Loader2 className="h-4 w-4 animate-spin text-[var(--accent-primary)]" />
              <span>Loading your private scan records...</span>
            </div>
          ) : scans.length === 0 ? (
            <div className="cyber-inset flex h-52 flex-col items-center justify-center rounded-xl px-5 text-center">
              <History className="mb-2 h-6 w-6 text-[var(--text-muted)]" />
              <p className="text-sm font-medium text-[var(--text-primary)]">
                No scans recorded yet
              </p>
              <p className="mt-1 text-xs text-[var(--text-secondary)]">
                Images and videos you analyze appear here privately for your account only.
              </p>
            </div>
          ) : (
            <div className="space-y-3">
              {scans.map((scan) => {
                const isVideo = scan.media_type === "video";
                const isDeleting = deletingId === scan.id;
                return (
                  <article
                    key={scan.id}
                    className="cyber-inset rounded-xl p-3.5 transition-colors duration-150 hover:border-[var(--border-active)] hover:bg-[var(--bg-surface-hover)]"
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="flex min-w-0 items-center gap-2">
                        {isVideo ? (
                          <Film className="h-4 w-4 shrink-0 text-[var(--accent-secondary)]" />
                        ) : (
                          <FileImage className="h-4 w-4 shrink-0 text-[var(--accent-primary)]" />
                        )}
                        <p className="truncate font-mono text-xs font-semibold text-[var(--text-primary)]">
                          {scan.filename}
                        </p>
                      </div>

                      <button
                        type="button"
                        disabled={isDeleting}
                        onClick={() => handleDelete(scan.id)}
                        aria-label={`Delete scan ${scan.filename}`}
                        className="shrink-0 cursor-pointer rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-1.5 text-[var(--text-secondary)] transition-colors hover:border-[#F43F5E]/40 hover:bg-[#F43F5E]/14 hover:text-[#F43F5E] disabled:opacity-50"
                      >
                        {isDeleting ? (
                          <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        ) : (
                          <Trash2 className="h-3.5 w-3.5" />
                        )}
                      </button>
                    </div>

                    <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2">
                      <span
                        className={`rounded-md border px-2 py-0.5 text-[11px] font-medium ${verdictBadgeClasses(
                          scan.verdict
                        )}`}
                      >
                        {scan.verdict}
                      </span>
                      <span className="font-mono text-xs font-semibold text-[var(--text-primary)]">
                        {Number(scan.synthetic_probability).toFixed(2)}%
                      </span>
                    </div>

                    <p className="mt-2 font-mono text-[11px] text-[var(--text-secondary)]">
                      Scope: {scan.manipulation_type}
                    </p>
                    <div className="mt-1.5 flex items-center justify-between gap-2 font-mono text-[10px] text-[var(--text-muted)]">
                      <span className="truncate">
                        SHA-256: {String(scan.sha256).slice(0, 16)}...
                      </span>
                      <span className="shrink-0">
                        {new Date(scan.created_at).toLocaleString()}
                      </span>
                    </div>
                  </article>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
