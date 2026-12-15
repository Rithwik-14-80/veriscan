import { useState } from "react";
import { Check, Copy, FileCode2 } from "lucide-react";

function formatBytes(bytes) {
  if (typeof bytes !== "number" || Number.isNaN(bytes)) return "--";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export default function FileDetailsPanel({ fileDetails }) {
  const [copied, setCopied] = useState(false);

  const handleCopyHash = async () => {
    if (!fileDetails?.sha256_hash) return;
    try {
      await navigator.clipboard.writeText(fileDetails.sha256_hash);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  const exifEntries = fileDetails?.exif_info
    ? Object.entries(fileDetails.exif_info)
    : [];

  return (
    <section className="cyber-card rounded-2xl p-5">
      <div className="mb-4 flex items-center justify-between">
        <div className="flex items-center gap-2.5">
          <span className="mint-step-badge flex h-6 w-6 items-center justify-center rounded-full font-mono text-xs font-semibold">
            5
          </span>
          <h2 className="font-display text-sm font-semibold text-[var(--text-primary)]">
            File &amp; EXIF Forensics
          </h2>
        </div>
        {fileDetails?.format && (
          <span className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-base)] px-2 py-0.5 text-[11px] font-medium text-[var(--text-secondary)]">
            {fileDetails.format}
          </span>
        )}
      </div>

      {!fileDetails ? (
        <div className="cyber-inset flex h-[260px] flex-col items-center justify-center rounded-xl px-4 text-center">
          <FileCode2 className="mb-2 h-6 w-6 text-[var(--text-muted)]" />
          <p className="text-sm font-medium text-[var(--text-primary)]">
            No metadata extracted
          </p>
          <p className="mt-1 text-xs text-[var(--text-secondary)]">
            SHA-256 fingerprint, resolution, timestamp, and EXIF tags appear here
          </p>
        </div>
      ) : (
        <div className="space-y-3">
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
            <div className="cyber-inset rounded-xl px-3.5 py-2.5">
              <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                Filename
              </p>
              <p className="mt-1 truncate font-mono text-xs text-[var(--text-primary)]">
                {fileDetails.filename}
              </p>
            </div>

            <div className="cyber-inset rounded-xl px-3.5 py-2.5">
              <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                Resolution &amp; Size
              </p>
              <p className="mt-1 font-mono text-xs text-[var(--text-primary)]">
                {fileDetails.resolution} ({formatBytes(fileDetails.file_size_bytes)})
              </p>
            </div>
          </div>

          <div className="cyber-inset rounded-xl px-3.5 py-2.5">
            <div className="flex items-center justify-between">
              <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                SHA-256 Hash
              </p>
              <button
                type="button"
                onClick={handleCopyHash}
                className="cyber-btn-secondary inline-flex cursor-pointer items-center gap-1 rounded-md px-2 py-0.5 text-[11px]"
              >
                {copied ? (
                  <>
                    <Check className="h-3 w-3 text-[var(--accent-primary)]" />
                    <span>Copied</span>
                  </>
                ) : (
                  <>
                    <Copy className="h-3 w-3 text-[var(--text-secondary)]" />
                    <span>Copy</span>
                  </>
                )}
              </button>
            </div>
            <p className="mt-1 break-all font-mono text-[11px] text-[var(--accent-primary)]">
              {fileDetails.sha256_hash}
            </p>
          </div>

          <div className="cyber-inset rounded-xl px-3.5 py-2.5">
            <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
              Analysis Timestamp (UTC)
            </p>
            <p className="mt-1 font-mono text-xs text-[var(--text-primary)]">
              {fileDetails.timestamp}
            </p>
          </div>

          <div className="cyber-inset rounded-xl px-3.5 py-2.5">
            <div className="mb-2 flex items-center justify-between">
              <p className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                EXIF Metadata
              </p>
              <span className="font-mono text-[10px] text-[var(--text-muted)]">
                {exifEntries.length} {exifEntries.length === 1 ? "tag" : "tags"}
              </span>
            </div>

            {exifEntries.length === 0 ? (
              <p className="font-mono text-xs text-[var(--text-muted)]">
                No EXIF metadata embedded in image
              </p>
            ) : (
              <div className="max-h-32 space-y-1 overflow-y-auto pr-1">
                {exifEntries.map(([key, value]) => (
                  <div
                    key={key}
                    className="flex items-start justify-between gap-3 border-b border-[var(--border-subtle)] py-1 text-xs last:border-b-0"
                  >
                    <span className="shrink-0 font-mono text-[11px] text-[var(--text-secondary)]">
                      {key}
                    </span>
                    <span className="truncate font-mono text-[11px] text-[var(--text-primary)]">
                      {typeof value === "object"
                        ? JSON.stringify(value)
                        : String(value)}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
