import { useRef, useState } from "react";
import {
  CheckCircle2,
  Loader2,
  Upload,
  FileImage,
  AlertCircle,
} from "lucide-react";
import ReactiveButton from "./ReactiveButton.jsx";

const SCAN_STAGES = [
  "Extracting metadata & face",
  "Running AI models",
  "Finalizing verdict",
];

export default function UploadPanel({
  onFileSelect,
  isLoading,
  loadingKind,
  scanStage = 0,
  error,
  selectedFileName,
}) {
  const inputRef = useRef(null);
  const [isDragging, setIsDragging] = useState(false);

  const handleFiles = (files) => {
    const file = files?.[0];
    if (file && onFileSelect) {
      onFileSelect(file);
    }
  };

  const handleDragOver = (event) => {
    event.preventDefault();
    if (!isLoading) setIsDragging(true);
  };

  const handleDragLeave = (event) => {
    event.preventDefault();
    setIsDragging(false);
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setIsDragging(false);
    if (!isLoading) {
      handleFiles(event.dataTransfer.files);
    }
  };

  return (
    <section className="cyber-card rounded-2xl p-5">
      <div className="mb-4 flex items-center justify-between">
        <div className="flex items-center gap-2.5">
          <span className="mint-step-badge flex h-6 w-6 items-center justify-center rounded-full font-mono text-xs font-semibold">
            1
          </span>
          <h2 className="font-display text-sm font-semibold text-[var(--text-primary)]">
            Evidence Upload
          </h2>
        </div>
        {selectedFileName && !isLoading && (
          <span className="max-w-[180px] truncate rounded-md border border-[var(--border-subtle)] bg-[var(--bg-base)] px-2 py-0.5 font-mono text-[11px] text-[var(--text-secondary)]">
            {selectedFileName}
          </span>
        )}
      </div>

      <div
        role="button"
        tabIndex={0}
        aria-label="Upload image or video for deepfake analysis"
        onClick={() => !isLoading && inputRef.current?.click()}
        onKeyDown={(e) => {
          if ((e.key === "Enter" || e.key === " ") && !isLoading) {
            e.preventDefault();
            inputRef.current?.click();
          }
        }}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        className={`cyber-dropzone group relative flex min-h-[188px] cursor-pointer flex-col items-center justify-center rounded-xl px-5 py-6 text-center ${
          isDragging ? "cyber-dropzone-active" : ""
        } ${isLoading ? "pointer-events-none opacity-80" : ""}`}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/*,.mp4,.mov,.webm,video/mp4,video/quicktime,video/webm"
          className="hidden"
          onChange={(e) => {
            handleFiles(e.target.files);
            e.target.value = "";
          }}
        />

        {isLoading ? (
          <div className="flex w-full flex-col items-center gap-3">
            <div className="flex h-12 w-12 items-center justify-center rounded-xl border border-[var(--accent-primary)]/40 bg-[var(--accent-primary-muted)] text-[var(--accent-primary)]">
              <Loader2 className="h-6 w-6 animate-spin" />
            </div>
            <div>
              <p className="text-sm font-medium text-[var(--accent-primary)]">
                {loadingKind === "video"
                  ? "Analyzing Video Timeline"
                  : "Analyzing Image Signals"}
              </p>
              <div className="mt-2.5 flex flex-wrap items-center justify-center gap-1.5 text-[11px]">
                {SCAN_STAGES.map((stageLabel, idx) => {
                  const isDone = idx < scanStage;
                  const isActive = idx === scanStage;
                  return (
                    <div key={stageLabel} className="flex items-center gap-1.5">
                      <span
                        className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 font-medium transition-colors ${
                          isActive
                            ? "border-[var(--accent-primary)]/60 bg-[var(--accent-primary-muted)] text-[var(--accent-primary)]"
                            : isDone
                              ? "border-[#34D399]/35 bg-[#34D399]/10 text-[#34D399]"
                              : "border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-muted)]"
                        }`}
                      >
                        {isDone && <CheckCircle2 className="h-3 w-3 shrink-0" />}
                        <span>{stageLabel}</span>
                      </span>
                      {idx < SCAN_STAGES.length - 1 && (
                        <span className="text-[var(--text-muted)]" aria-hidden="true">
                          &rarr;
                        </span>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        ) : (
          <div className="flex flex-col items-center gap-3">
            <div className="flex h-12 w-12 items-center justify-center rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--accent-primary)] transition-colors duration-200 group-hover:border-[var(--accent-primary)]/50 group-hover:bg-[var(--accent-primary-muted)]">
              {isDragging ? (
                <FileImage className="h-5 w-5" />
              ) : (
                <Upload className="h-5 w-5" />
              )}
            </div>
            <div>
              <p className="text-sm font-medium text-[var(--text-primary)]">
                Drop an image or video here, or click to browse
              </p>
              <p className="mt-1 text-xs text-[var(--text-secondary)]">
                Images (JPEG, PNG, WEBP) or Videos (.mp4, .mov, .webm up to 25 MB / 15s)
              </p>
            </div>
            <ReactiveButton
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                if (!isLoading) inputRef.current?.click();
              }}
              className="cyber-btn-primary mt-1 inline-flex cursor-pointer items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold"
            >
              Select Media File
            </ReactiveButton>
          </div>
        )}
      </div>

      {error && (
        <div
          role="alert"
          className="mt-3 flex items-start gap-2 rounded-xl border border-[#F43F5E]/40 bg-[#F43F5E]/14 px-3.5 py-2.5 text-xs text-[#F43F5E]"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-[#F43F5E]" />
          <span>{error}</span>
        </div>
      )}
    </section>
  );
}
