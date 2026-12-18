import { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  FileText,
  History,
  LogOut,
  Shield,
  Trash2,
  X,
} from "lucide-react";
import { ApiError, fetchUserProfile } from "../services/api.js";

function formatMemberDate(value) {
  if (!value) return "Unavailable";
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) return "Unavailable";
  return parsed.toLocaleDateString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
  });
}

function formatDateTime(value) {
  if (!value) return "No scans recorded";
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) return "No scans recorded";
  return parsed.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export default function ProfileModal({
  isOpen,
  user,
  onClose,
  onOpenHistory,
  onNavigatePrivacy,
  onSignOut,
  onDeleteAccount,
  onUnauthorized,
  onAccountDeleted,
}) {
  const [profile, setProfile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState("");
  const [showDeleteFlow, setShowDeleteFlow] = useState(false);
  const [confirmText, setConfirmText] = useState("");
  const [reauthPassword, setReauthPassword] = useState("");
  const [needsPasswordReauth, setNeedsPasswordReauth] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState("");

  useEffect(() => {
    if (!isOpen) return undefined;

    let cancelled = false;
    setLoading(true);
    setLoadError("");
    setShowDeleteFlow(false);
    setConfirmText("");
    setReauthPassword("");
    setNeedsPasswordReauth(false);
    setDeleteError("");

    fetchUserProfile()
      .then((data) => {
        if (!cancelled) {
          setProfile(data);
        }
      })
      .catch(async (err) => {
        if (cancelled) return;
        if (err instanceof ApiError && err.status === 401) {
          await onUnauthorized?.();
          return;
        }
        setLoadError(err?.message || "Could not load live profile metrics.");
      })
      .finally(() => {
        if (!cancelled) {
          setLoading(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [isOpen, onUnauthorized]);

  useEffect(() => {
    if (!isOpen) return undefined;
    const onKeyDown = (event) => {
      if (event.key === "Escape" && !deleting) {
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [isOpen, deleting, onClose]);

  if (!isOpen || !user) return null;

  const displayName = profile?.display_name || user.full_name || "VeriScan Operator";
  const email = profile?.email || user.email || "";
  const photoUrl = profile?.photo_url || user.photo_url || null;
  const uid = profile?.uid || user.uid || user.id || "";
  const createdAt = profile?.created_at || user.created_at || null;
  const totalScans = profile?.total_scans ?? 0;
  const authenticCount = profile?.authentic_count ?? 0;
  const aiCount = profile?.ai_count ?? 0;
  const lastScanAt = profile?.last_scan_at || null;
  const initials = displayName
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((part) => part[0].toUpperCase())
    .join("") || "VS";

  const handleConfirmDelete = async (event) => {
    event.preventDefault();
    if (confirmText.trim() !== "DELETE" || deleting) return;
    setDeleting(true);
    setDeleteError("");
    try {
      await onDeleteAccount({ password: reauthPassword });
      onAccountDeleted?.();
    } catch (err) {
      if (err?.code === "auth/requires-recent-login") {
        setNeedsPasswordReauth(true);
      }
      const message =
        err?.message === "Failed to fetch"
          ? "Network or CORS error contacting the backend API. Please try again shortly."
          : err?.message || "Failed to permanently delete account.";
      setDeleteError(message);
    } finally {
      setDeleting(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-labelledby="profile-modal-title"
      onClick={() => {
        if (!deleting) onClose();
      }}
    >
      <div
        className="w-full max-w-lg overflow-hidden rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] shadow-2xl"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-6 py-4">
          <div>
            <h2
              id="profile-modal-title"
              className="text-base font-semibold text-[var(--text-primary)]"
            >
              Account Profile
            </h2>
            <p className="mt-0.5 text-xs text-[var(--text-secondary)]">
              Verified operator identity and isolated forensic workspace metrics
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            disabled={deleting}
            aria-label="Close profile dialog"
            className="cursor-pointer rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-base)] p-1.5 text-[var(--text-secondary)] transition-colors hover:border-[var(--border-active)] hover:text-[var(--text-primary)] disabled:opacity-50"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="max-h-[82vh] space-y-5 overflow-y-auto px-6 py-5">
          <div className="flex items-center gap-4 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-base)] p-4">
            {photoUrl ? (
              <img
                src={photoUrl}
                alt={displayName}
                referrerPolicy="no-referrer"
                className="h-14 w-14 shrink-0 rounded-full border border-[var(--border-active)] object-cover"
              />
            ) : (
              <div className="flex h-14 w-14 shrink-0 items-center justify-center rounded-full border border-[rgba(52,211,153,0.35)] bg-[var(--accent-primary-muted)] font-display text-base font-semibold text-[var(--accent-primary)]">
                {initials}
              </div>
            )}

            <div className="min-w-0 flex-1">
              <div className="flex flex-wrap items-center gap-2">
                <span className="truncate text-sm font-semibold text-[var(--text-primary)]">
                  {displayName}
                </span>
                <span className="inline-flex items-center gap-1 rounded-full border border-[rgba(52,211,153,0.3)] bg-[var(--accent-primary-muted)] px-2 py-0.5 text-[11px] font-medium text-[var(--accent-primary)]">
                  <CheckCircle2 className="h-3 w-3" />
                  Verified
                </span>
              </div>
              <p className="mt-0.5 truncate text-xs text-[var(--text-secondary)]">{email}</p>
              <div className="mt-1.5 flex flex-wrap items-center gap-3 text-[11px] text-[var(--text-muted)]">
                <span>Member since {formatMemberDate(createdAt)}</span>
                {uid && <span className="font-mono">UID {uid.slice(0, 8)}</span>}
              </div>
            </div>
          </div>

          {loadError && (
            <div className="rounded-xl border border-[rgba(251,191,36,0.35)] bg-[rgba(251,191,36,0.08)] px-3.5 py-2.5 text-xs text-[var(--status-warning)]">
              {loadError}
            </div>
          )}

          <div>
            <div className="mb-2 flex items-center justify-between text-xs text-[var(--text-secondary)]">
              <span className="font-medium text-[var(--text-primary)]">Forensic Activity</span>
              <span className="text-[11px] text-[var(--text-muted)]">
                Last scan: {loading ? "Loading..." : formatDateTime(lastScanAt)}
              </span>
            </div>
            <div className="grid grid-cols-3 gap-3">
              <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-base)] p-3">
                <p className="text-[11px] text-[var(--text-secondary)]">Total Scans</p>
                <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-[var(--text-primary)]">
                  {loading ? "--" : totalScans}
                </p>
              </div>
              <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-base)] p-3">
                <p className="text-[11px] text-[var(--text-secondary)]">Authentic</p>
                <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-[var(--status-authentic)]">
                  {loading ? "--" : authenticCount}
                </p>
              </div>
              <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-base)] p-3">
                <p className="text-[11px] text-[var(--text-secondary)]">Flagged AI</p>
                <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-[var(--status-danger)]">
                  {loading ? "--" : aiCount}
                </p>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
            <button
              type="button"
              onClick={() => {
                onClose();
                onOpenHistory();
              }}
              className="inline-flex cursor-pointer items-center justify-center gap-1.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-base)] px-3 py-2 text-xs font-medium text-[var(--text-primary)] transition-colors hover:border-[var(--border-active)] hover:bg-[var(--bg-surface-hover)]"
            >
              <History className="h-3.5 w-3.5 text-[var(--accent-primary)]" />
              Scan History
            </button>
            <button
              type="button"
              onClick={() => {
                onClose();
                onNavigatePrivacy();
              }}
              className="inline-flex cursor-pointer items-center justify-center gap-1.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-base)] px-3 py-2 text-xs font-medium text-[var(--text-primary)] transition-colors hover:border-[var(--border-active)] hover:bg-[var(--bg-surface-hover)]"
            >
              <FileText className="h-3.5 w-3.5 text-[var(--accent-secondary)]" />
              Privacy Policy
            </button>
            <button
              type="button"
              onClick={() => {
                onClose();
                onSignOut();
              }}
              className="inline-flex cursor-pointer items-center justify-center gap-1.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-base)] px-3 py-2 text-xs font-medium text-[var(--text-primary)] transition-colors hover:border-[var(--border-active)] hover:bg-[var(--bg-surface-hover)]"
            >
              <LogOut className="h-3.5 w-3.5 text-[var(--text-secondary)]" />
              Sign Out
            </button>
          </div>

          <div className="rounded-xl border border-[rgba(244,63,94,0.3)] bg-[rgba(244,63,94,0.06)] p-4">
            <div className="flex items-start justify-between gap-3">
              <div>
                <h3 className="flex items-center gap-1.5 text-xs font-semibold text-[var(--status-danger)]">
                  <Shield className="h-3.5 w-3.5" />
                  Danger Zone — Delete Account
                </h3>
                <p className="mt-1 text-xs leading-relaxed text-[var(--text-secondary)]">
                  Permanently remove your profile, all saved forensic scan metadata, and your
                  Firebase Authentication credentials. This action cannot be undone.
                </p>
              </div>
              {!showDeleteFlow && (
                <button
                  type="button"
                  onClick={() => setShowDeleteFlow(true)}
                  className="shrink-0 cursor-pointer rounded-lg border border-[rgba(244,63,94,0.45)] bg-[rgba(244,63,94,0.12)] px-3 py-1.5 text-xs font-medium text-[var(--status-danger)] transition-colors hover:bg-[rgba(244,63,94,0.2)]"
                >
                  Delete Account
                </button>
              )}
            </div>

            {showDeleteFlow && (
              <form onSubmit={handleConfirmDelete} className="mt-3.5 space-y-3 border-t border-[rgba(244,63,94,0.25)] pt-3.5">
                <div className="flex items-start gap-2 text-xs text-[var(--text-primary)]">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[var(--status-danger)]" />
                  <span>
                    Type <span className="font-mono font-semibold text-[var(--status-danger)]">DELETE</span> below to permanently erase your account.
                  </span>
                </div>

                <input
                  type="text"
                  value={confirmText}
                  onChange={(event) => setConfirmText(event.target.value)}
                  placeholder="Type DELETE to confirm"
                  autoComplete="off"
                  className="w-full rounded-lg border border-[rgba(244,63,94,0.35)] bg-[var(--bg-base)] px-3 py-2 font-mono text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--status-danger)] focus:outline-none"
                />

                {needsPasswordReauth && (
                  <input
                    type="password"
                    value={reauthPassword}
                    onChange={(event) => setReauthPassword(event.target.value)}
                    placeholder="Enter current password to verify"
                    autoComplete="current-password"
                    className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-base)] px-3 py-2 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--status-danger)] focus:outline-none"
                  />
                )}

                {deleteError && (
                  <p className="text-xs text-[var(--status-danger)]">{deleteError}</p>
                )}

                <div className="flex items-center justify-end gap-2">
                  <button
                    type="button"
                    disabled={deleting}
                    onClick={() => {
                      setShowDeleteFlow(false);
                      setConfirmText("");
                      setDeleteError("");
                    }}
                    className="cursor-pointer rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-base)] px-3 py-1.5 text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] disabled:opacity-50"
                  >
                    Cancel
                  </button>
                  <button
                    type="submit"
                    disabled={confirmText.trim() !== "DELETE" || deleting}
                    className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-[var(--status-danger)] px-3.5 py-1.5 text-xs font-semibold text-white transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                    {deleting ? "Deleting..." : "Confirm Permanent Deletion"}
                  </button>
                </div>
              </form>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
