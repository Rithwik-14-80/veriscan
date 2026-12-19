import { useCallback, useEffect, useState } from "react";
import { FileDown, History, Loader2, LogOut, Monitor, UserCheck } from "lucide-react";
import { useAuth } from "./context/AuthContext.jsx";
import {
  ApiError,
  analyzeImage,
  analyzeVideo,
  deleteMyScan,
  fetchMyScans,
} from "./services/api.js";
import AuthLanding from "./components/AuthLanding.jsx";
import ReactiveButton from "./components/ReactiveButton.jsx";
import LegalModal from "./components/LegalModal.jsx";
import PrivacyPolicy from "./components/PrivacyPolicy.jsx";
import ProfileModal from "./components/ProfileModal.jsx";
import UploadPanel from "./components/UploadPanel.jsx";
import VerdictCard from "./components/VerdictCard.jsx";
import ImageCompareViewer from "./components/ImageCompareViewer.jsx";
import TemporalAnalysisStrip from "./components/TemporalAnalysisStrip.jsx";
import FrequencyChart from "./components/FrequencyChart.jsx";
import FileDetailsPanel from "./components/FileDetailsPanel.jsx";
import ScanHistoryDrawer from "./components/ScanHistoryDrawer.jsx";
import DesktopGuardCard from "./components/DesktopGuardCard.jsx";
import { generateForensicPdf } from "./utils/generateForensicPdf.js";

const MAX_VIDEO_BYTES = 25 * 1024 * 1024;
const VIDEO_EXTENSIONS = [".mp4", ".mov", ".webm"];

function isVideoFile(file) {
  if (file.type?.startsWith("video/")) return true;
  const lowerName = (file.name || "").toLowerCase();
  return VIDEO_EXTENSIONS.some((ext) => lowerName.endsWith(ext));
}

export default function App() {
  const {
    user,
    pendingEmail,
    requiresEmailVerification,
    loading: authLoading,
    sessionGeneration,
    login,
    loginWithGoogle,
    register,
    sendPasswordReset,
    resendVerification,
    refreshVerificationStatus,
    logout,
    deleteAccount,
    handleUnauthorized,
  } = useAuth();

  const [pathname, setPathname] = useState(() =>
    typeof window !== "undefined" ? window.location.pathname || "/" : "/"
  );
  const [originalUrl, setOriginalUrl] = useState(null);
  const [activeLegalDoc, setActiveLegalDoc] = useState(null);
  const [isProfileOpen, setIsProfileOpen] = useState(false);
  const [accountDeletedNotice, setAccountDeletedNotice] = useState(false);
  const [selectedFileName, setSelectedFileName] = useState("");
  const [mediaKind, setMediaKind] = useState("image");
  const [analysis, setAnalysis] = useState(null);
  const [selectedFrameIndex, setSelectedFrameIndex] = useState(0);
  const [isLoading, setIsLoading] = useState(false);
  const [scanStage, setScanStage] = useState(0);
  const [isExportingPdf, setIsExportingPdf] = useState(false);
  const [loadingKind, setLoadingKind] = useState("image");
  const [error, setError] = useState("");
  const [scanHistory, setScanHistory] = useState([]);
  const [isHistoryOpen, setIsHistoryOpen] = useState(false);
  const [isHistoryLoading, setIsHistoryLoading] = useState(false);

  const loadScanHistory = useCallback(async () => {
    setIsHistoryLoading(true);
    try {
      const records = await fetchMyScans();
      setScanHistory(records);
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        await handleUnauthorized();
      }
    } finally {
      setIsHistoryLoading(false);
    }
  }, [handleUnauthorized]);

  useEffect(() => {
    const onPopState = () => {
      setPathname(window.location.pathname || "/");
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  const navigateTo = useCallback((targetPath) => {
    if (typeof window !== "undefined") {
      if (window.location.pathname !== targetPath) {
        window.history.pushState({}, "", targetPath);
      }
      setPathname(targetPath);
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  }, []);

  useEffect(() => {
    if (user) {
      setAccountDeletedNotice(false);
      loadScanHistory();
    } else {
      setScanHistory([]);
      setIsHistoryOpen(false);
      setIsProfileOpen(false);
    }
  }, [user, loadScanHistory]);

  useEffect(() => {
    return () => {
      if (originalUrl) URL.revokeObjectURL(originalUrl);
    };
  }, [originalUrl]);

  // Wipe all cached scan/image/heatmap/history state immediately on logout or 401.
  useEffect(() => {
    setOriginalUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev);
      return null;
    });
    setSelectedFileName("");
    setMediaKind("image");
    setAnalysis(null);
    setSelectedFrameIndex(0);
    setIsLoading(false);
    setIsExportingPdf(false);
    setScanHistory([]);
    setIsHistoryOpen(false);
    setError("");
  }, [sessionGeneration]);

  useEffect(() => {
    if (!isLoading) {
      setScanStage(0);
      return undefined;
    }
    setScanStage(0);
    const t1 = setTimeout(() => setScanStage(1), 550);
    const t2 = setTimeout(() => setScanStage(2), 2000);
    return () => {
      clearTimeout(t1);
      clearTimeout(t2);
    };
  }, [isLoading]);

  const handleAnalyzeFile = async (file) => {
    const videoUpload = isVideoFile(file);
    // Reset stale verdict/heatmap/chart/report state as soon as a new file is chosen.
    setError("");
    setAnalysis(null);
    setSelectedFrameIndex(0);
    setMediaKind(videoUpload ? "video" : "image");
    setSelectedFileName(file.name);

    if (!videoUpload) {
      const previewUrl = URL.createObjectURL(file);
      setOriginalUrl((prev) => {
        if (prev) URL.revokeObjectURL(prev);
        return previewUrl;
      });
    } else {
      setOriginalUrl((prev) => {
        if (prev) URL.revokeObjectURL(prev);
        return null;
      });
    }

    if (videoUpload && file.size > MAX_VIDEO_BYTES) {
      const sizeMb = (file.size / (1024 * 1024)).toFixed(2);
      setError(`Video file is ${sizeMb} MB, which exceeds the 25 MB maximum size limit.`);
      return;
    }

    setIsLoading(true);
    setLoadingKind(videoUpload ? "video" : "image");

    try {
      const payload = videoUpload
        ? await analyzeVideo(file)
        : await analyzeImage(file);
      setMediaKind(videoUpload ? "video" : "image");
      setAnalysis(payload);
      setSelectedFrameIndex(0);
      loadScanHistory();
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        await handleUnauthorized();
        return;
      }
      setAnalysis(null);
      setSelectedFrameIndex(0);
      setError(
        err instanceof Error
          ? err.message
          : "Failed to connect to analysis backend at localhost:8000."
      );
    } finally {
      setIsLoading(false);
    }
  };

  const isVideoResult = mediaKind === "video" && Array.isArray(analysis?.frames);
  const activeFrame = isVideoResult
    ? analysis.frames[selectedFrameIndex] ?? analysis.frames[0]
    : null;

  const viewerOriginalUrl = isVideoResult
    ? activeFrame?.thumbnail ?? null
    : originalUrl;
  const viewerHeatmapUrl = isVideoResult
    ? activeFrame?.heatmap ?? null
    : analysis?.heatmap_image ?? null;
  const activeSpectrum = isVideoResult
    ? activeFrame?.frequency_spectrum ?? null
    : analysis?.frequency_spectrum ?? null;

  const frameLabel = activeFrame
    ? `Frame #${selectedFrameIndex + 1} of ${analysis.frames.length} | ${activeFrame.timestamp} | Score: ${activeFrame.score.toFixed(2)}%`
    : null;

  const handleDeleteScan = async (scanId) => {
    try {
      await deleteMyScan(scanId);
      setScanHistory((prev) => prev.filter((item) => item.id !== scanId));
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        await handleUnauthorized();
      }
    }
  };

  const handleDownloadPdf = async () => {
    if (!analysis || isExportingPdf) return;
    setError("");
    setIsExportingPdf(true);
    try {
      await generateForensicPdf({ analysis, originalUrl, user });
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to generate PDF report."
      );
    } finally {
      setIsExportingPdf(false);
    }
  };

  if (pathname.replace(/\/+$/, "") === "/privacy") {
    return <PrivacyPolicy onBack={() => navigateTo("/")} user={user} />;
  }

  if (authLoading) {
    return (
      <div className="bg-cyber-grid flex min-h-screen items-center justify-center px-4 text-[var(--text-primary)]">
        <div className="cyber-card flex items-center gap-3 rounded-2xl px-6 py-4">
          <Loader2 className="h-5 w-5 animate-spin text-[var(--accent-primary)]" />
          <span className="font-mono text-xs uppercase tracking-wider text-[var(--text-secondary)]">
            Verifying Secure Session...
          </span>
        </div>
      </div>
    );
  }

  if (!user) {
    return (
      <AuthLanding
        onLogin={login}
        onGoogleLogin={loginWithGoogle}
        onRegister={register}
        onSendPasswordReset={sendPasswordReset}
        requiresEmailVerification={requiresEmailVerification}
        pendingEmail={pendingEmail}
        onCheckVerification={refreshVerificationStatus}
        onResendVerification={resendVerification}
        onSignOutPending={logout}
        onNavigatePrivacy={() => navigateTo("/privacy")}
        statusNotice={
          accountDeletedNotice
            ? "Your account and all associated scan records have been permanently deleted."
            : ""
        }
      />
    );
  }

  return (
    <div className="bg-cyber-grid min-h-screen text-[var(--text-primary)]">
      <header className="cyber-header sticky top-0 z-20 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between gap-3 px-4 sm:px-6">
          <div className="flex shrink-0 items-center gap-3">
            <img
              src="/logo.png"
              alt="VeriScan"
              className="h-9 w-9 rounded-lg border border-[var(--border-active)] object-contain transition-all duration-150 hover:border-[var(--accent-primary)] hover:shadow-[0_0_16px_rgba(52,211,153,0.18)]"
            />
            <div className="flex items-center gap-2 whitespace-nowrap">
              <span className="font-display text-base font-semibold tracking-tight text-[var(--text-primary)]">
                VeriScan
              </span>
              <span className="hidden rounded-md border border-[var(--border-subtle)] bg-[var(--bg-base)] px-2 py-0.5 text-[11px] font-medium tracking-[0.04em] text-[var(--text-secondary)] sm:inline-block">
                Forensic Lab
              </span>
            </div>
          </div>

          <nav className="hidden items-center gap-4 whitespace-nowrap text-xs font-medium text-[var(--text-secondary)] 2xl:flex">
            <span className="rounded-lg border border-[var(--accent-primary)]/40 bg-[var(--accent-primary-muted)] px-2.5 py-1 text-[var(--accent-primary)]">
              Image &amp; Video Detector
            </span>
            <span>ELA Overlay</span>
            <span>Temporal Strip</span>
            <span>2D FFT Spectrum</span>
          </nav>

          <div className="flex shrink-0 items-center gap-2.5">
            <button
              type="button"
              onClick={() => {
                const el = document.getElementById("desktop-guard-companion");
                if (el) el.scrollIntoView({ behavior: "smooth", block: "center" });
              }}
              className="hidden cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-xl border border-[var(--accent-primary)]/45 bg-[var(--accent-primary-muted)] px-3 py-2 text-xs font-semibold text-[var(--accent-primary)] shadow-[0_0_16px_rgba(52,211,153,0.16)] transition-all duration-150 hover:border-[var(--accent-primary)] hover:bg-[var(--accent-primary)]/20 xl:inline-flex"
            >
              <Monitor className="h-3.5 w-3.5 shrink-0" />
              <span>Desktop Guard (.exe)</span>
              <span className="rounded border border-[var(--accent-primary)]/40 bg-[var(--bg-base)] px-1.5 py-0.5 font-mono text-[9px] uppercase tracking-wider text-[var(--accent-primary)]">
                Win
              </span>
            </button>

            <button
              type="button"
              onClick={() => setIsHistoryOpen(true)}
              className="cyber-btn-secondary inline-flex cursor-pointer items-center gap-2 whitespace-nowrap rounded-xl px-3 py-2 text-xs font-medium"
            >
              <History className="h-3.5 w-3.5 text-[var(--accent-primary)]" />
              <span className="hidden sm:inline">My Scan History</span>
              <span className="rounded-full border border-[var(--accent-primary)]/35 bg-[var(--accent-primary-muted)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--accent-primary)]">
                {scanHistory.length}
              </span>
            </button>

            <ReactiveButton
              type="button"
              disabled={!analysis || isLoading || isExportingPdf}
              onClick={handleDownloadPdf}
              title={
                analysis
                  ? "Export Forensic Authenticity Report as PDF"
                  : "Run an image or video scan first"
              }
              className={`inline-flex items-center gap-2 whitespace-nowrap rounded-xl px-3.5 py-2 text-xs font-semibold transition-colors ${
                analysis && !isLoading
                  ? "cyber-btn-primary cursor-pointer"
                  : "cursor-not-allowed border border-[var(--border-subtle)] bg-[var(--bg-base)] text-[var(--text-muted)]"
              }`}
            >
              {isExportingPdf ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <FileDown className="h-3.5 w-3.5" />
              )}
              <span className="hidden md:inline">
                {isExportingPdf
                  ? "Generating PDF..."
                  : "Download Forensic Report (PDF)"}
              </span>
              <span className="md:hidden">PDF</span>
            </ReactiveButton>

            <button
              type="button"
              onClick={() => setIsProfileOpen(true)}
              title="Open Account Profile & Settings"
              className="flex cursor-pointer items-center gap-2 whitespace-nowrap rounded-full border border-[var(--border-subtle)] bg-[var(--bg-base)] px-3 py-1.5 text-xs text-[var(--text-primary)] transition-colors hover:border-[var(--border-active)] hover:bg-[var(--bg-surface-hover)]"
            >
              {user.photo_url ? (
                <img
                  src={user.photo_url}
                  alt={user.full_name}
                  referrerPolicy="no-referrer"
                  className="h-4 w-4 shrink-0 rounded-full object-cover"
                />
              ) : (
                <UserCheck className="h-3.5 w-3.5 shrink-0 text-[var(--accent-primary)]" />
              )}
              <span className="max-w-[120px] truncate">{user.full_name}</span>
            </button>

            <button
              type="button"
              onClick={logout}
              className="cyber-btn-secondary inline-flex cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-xl px-3 py-2 text-xs font-medium hover:border-[#F43F5E]/40 hover:bg-[#F43F5E]/14 hover:text-[#F43F5E]"
            >
              <LogOut className="h-3.5 w-3.5" />
              <span>Sign Out</span>
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-8 sm:px-6">
        <div className="mx-auto mb-8 max-w-2xl text-center">
          <p className="text-xs font-medium tracking-[0.04em] text-[var(--accent-primary)]">
            Image &amp; Video Forensics · Spatial &amp; Spectral Inspection
          </p>
          <p className="mt-2 text-sm leading-relaxed text-[var(--text-secondary)] sm:text-[15px]">
            Analyze images and short videos for synthetic manipulation using
            dual-model neural detection, Error Level Analysis overlays, and 2D
            Fast Fourier Transform profiling.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          <div className="flex flex-col gap-5 lg:col-span-5">
            <UploadPanel
              onFileSelect={handleAnalyzeFile}
              isLoading={isLoading}
              loadingKind={loadingKind}
              scanStage={scanStage}
              error={error}
              selectedFileName={selectedFileName}
            />
            <VerdictCard
              verdict={analysis?.verdict}
              verdictTier={analysis?.verdict_tier}
              syntheticProbability={analysis?.synthetic_probability}
              manipulationType={analysis?.manipulation_type}
              averageFakeScore={analysis?.average_fake_score}
              highestFakeScore={analysis?.highest_fake_score}
              signalBreakdown={analysis?.signal_breakdown}
              simpleChecks={analysis?.simple_checks}
              forensicSummary={analysis?.forensic_summary}
              spectrumSummary={activeSpectrum?.summary}
              processingMs={analysis?.processing_ms}
              isVideo={isVideoResult}
              isLoading={isLoading}
              onDownloadPdf={handleDownloadPdf}
              isExportingPdf={isExportingPdf}
            />
          </div>

          <div className="flex flex-col gap-4 lg:col-span-7">
            <ImageCompareViewer
              originalUrl={viewerOriginalUrl}
              heatmapUrl={viewerHeatmapUrl}
              frameLabel={frameLabel}
              isLoading={isLoading}
            />
            {isVideoResult && (
              <TemporalAnalysisStrip
                frames={analysis.frames}
                selectedIndex={selectedFrameIndex}
                onSelectFrame={setSelectedFrameIndex}
              />
            )}
          </div>
        </div>

        <div className="mt-5 grid grid-cols-1 gap-5 lg:grid-cols-2">
          <FrequencyChart frequencySpectrum={activeSpectrum} />
          <FileDetailsPanel fileDetails={analysis?.file_details} />
        </div>

        <DesktopGuardCard className="mt-5" />
      </main>

      <footer className="cyber-footer py-4 text-xs">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 sm:px-6">
          <div className="flex items-center gap-2 text-[var(--text-secondary)]">
            <img
              src="/logo.png"
              alt="VeriScan"
              className="h-5 w-5 rounded-md border border-[var(--border-subtle)] object-contain"
            />
            <span>VeriScan Forensics</span>
          </div>
          <div className="flex items-center gap-4">
            <button
              type="button"
              onClick={() => setActiveLegalDoc("terms")}
              className="cursor-pointer transition-colors hover:text-[var(--accent-primary)]"
            >
              Terms of Service
            </button>
            <a
              href="/privacy"
              onClick={(event) => {
                event.preventDefault();
                navigateTo("/privacy");
              }}
              className="cursor-pointer transition-colors hover:text-[var(--accent-primary)]"
            >
              Privacy Policy
            </a>
            <button
              type="button"
              onClick={() => setActiveLegalDoc("cookies")}
              className="cursor-pointer transition-colors hover:text-[var(--accent-primary)]"
            >
              Cookie Notice
            </button>
          </div>
        </div>
      </footer>

      <ScanHistoryDrawer
        isOpen={isHistoryOpen}
        onClose={() => setIsHistoryOpen(false)}
        scans={scanHistory}
        isLoading={isHistoryLoading}
        onRefresh={loadScanHistory}
        onDelete={handleDeleteScan}
      />

      <ProfileModal
        isOpen={isProfileOpen}
        user={user}
        onClose={() => setIsProfileOpen(false)}
        onOpenHistory={() => setIsHistoryOpen(true)}
        onNavigatePrivacy={() => navigateTo("/privacy")}
        onSignOut={logout}
        onDeleteAccount={deleteAccount}
        onUnauthorized={handleUnauthorized}
        onAccountDeleted={() => {
          setIsProfileOpen(false);
          setAccountDeletedNotice(true);
        }}
      />

      <LegalModal activeDoc={activeLegalDoc} onClose={() => setActiveLegalDoc(null)} />
    </div>
  );
}
