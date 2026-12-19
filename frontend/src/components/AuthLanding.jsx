import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { LockKeyhole, Monitor } from "lucide-react";
import { checkApiHealth } from "../services/api.js";
import Forensic3DBackground from "./Forensic3DBackground.jsx";
import ForensicShowcase from "./ForensicShowcase.jsx";
import TiltCard3D from "./TiltCard3D.jsx";
import LoginForm from "./LoginForm.jsx";
import RegisterForm from "./RegisterForm.jsx";
import VerifyEmailCard from "./VerifyEmailCard.jsx";
import LegalModal from "./LegalModal.jsx";
import DesktopGuardCard from "./DesktopGuardCard.jsx";

export default function AuthLanding({
  onLogin,
  onGoogleLogin,
  onRegister,
  onSendPasswordReset,
  requiresEmailVerification,
  pendingEmail,
  onCheckVerification,
  onResendVerification,
  onSignOutPending,
  onNavigatePrivacy,
  statusNotice,
}) {
  const [authTab, setAuthTab] = useState("login");
  const [apiStatus, setApiStatus] = useState("checking");
  const [activeLegalDoc, setActiveLegalDoc] = useState(null);

  useEffect(() => {
    let active = true;
    async function pollHealth() {
      try {
        const res = await checkApiHealth();
        if (active) {
          setApiStatus(res?.status === "ok" && res?.model_ready ? "online" : "degraded");
        }
      } catch {
        if (active) {
          setApiStatus("offline");
        }
      }
    }
    pollHealth();
    const handleScrollToDesktopGuard = () => {
    const el = document.getElementById("desktop-guard-companion");
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  };

  return () => {
      active = false;
    };
  }, []);

  const handleAnchorSwitch = (tab) => {
    setAuthTab(tab);
    const el = document.getElementById("auth-card");
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  };

  const handleScrollToDesktopGuard = () => {
    const el = document.getElementById("desktop-guard-companion");
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  };

  return (
    <div className="bg-cyber-grid relative flex min-h-screen flex-col overflow-x-hidden text-[var(--text-primary)]">
      <Forensic3DBackground />

      {/* Minimalist Glass Header */}
      <header className="cyber-header sticky top-0 z-30 backdrop-blur-xl">
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between gap-3 px-4 sm:px-6">
          <div className="flex items-center gap-3">
            <img
              src="/logo.png"
              alt="VeriScan"
              className="h-9 w-9 rounded-lg border border-[var(--border-active)] object-contain transition-all duration-150 hover:border-[var(--accent-primary)] hover:shadow-[0_0_16px_rgba(52,211,153,0.18)]"
            />
            <div className="flex items-center gap-2">
              <span className="font-display text-base font-semibold tracking-tight text-[var(--text-primary)]">
                VeriScan
              </span>
              <span className="hidden rounded-md border border-[var(--border-subtle)] bg-[var(--bg-base)] px-2 py-0.5 text-[11px] font-medium tracking-[0.04em] text-[var(--text-secondary)] sm:inline-block">
                Forensic Lab
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2 sm:gap-3">
            <button
              type="button"
              onClick={handleScrollToDesktopGuard}
              className="hidden h-9 cursor-pointer items-center gap-1.5 rounded-xl border border-[var(--accent-primary)]/45 bg-[var(--accent-primary-muted)] px-3 text-xs font-semibold text-[var(--accent-primary)] shadow-[0_0_16px_rgba(52,211,153,0.16)] transition-all duration-150 hover:border-[var(--accent-primary)] hover:bg-[var(--accent-primary)]/20 md:inline-flex"
            >
              <Monitor className="h-3.5 w-3.5 shrink-0" />
              <span>Desktop Guard (.exe)</span>
              <span className="rounded border border-[var(--accent-primary)]/40 bg-[var(--bg-base)] px-1.5 py-0.5 font-mono text-[9px] uppercase tracking-wider text-[var(--accent-primary)]">
                Win
              </span>
            </button>

            <div
              className={`flex h-9 items-center gap-2 rounded-full border px-3 text-xs font-medium ${
                apiStatus === "online"
                  ? "border-[#34D399]/35 bg-[#34D399]/14 text-[#34D399]"
                  : apiStatus === "offline"
                    ? "border-[#F43F5E]/35 bg-[#F43F5E]/14 text-[#F43F5E]"
                    : "border-[#FBBF24]/35 bg-[#FBBF24]/14 text-[#FBBF24]"
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  apiStatus === "online"
                    ? "bg-[#34D399]"
                    : apiStatus === "offline"
                      ? "bg-[#F43F5E]"
                      : "bg-[#FBBF24]"
                }`}
              />
              <span>
                API: {apiStatus === "online" ? "Online" : apiStatus === "offline" ? "Offline" : "Checking"}
              </span>
            </div>

            {!requiresEmailVerification && (
              <>
                <button
                  type="button"
                  onClick={() => handleAnchorSwitch("login")}
                  className={`hidden h-9 cursor-pointer items-center rounded-xl px-3 text-xs font-medium transition-colors duration-150 sm:inline-flex ${
                    authTab === "login"
                      ? "border border-[var(--accent-primary)]/35 bg-[var(--accent-primary-muted)] text-[var(--accent-primary)]"
                      : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  Sign In
                </button>
                <button
                  type="button"
                  onClick={() => handleAnchorSwitch("register")}
                  className="cyber-btn-primary inline-flex h-9 cursor-pointer items-center rounded-xl px-3.5 text-xs font-semibold"
                >
                  Create Account
                </button>
              </>
            )}
          </div>
        </div>
      </header>

      <main className="relative z-10 mx-auto w-full max-w-7xl flex-1 px-4 pt-10 pb-12 sm:px-6 lg:pt-12">
        {/* Hero Headline & Tagline */}
        <motion.div
          initial={{ opacity: 0, y: 14 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.45, ease: "easeOut" }}
          className="mx-auto mb-10 max-w-3xl text-center"
        >
          <div className="mb-4 inline-flex items-center gap-2 rounded-full border border-[var(--accent-primary)]/30 bg-[var(--accent-primary-muted)] px-3.5 py-1.5 text-xs font-medium tracking-[0.04em] text-[var(--accent-primary)]">
            <span className="h-1.5 w-1.5 rounded-full bg-[var(--accent-primary)]" />
            <span>Dual-Model Neural Forensics · Video Temporal Scan · C2PA Provenance</span>
          </div>

          <h1 className="font-display text-4xl font-bold tracking-[-0.025em] text-[var(--text-primary)] sm:text-5xl lg:text-6xl">
            AI Deepfake{" "}
            <span className="inline-block bg-gradient-to-r from-[#34D399] to-[#22D3EE] bg-clip-text pr-2 font-semibold italic text-transparent">
              Detector
            </span>
          </h1>

          <p className="mx-auto mt-4 max-w-2xl text-[15px] leading-relaxed text-[var(--text-secondary)]">
            Verify images and short videos in seconds — detect face swaps,
            AI-generated portraits, background edits, and manipulated clips
            with ELA heatmaps, 2D FFT spectra, and C2PA provenance.
          </p>

          <div className="mt-4 flex flex-wrap items-center justify-center gap-2 text-xs font-medium text-[var(--text-secondary)]">
            <span className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-1">
              Images (JPG, PNG, WEBP)
            </span>
            <span className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-1">
              Short Videos (MP4, MOV, WEBM)
            </span>
            <span className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-2.5 py-1">
              Frame-by-Frame Temporal Scan
            </span>
          </div>
        </motion.div>

        {/* Balanced 2-Column Desktop Split: Showcase (Left) + 3D Auth Card (Right) */}
        <div className="grid grid-cols-1 items-start gap-7 lg:grid-cols-12">
          <div className="order-2 lg:order-1 lg:col-span-7">
            <ForensicShowcase />
          </div>

          <div className="order-1 space-y-4 lg:order-2 lg:sticky lg:top-24 lg:col-span-5">
            {statusNotice && (
              <div className="rounded-xl border border-[rgba(52,211,153,0.35)] bg-[var(--accent-primary-muted)] px-4 py-3 text-xs text-[var(--accent-primary)]">
                {statusNotice}
              </div>
            )}
            <TiltCard3D
              id="auth-card"
              maxTilt={5}
              className="cyber-glass-card rounded-2xl p-5 backdrop-blur-xl sm:p-6"
            >
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-x-8 top-0 h-px bg-gradient-to-r from-transparent via-[var(--accent-primary)]/50 to-transparent"
              />

              {requiresEmailVerification ? (
                <VerifyEmailCard
                  pendingEmail={pendingEmail}
                  onCheckVerification={onCheckVerification}
                  onResendVerification={onResendVerification}
                  onSignOut={onSignOutPending}
                />
              ) : (
                <>
                  <div className="cyber-inset mb-5 grid grid-cols-2 rounded-xl p-1">
                    {[
                      { id: "login", label: "Sign In" },
                      { id: "register", label: "Create Account" },
                    ].map((tab) => {
                      const isActive = authTab === tab.id;
                      const handleScrollToDesktopGuard = () => {
    const el = document.getElementById("desktop-guard-companion");
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  };

  return (
                        <button
                          key={tab.id}
                          type="button"
                          onClick={() => setAuthTab(tab.id)}
                          className={`relative flex h-9 cursor-pointer items-center justify-center rounded-lg text-xs font-semibold transition-colors ${
                            isActive
                              ? "text-[var(--bg-base)]"
                              : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                          }`}
                        >
                          {isActive && (
                            <motion.span
                              layoutId="auth-tab-pill"
                              transition={{ type: "spring", stiffness: 380, damping: 30 }}
                              className="absolute inset-0 rounded-lg bg-[var(--accent-primary)]"
                            />
                          )}
                          <span className="relative z-10">{tab.label}</span>
                        </button>
                      );
                    })}
                  </div>

                  <AnimatePresence mode="wait">
                    {authTab === "login" ? (
                      <LoginForm
                        key="login-form"
                        onLogin={onLogin}
                        onGoogleLogin={onGoogleLogin}
                        onSendPasswordReset={onSendPasswordReset}
                        onSwitchToRegister={() => setAuthTab("register")}
                      />
                    ) : (
                      <RegisterForm
                        key="register-form"
                        onRegister={onRegister}
                        onGoogleLogin={onGoogleLogin}
                        onOpenLegal={setActiveLegalDoc}
                        onSwitchToLogin={() => setAuthTab("login")}
                      />
                    )}
                  </AnimatePresence>
                </>
              )}

              <div className="mt-4 flex items-center justify-center gap-1.5 text-[11px] font-medium tracking-[0.02em] text-[var(--text-muted)]">
                <LockKeyhole className="h-3 w-3 text-[var(--accent-primary)]/80" />
                <span>Firebase Auth · Private per-account scan isolation</span>
              </div>
            </TiltCard3D>
          </div>
        </div>

        <DesktopGuardCard className="mt-8" />
      </main>

      <footer className="cyber-footer relative z-10 py-4 text-xs">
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
                if (onNavigatePrivacy) {
                  event.preventDefault();
                  onNavigatePrivacy();
                } else {
                  setActiveLegalDoc("privacy");
                }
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

      <LegalModal activeDoc={activeLegalDoc} onClose={() => setActiveLegalDoc(null)} />
    </div>
  );
}
