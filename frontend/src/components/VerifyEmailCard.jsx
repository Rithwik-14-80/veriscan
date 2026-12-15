import { useEffect, useState } from "react";
import { motion } from "motion/react";
import { AlertCircle, CheckCircle2, Loader2, LogOut, MailCheck, RefreshCw } from "lucide-react";
import ReactiveButton from "./ReactiveButton.jsx";

export default function VerifyEmailCard({
  pendingEmail,
  onCheckVerification,
  onResendVerification,
  onSignOut,
}) {
  const [isChecking, setIsChecking] = useState(false);
  const [isResending, setIsResending] = useState(false);
  const [cooldown, setCooldown] = useState(0);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  useEffect(() => {
    if (cooldown <= 0) return undefined;
    const timer = setInterval(() => {
      setCooldown((prev) => (prev > 0 ? prev - 1 : 0));
    }, 1000);
    return () => clearInterval(timer);
  }, [cooldown]);

  const handleVerifyContinue = async () => {
    setError("");
    setNotice("");
    setIsChecking(true);
    try {
      await onCheckVerification();
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Email verification could not be confirmed yet."
      );
    } finally {
      setIsChecking(false);
    }
  };

  const handleResend = async () => {
    if (cooldown > 0 || isResending) return;
    setError("");
    setNotice("");
    setIsResending(true);
    try {
      await onResendVerification();
      setNotice("Verification email sent. Check your inbox and spam folder.");
      setCooldown(60);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to resend verification email."
      );
    } finally {
      setIsResending(false);
    }
  };

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className="space-y-4"
    >
      <div className="flex items-start gap-3 rounded-xl border border-[#34D399]/35 bg-[#34D399]/14 p-4">
        <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-[#34D399]/40 bg-[#34D399]/14 text-[var(--accent-primary)]">
          <MailCheck className="h-5 w-5" />
        </div>
        <div className="min-w-0">
          <h2 className="text-base font-semibold text-[var(--text-primary)]">Verify Your Email</h2>
          <p className="mt-1 text-xs leading-relaxed text-[var(--text-secondary)]">
            We sent a verification link to{" "}
            <span className="font-mono text-[var(--accent-primary)]">
              {pendingEmail || "your email address"}
            </span>
            . Click the link in your inbox, then continue below.
          </p>
        </div>
      </div>

      {notice && (
        <div className="flex items-start gap-2 rounded-xl border border-[#34D399]/40 bg-[#34D399]/14 px-3.5 py-2.5 text-xs text-[#34D399]">
          <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-[#34D399]" />
          <span>{notice}</span>
        </div>
      )}

      {error && (
        <div
          role="alert"
          className="flex items-start gap-2 rounded-xl border border-[#F43F5E]/40 bg-[#F43F5E]/14 px-3.5 py-2.5 text-xs text-[#F43F5E]"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-[#F43F5E]" />
          <span>{error}</span>
        </div>
      )}

      <div className="space-y-2.5">
        <ReactiveButton
          type="button"
          disabled={isChecking}
          onClick={handleVerifyContinue}
          className="cyber-btn-primary flex h-11 w-full cursor-pointer items-center justify-center rounded-xl px-4 text-sm font-semibold disabled:cursor-not-allowed disabled:opacity-60"
        >
          {isChecking ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin" />
              <span>Checking Verification...</span>
            </>
          ) : (
            <span>I&apos;ve Verified — Continue</span>
          )}
        </ReactiveButton>

        <button
          type="button"
          disabled={cooldown > 0 || isResending}
          onClick={handleResend}
          className="cyber-btn-secondary flex h-11 w-full cursor-pointer items-center justify-center gap-2 rounded-xl px-4 text-xs font-medium disabled:cursor-not-allowed disabled:opacity-55"
        >
          {isResending ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
          ) : (
            <RefreshCw className="h-3.5 w-3.5" />
          )}
          <span>
            {cooldown > 0
              ? `Resend Verification Link (${cooldown}s)`
              : "Resend Verification Link"}
          </span>
        </button>

        <button
          type="button"
          onClick={onSignOut}
          className="flex w-full cursor-pointer items-center justify-center gap-1.5 rounded-xl border border-[var(--border-subtle)] bg-transparent px-4 py-2 text-xs text-[var(--text-secondary)] transition-colors hover:border-[#F43F5E]/40 hover:bg-[#F43F5E]/14 hover:text-[#F43F5E]"
        >
          <LogOut className="h-3.5 w-3.5" />
          <span>Use Another Account</span>
        </button>
      </div>
    </motion.div>
  );
}
