import { useEffect, useState } from "react";
import { motion } from "motion/react";
import {
  AlertCircle,
  ArrowLeft,
  CheckCircle2,
  Eye,
  EyeOff,
  Loader2,
  Lock,
  Mail,
} from "lucide-react";
import GoogleSignInButton from "./GoogleSignInButton.jsx";
import ReactiveButton from "./ReactiveButton.jsx";

export default function LoginForm({
  onLogin,
  onGoogleLogin,
  onSendPasswordReset,
  onSwitchToRegister,
}) {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [forgotMode, setForgotMode] = useState(false);
  const [resetEmail, setResetEmail] = useState("");
  const [resetCooldown, setResetCooldown] = useState(0);
  const [resetNotice, setResetNotice] = useState("");
  const [error, setError] = useState("");
  const [shakeTrigger, setShakeTrigger] = useState(0);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [isGoogleLoading, setIsGoogleLoading] = useState(false);

  useEffect(() => {
    if (resetCooldown <= 0) return undefined;
    const timer = setInterval(() => {
      setResetCooldown((prev) => (prev > 0 ? prev - 1 : 0));
    }, 1000);
    return () => clearInterval(timer);
  }, [resetCooldown]);

  const triggerError = (message) => {
    setError(message);
    setShakeTrigger((prev) => prev + 1);
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    setError("");

    const trimmedEmail = email.trim();
    if (!trimmedEmail || !password) {
      triggerError("Please enter both your email and password.");
      return;
    }

    setIsSubmitting(true);
    try {
      await onLogin({ email: trimmedEmail, password });
    } catch (err) {
      triggerError(err instanceof Error ? err.message : "Unable to sign in.");
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleGoogle = async () => {
    setError("");
    setIsGoogleLoading(true);
    try {
      await onGoogleLogin();
    } catch (err) {
      triggerError(err instanceof Error ? err.message : "Google sign-in failed.");
    } finally {
      setIsGoogleLoading(false);
    }
  };

  const handleResetSubmit = async (event) => {
    event.preventDefault();
    if (resetCooldown > 0) return;
    setError("");
    setResetNotice("");

    const targetEmail = resetEmail.trim();
    if (!targetEmail || !targetEmail.includes("@")) {
      triggerError("Please enter a valid email address.");
      return;
    }

    setIsSubmitting(true);
    try {
      await onSendPasswordReset(targetEmail);
      setResetNotice("Password reset link sent. Check your inbox and spam folder.");
      setResetCooldown(60);
    } catch (err) {
      triggerError(
        err instanceof Error ? err.message : "Unable to send password reset email."
      );
    } finally {
      setIsSubmitting(false);
    }
  };

  if (forgotMode) {
    return (
      <motion.div
        key={`forgot-shake-${shakeTrigger}`}
        initial={shakeTrigger > 0 ? { x: 0 } : { opacity: 0, y: 8 }}
        animate={
          shakeTrigger > 0
            ? { x: [0, -8, 8, -6, 6, 0], opacity: 1, y: 0 }
            : { opacity: 1, y: 0 }
        }
        exit={{ opacity: 0, y: -8 }}
        transition={{ duration: shakeTrigger > 0 ? 0.36 : 0.22 }}
      >
        <div className="mb-5">
          <button
            type="button"
            onClick={() => {
              setForgotMode(false);
              setError("");
              setResetNotice("");
            }}
            className="mb-3 inline-flex cursor-pointer items-center gap-1.5 text-xs font-medium text-[var(--accent-primary)] transition-colors hover:text-[var(--accent-primary-hover)]"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            <span>Back to Sign In</span>
          </button>
          <h2 className="font-display text-lg font-semibold text-[var(--text-primary)]">
            Reset Password
          </h2>
          <p className="mt-1 text-[13px] text-[var(--text-secondary)]">
            Enter your email and Firebase will send a password reset link.
          </p>
        </div>

        <form onSubmit={handleResetSubmit} className="space-y-4" noValidate>
          <div>
            <label
              htmlFor="reset-email"
              className="mb-1.5 block text-xs font-medium text-[var(--text-secondary)]"
            >
              Email Address
            </label>
            <div className="relative">
              <Mail className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-[var(--text-muted)]" />
              <input
                id="reset-email"
                name="reset_email"
                type="email"
                autoComplete="email"
                required
                value={resetEmail}
                onChange={(e) => setResetEmail(e.target.value)}
                placeholder="you@example.com"
                className="cyber-input h-11 w-full rounded-xl pr-3.5 pl-10 text-sm"
              />
            </div>
          </div>

          {resetNotice && (
            <div className="flex items-start gap-2 rounded-xl border border-[#34D399]/40 bg-[#34D399]/14 px-3.5 py-2.5 text-xs text-[#34D399]">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-[#34D399]" />
              <span>{resetNotice}</span>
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

          <ReactiveButton
            type="submit"
            disabled={isSubmitting || resetCooldown > 0}
            className="cyber-btn-primary flex h-11 w-full cursor-pointer items-center justify-center rounded-xl px-4 text-sm font-semibold disabled:cursor-not-allowed disabled:opacity-60"
          >
            {isSubmitting ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                <span>Sending Reset Link...</span>
              </>
            ) : resetCooldown > 0 ? (
              <span>Resend Available in {resetCooldown}s</span>
            ) : (
              <span>Send Password Reset Link</span>
            )}
          </ReactiveButton>
        </form>
      </motion.div>
    );
  }

  return (
    <motion.div
      key={`login-shake-${shakeTrigger}`}
      initial={shakeTrigger > 0 ? { x: 0 } : { opacity: 0, y: 8 }}
      animate={
        shakeTrigger > 0
          ? { x: [0, -8, 8, -6, 6, 0], opacity: 1, y: 0 }
          : { opacity: 1, y: 0 }
      }
      exit={{ opacity: 0, y: -8 }}
      transition={{ duration: shakeTrigger > 0 ? 0.36 : 0.22 }}
    >
      <div className="mb-4">
        <h2 className="font-display text-lg font-semibold text-[var(--text-primary)]">
          Sign in to VeriScan
        </h2>
        <p className="mt-1 text-[13px] text-[var(--text-secondary)]">
          Sign in with Google or your email to verify images and videos.
        </p>
      </div>

      <GoogleSignInButton
        onClick={handleGoogle}
        disabled={isSubmitting}
        isLoading={isGoogleLoading}
      />

      <div className="my-4 flex items-center gap-3">
        <div className="h-px flex-1 bg-[var(--border-subtle)]" />
        <span className="text-xs font-medium tracking-[0.02em] text-[var(--text-secondary)]">
          or continue with email
        </span>
        <div className="h-px flex-1 bg-[var(--border-subtle)]" />
      </div>

      <form onSubmit={handleSubmit} className="space-y-4" noValidate>
        <div>
          <label
            htmlFor="login-email"
            className="mb-1.5 block text-xs font-medium text-[var(--text-secondary)]"
          >
            Email Address
          </label>
          <div className="relative">
            <Mail className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-[var(--text-muted)]" />
            <input
              id="login-email"
              name="email"
              type="email"
              autoComplete="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="you@example.com"
              className="cyber-input h-11 w-full rounded-xl pr-3.5 pl-10 text-sm"
            />
          </div>
        </div>

        <div>
          <div className="mb-1.5 flex items-center justify-between">
            <label
              htmlFor="login-password"
              className="block text-xs font-medium text-[var(--text-secondary)]"
            >
              Password
            </label>
            <button
              type="button"
              onClick={() => {
                setResetEmail(email);
                setError("");
                setResetNotice("");
                setForgotMode(true);
              }}
              className="cursor-pointer text-xs font-medium text-[var(--accent-primary)] transition-colors hover:text-[var(--accent-primary-hover)]"
            >
              Forgot Password?
            </button>
          </div>
          <div className="relative">
            <Lock className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-[var(--text-muted)]" />
            <input
              id="login-password"
              name="password"
              type={showPassword ? "text" : "password"}
              autoComplete="current-password"
              required
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Enter your password"
              className="cyber-input h-11 w-full rounded-xl pr-10 pl-10 text-sm"
            />
            <button
              type="button"
              onClick={() => setShowPassword((prev) => !prev)}
              aria-label={showPassword ? "Hide password" : "Show password"}
              className="absolute top-1/2 right-3 -translate-y-1/2 cursor-pointer text-[var(--text-muted)] transition-colors hover:text-[var(--text-primary)]"
            >
              {showPassword ? (
                <EyeOff className="h-4 w-4" />
              ) : (
                <Eye className="h-4 w-4" />
              )}
            </button>
          </div>
        </div>

        {error && (
          <div
            role="alert"
            className="flex items-start gap-2 rounded-xl border border-[#F43F5E]/40 bg-[#F43F5E]/14 px-3.5 py-2.5 text-xs text-[#F43F5E]"
          >
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-[#F43F5E]" />
            <span>{error}</span>
          </div>
        )}

        <ReactiveButton
          type="submit"
          disabled={isSubmitting || isGoogleLoading}
          className="cyber-btn-primary flex h-11 w-full cursor-pointer items-center justify-center rounded-xl px-4 text-sm font-semibold disabled:cursor-not-allowed disabled:opacity-60"
        >
          {isSubmitting ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin" />
              <span>Signing In...</span>
            </>
          ) : (
            <span>Sign In</span>
          )}
        </ReactiveButton>
      </form>

      <div className="mt-5 border-t border-[var(--border-subtle)] pt-4 text-center text-xs text-[var(--text-secondary)]">
        <span>New to VeriScan? </span>
        <button
          type="button"
          onClick={onSwitchToRegister}
          className="cursor-pointer font-semibold text-[var(--accent-primary)] transition-colors hover:text-[var(--accent-primary-hover)]"
        >
          Create an account
        </button>
      </div>
    </motion.div>
  );
}
