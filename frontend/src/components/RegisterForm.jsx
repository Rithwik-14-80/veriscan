import { useState } from "react";
import { motion } from "motion/react";
import { AlertCircle, Eye, EyeOff, Loader2, Lock, Mail, User } from "lucide-react";
import GoogleSignInButton from "./GoogleSignInButton.jsx";
import ReactiveButton from "./ReactiveButton.jsx";

function evaluatePasswordStrength(password) {
  if (!password) return { score: 0, label: "", barClass: "bg-[#1C2A24]", width: "0%" };
  let score = 0;
  if (password.length >= 8) score += 1;
  if (password.length >= 12) score += 1;
  if (/[a-z]/.test(password) && /[A-Z]/.test(password)) score += 1;
  if (/\d/.test(password) && /[^a-zA-Z0-9]/.test(password)) score += 1;

  if (score <= 1) {
    return { score, label: "Weak", barClass: "bg-[#F43F5E]", width: "25%" };
  }
  if (score === 2) {
    return { score, label: "Fair", barClass: "bg-[#FBBF24]", width: "50%" };
  }
  if (score === 3) {
    return { score, label: "Good", barClass: "bg-[#22D3EE]", width: "75%" };
  }
  return { score, label: "Strong", barClass: "bg-[#34D399]", width: "100%" };
}

export default function RegisterForm({
  onRegister,
  onGoogleLogin,
  onOpenLegal,
  onSwitchToLogin,
}) {
  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [acceptedTerms, setAcceptedTerms] = useState(false);
  const [showPassword, setShowPassword] = useState(false);
  const [showConfirm, setShowConfirm] = useState(false);
  const [error, setError] = useState("");
  const [shakeTrigger, setShakeTrigger] = useState(0);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [isGoogleLoading, setIsGoogleLoading] = useState(false);

  const strength = evaluatePasswordStrength(password);

  const triggerError = (message) => {
    setError(message);
    setShakeTrigger((prev) => prev + 1);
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

  const handleSubmit = async (event) => {
    event.preventDefault();
    setError("");

    const trimmedName = fullName.trim();
    const trimmedEmail = email.trim();

    if (!trimmedName) {
      triggerError("Full name is required.");
      return;
    }
    if (!trimmedEmail || !trimmedEmail.includes("@")) {
      triggerError("Please enter a valid email address.");
      return;
    }
    if (password.length < 8) {
      triggerError("Password must be at least 8 characters long.");
      return;
    }
    if (password !== confirmPassword) {
      triggerError("Passwords do not match.");
      return;
    }
    if (!acceptedTerms) {
      triggerError("Please accept the Terms of Service and Privacy Policy to continue.");
      return;
    }

    setIsSubmitting(true);
    try {
      await onRegister({
        full_name: trimmedName,
        email: trimmedEmail,
        password,
      });
    } catch (err) {
      triggerError(err instanceof Error ? err.message : "Unable to create account.");
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <motion.div
      key={`reg-shake-${shakeTrigger}`}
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
          Create your VeriScan account
        </h2>
        <p className="mt-1 text-[13px] text-[var(--text-secondary)]">
          Verify images and videos with private per-account scan history.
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
          or register with email
        </span>
        <div className="h-px flex-1 bg-[var(--border-subtle)]" />
      </div>

      <form onSubmit={handleSubmit} className="space-y-3.5" noValidate>
        <div>
          <label
            htmlFor="register-name"
            className="mb-1.5 block text-xs font-medium text-[var(--text-secondary)]"
          >
            Full Name
          </label>
          <div className="relative">
            <User className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-[var(--text-muted)]" />
            <input
              id="register-name"
              name="full_name"
              type="text"
              autoComplete="name"
              required
              value={fullName}
              onChange={(e) => setFullName(e.target.value)}
              placeholder="Alex Rivera"
              className="cyber-input h-11 w-full rounded-xl pr-3.5 pl-10 text-sm"
            />
          </div>
        </div>

        <div>
          <label
            htmlFor="register-email"
            className="mb-1.5 block text-xs font-medium text-[var(--text-secondary)]"
          >
            Email Address
          </label>
          <div className="relative">
            <Mail className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-[var(--text-muted)]" />
            <input
              id="register-email"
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
              htmlFor="register-password"
              className="block text-xs font-medium text-[var(--text-secondary)]"
            >
              Password
            </label>
            {strength.label && (
              <span className="text-[11px] font-medium text-[var(--text-secondary)]">
                Strength: <span className="text-[var(--text-primary)]">{strength.label}</span>
              </span>
            )}
          </div>
          <div className="relative">
            <Lock className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-[var(--text-muted)]" />
            <input
              id="register-password"
              name="password"
              type={showPassword ? "text" : "password"}
              autoComplete="new-password"
              required
              minLength={8}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Minimum 8 characters"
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
          {password.length > 0 && (
            <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-[var(--border-subtle)]">
              <motion.div
                initial={{ width: 0 }}
                animate={{ width: strength.width }}
                transition={{ duration: 0.25 }}
                className={`h-full rounded-full ${strength.barClass}`}
              />
            </div>
          )}
        </div>

        <div>
          <label
            htmlFor="register-confirm-password"
            className="mb-1.5 block text-xs font-medium text-[var(--text-secondary)]"
          >
            Confirm Password
          </label>
          <div className="relative">
            <Lock className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-[var(--text-muted)]" />
            <input
              id="register-confirm-password"
              name="confirm_password"
              type={showConfirm ? "text" : "password"}
              autoComplete="new-password"
              required
              minLength={8}
              value={confirmPassword}
              onChange={(e) => setConfirmPassword(e.target.value)}
              placeholder="Re-enter your password"
              className="cyber-input h-11 w-full rounded-xl pr-10 pl-10 text-sm"
            />
            <button
              type="button"
              onClick={() => setShowConfirm((prev) => !prev)}
              aria-label={showConfirm ? "Hide confirm password" : "Show confirm password"}
              className="absolute top-1/2 right-3 -translate-y-1/2 cursor-pointer text-[var(--text-muted)] transition-colors hover:text-[var(--text-primary)]"
            >
              {showConfirm ? (
                <EyeOff className="h-4 w-4" />
              ) : (
                <Eye className="h-4 w-4" />
              )}
            </button>
          </div>
        </div>

        <label className="cyber-inset flex cursor-pointer items-start gap-2.5 rounded-xl px-3 py-2.5 text-xs leading-relaxed text-[var(--text-secondary)]">
          <input
            type="checkbox"
            checked={acceptedTerms}
            aria-label="Agree to Terms of Service, Privacy Policy, and Cookie Notice"
            onChange={(e) => setAcceptedTerms(e.target.checked)}
            className="mt-0.5 h-3.5 w-3.5 shrink-0 cursor-pointer accent-[var(--accent-primary)]"
          />
          <span>
            I agree to the{" "}
            <button
              type="button"
              onClick={() => onOpenLegal?.("terms")}
              className="cursor-pointer font-medium text-[var(--accent-primary)] underline-offset-2 hover:underline"
            >
              Terms of Service
            </button>
            ,{" "}
            <button
              type="button"
              onClick={() => onOpenLegal?.("privacy")}
              className="cursor-pointer font-medium text-[var(--accent-primary)] underline-offset-2 hover:underline"
            >
              Privacy Policy
            </button>
            , and{" "}
            <button
              type="button"
              onClick={() => onOpenLegal?.("cookies")}
              className="cursor-pointer font-medium text-[var(--accent-primary)] underline-offset-2 hover:underline"
            >
              Cookie Notice
            </button>
            .
          </span>
        </label>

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
              <span>Creating Account...</span>
            </>
          ) : (
            <span>Create Account</span>
          )}
        </ReactiveButton>
      </form>

      <div className="mt-5 border-t border-[var(--border-subtle)] pt-4 text-center text-xs text-[var(--text-secondary)]">
        <span>Already have an account? </span>
        <button
          type="button"
          onClick={onSwitchToLogin}
          className="cursor-pointer font-semibold text-[var(--accent-primary)] transition-colors hover:text-[var(--accent-primary-hover)]"
        >
          Sign In
        </button>
      </div>
    </motion.div>
  );
}
