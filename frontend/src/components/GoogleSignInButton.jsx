import { motion } from "motion/react";
import { Loader2 } from "lucide-react";

export default function GoogleSignInButton({ onClick, disabled, isLoading }) {
  return (
    <motion.button
      type="button"
      disabled={disabled || isLoading}
      onClick={onClick}
      whileHover={disabled || isLoading ? undefined : { scale: 1.015 }}
      whileTap={disabled || isLoading ? undefined : { scale: 0.98 }}
      transition={{ type: "spring", stiffness: 420, damping: 28 }}
      className="cyber-btn-secondary flex h-11 w-full cursor-pointer items-center justify-center gap-2.5 rounded-xl px-4 text-sm font-medium disabled:cursor-not-allowed disabled:opacity-60"
    >
      {isLoading ? (
        <Loader2 className="h-4 w-4 animate-spin text-[var(--accent-primary)]" />
      ) : (
        <svg className="h-4 w-4 shrink-0" viewBox="0 0 24 24" aria-hidden="true">
          <path
            fill="#EA4335"
            d="M12 10.2v3.9h5.5c-.24 1.25-.95 2.31-2.02 3.02l3.27 2.54c1.91-1.76 3.01-4.35 3.01-7.43 0-.71-.06-1.39-.18-2.03H12z"
          />
          <path
            fill="#34A853"
            d="M12 22c2.73 0 5.02-.9 6.69-2.44l-3.27-2.54c-.91.61-2.07.98-3.42.98-2.63 0-4.86-1.77-5.66-4.16H2.96v2.61C4.62 19.75 8.05 22 12 22z"
          />
          <path
            fill="#FBBC05"
            d="M6.34 13.84A5.99 5.99 0 0 1 6.02 12c0-.64.11-1.26.32-1.84V7.55H2.96A9.99 9.99 0 0 0 2 12c0 1.61.39 3.13 1.06 4.45l3.28-2.61z"
          />
          <path
            fill="#4285F4"
            d="M12 6c1.48 0 2.81.51 3.86 1.51l2.89-2.89C17.01 3.01 14.72 2 12 2 8.05 2 4.62 4.25 2.96 7.55l3.38 2.61C7.14 7.77 9.37 6 12 6z"
          />
        </svg>
      )}
      <span>{isLoading ? "Connecting to Google..." : "Continue with Google"}</span>
    </motion.button>
  );
}
