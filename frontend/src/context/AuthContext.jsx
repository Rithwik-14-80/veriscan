import { createContext, useCallback, useContext, useEffect, useState } from "react";
import {
  createUserWithEmailAndPassword,
  onAuthStateChanged,
  sendEmailVerification,
  sendPasswordResetEmail,
  signInWithEmailAndPassword,
  signInWithPopup,
  signOut,
  updateProfile,
} from "firebase/auth";
import { auth, googleProvider } from "../services/firebase.js";
import { fetchCurrentUser, revokeBackendSession } from "../services/api.js";

const AuthContext = createContext(null);

function mapFirebaseAuthError(error) {
  const code = error?.code || "";
  switch (code) {
    case "auth/invalid-credential":
    case "auth/wrong-password":
    case "auth/user-not-found":
      return "Invalid email or password.";
    case "auth/email-already-in-use":
      return "An account with this email already exists.";
    case "auth/weak-password":
      return "Password must be at least 8 characters long.";
    case "auth/invalid-email":
      return "Please enter a valid email address.";
    case "auth/too-many-requests":
      return "Too many attempts. Please wait a moment and try again.";
    case "auth/popup-closed-by-user":
      return "Google sign-in popup was closed before completing.";
    case "auth/popup-blocked":
      return "Popup was blocked by the browser. Please allow popups for localhost:5173.";
    case "auth/network-request-failed":
      return "Network error contacting Firebase Authentication.";
    default:
      return error instanceof Error ? error.message : "Authentication failed.";
  }
}

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [pendingEmail, setPendingEmail] = useState("");
  const [requiresEmailVerification, setRequiresEmailVerification] = useState(false);
  const [loading, setLoading] = useState(true);
  const [sessionGeneration, setSessionGeneration] = useState(0);

  const syncVerifiedUser = useCallback(async (firebaseUser, forceRefresh = false) => {
    try {
      const profile = await fetchCurrentUser(forceRefresh);
      setUser({
        uid: firebaseUser.uid,
        id: profile.id || firebaseUser.uid,
        full_name:
          profile.full_name ||
          firebaseUser.displayName ||
          (firebaseUser.email ? firebaseUser.email.split("@")[0] : "VeriScan Operator"),
        email: profile.email || firebaseUser.email || "",
        emailVerified: true,
      });
      setPendingEmail("");
      setRequiresEmailVerification(false);
    } catch {
      // Fallback to verified Firebase profile if backend sync momentarily fails,
      // while backend calls continue enforcing token + email_verified verification.
      setUser({
        uid: firebaseUser.uid,
        id: firebaseUser.uid,
        full_name:
          firebaseUser.displayName ||
          (firebaseUser.email ? firebaseUser.email.split("@")[0] : "VeriScan Operator"),
        email: firebaseUser.email || "",
        emailVerified: true,
      });
      setPendingEmail("");
      setRequiresEmailVerification(false);
    }
  }, []);

  const clearSessionState = useCallback(async () => {
    try {
      if (auth.currentUser?.emailVerified) {
        await revokeBackendSession();
      }
    } catch {
      // Ignore network/revocation errors during sign-out cleanup.
    }
    try {
      await signOut(auth);
    } catch {
      // Ignore sign-out errors so client memory still clears immediately.
    } finally {
      setUser(null);
      setPendingEmail("");
      setRequiresEmailVerification(false);
      setSessionGeneration((prev) => prev + 1);
    }
  }, []);

  useEffect(() => {
    const unsubscribe = onAuthStateChanged(auth, async (firebaseUser) => {
      if (!firebaseUser) {
        setUser(null);
        setPendingEmail("");
        setRequiresEmailVerification(false);
        setLoading(false);
        return;
      }

      if (!firebaseUser.emailVerified) {
        setUser(null);
        setPendingEmail(firebaseUser.email || "");
        setRequiresEmailVerification(true);
        setLoading(false);
        return;
      }

      await syncVerifiedUser(firebaseUser, false);
      setLoading(false);
    });

    return () => unsubscribe();
  }, [syncVerifiedUser]);

  const login = useCallback(async ({ email, password }) => {
    try {
      const cred = await signInWithEmailAndPassword(auth, email, password);
      if (!cred.user.emailVerified) {
        setUser(null);
        setPendingEmail(cred.user.email || email);
        setRequiresEmailVerification(true);
      }
      return cred.user;
    } catch (error) {
      throw new Error(mapFirebaseAuthError(error));
    }
  }, []);

  const loginWithGoogle = useCallback(async () => {
    try {
      const cred = await signInWithPopup(auth, googleProvider);
      return cred.user;
    } catch (error) {
      throw new Error(mapFirebaseAuthError(error));
    }
  }, []);

  const register = useCallback(async ({ full_name, email, password }) => {
    try {
      const cred = await createUserWithEmailAndPassword(auth, email, password);
      await updateProfile(cred.user, { displayName: full_name });
      await sendEmailVerification(cred.user);
      setUser(null);
      setPendingEmail(cred.user.email || email);
      setRequiresEmailVerification(true);
      return cred.user;
    } catch (error) {
      throw new Error(mapFirebaseAuthError(error));
    }
  }, []);

  const sendPasswordReset = useCallback(async (email) => {
    try {
      await sendPasswordResetEmail(auth, email);
    } catch (error) {
      throw new Error(mapFirebaseAuthError(error));
    }
  }, []);

  const resendVerification = useCallback(async () => {
    if (!auth.currentUser) {
      throw new Error("No pending account session found. Please sign in again.");
    }
    try {
      await sendEmailVerification(auth.currentUser);
    } catch (error) {
      throw new Error(mapFirebaseAuthError(error));
    }
  }, []);

  const refreshVerificationStatus = useCallback(async () => {
    if (!auth.currentUser) {
      throw new Error("No active session found. Please sign in again.");
    }
    await auth.currentUser.reload();
    const refreshed = auth.currentUser;
    if (!refreshed || !refreshed.emailVerified) {
      throw new Error(
        "Email is not verified yet. Please click the verification link in your inbox first."
      );
    }
    await refreshed.getIdToken(true);
    await syncVerifiedUser(refreshed, true);
  }, [syncVerifiedUser]);

  const logout = useCallback(async () => {
    await clearSessionState();
  }, [clearSessionState]);

  const handleUnauthorized = useCallback(async () => {
    await clearSessionState();
  }, [clearSessionState]);

  return (
    <AuthContext.Provider
      value={{
        user,
        pendingEmail,
        requiresEmailVerification,
        loading,
        sessionGeneration,
        login,
        loginWithGoogle,
        register,
        sendPasswordReset,
        resendVerification,
        refreshVerificationStatus,
        logout,
        handleUnauthorized,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const context = useContext(AuthContext);
  if (!context) {
    throw new Error("useAuth must be used within an AuthProvider.");
  }
  return context;
}
