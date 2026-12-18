import { auth } from "./firebase.js";

const MODAL_PRODUCTION_API_URL =
  "https://rithwik-14-80--veriscan-backend-fastapi-app.us-east.modal.run";
const DEFAULT_API_BASE_URL = import.meta.env.PROD
  ? MODAL_PRODUCTION_API_URL
  : "http://localhost:8000";
const API_BASE_URL = (import.meta.env.VITE_API_URL || DEFAULT_API_BASE_URL).replace(
  /\/+$/,
  ""
);

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function parseErrorMessage(response) {
  try {
    const body = await response.json();
    if (typeof body?.detail === "string" && body.detail.trim()) {
      return body.detail;
    }
    if (Array.isArray(body?.detail) && body.detail[0]?.msg) {
      return body.detail[0].msg;
    }
  } catch {
    // Ignore non-JSON error responses and fall back to status message.
  }
  return `Request failed (HTTP ${response.status}).`;
}

async function getBearerHeaders(extraHeaders = {}, forceRefresh = false) {
  const currentUser = auth.currentUser;
  if (!currentUser) {
    return { ...extraHeaders };
  }
  const idToken = await currentUser.getIdToken(forceRefresh);
  return {
    ...extraHeaders,
    Authorization: `Bearer ${idToken}`,
  };
}

async function requestJson(path, options = {}, { authenticated = true, forceRefresh = false } = {}) {
  const headers = authenticated
    ? await getBearerHeaders(options.headers || {}, forceRefresh)
    : { ...(options.headers || {}) };

  let response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...options,
      headers,
      credentials: "include",
    });
  } catch {
    throw new ApiError(
      "Network or CORS error reaching the VeriScan API. Please wait a moment and try again.",
      0
    );
  }

  if (!response.ok) {
    const message = await parseErrorMessage(response);
    throw new ApiError(message, response.status);
  }

  return response.json();
}

export function checkApiHealth() {
  return requestJson("/api/health", { method: "GET" }, { authenticated: false });
}

export function fetchCurrentUser(forceRefresh = false) {
  return requestJson("/api/auth/me", { method: "GET" }, { authenticated: true, forceRefresh });
}

export function revokeBackendSession() {
  return requestJson("/api/auth/logout", { method: "POST" }, { authenticated: true });
}

export function analyzeImage(file) {
  const formData = new FormData();
  formData.append("file", file);
  return requestJson("/api/v1/analyze", {
    method: "POST",
    body: formData,
  });
}

export function analyzeVideo(file) {
  const formData = new FormData();
  formData.append("file", file);
  return requestJson("/api/analyze-video", {
    method: "POST",
    body: formData,
  });
}

export function fetchMyScans() {
  return requestJson("/api/scans", { method: "GET" });
}

export function deleteMyScan(scanId) {
  return requestJson(`/api/scans/${encodeURIComponent(scanId)}`, {
    method: "DELETE",
  });
}

export function fetchUserProfile() {
  return requestJson("/api/v1/user/profile");
}

export function deleteUserAccount() {
  return requestJson(
    "/api/v1/user/account",
    {
      method: "DELETE",
      headers: {
        "X-Confirm-Delete": "DELETE",
      },
    },
    { authenticated: true, forceRefresh: true }
  );
}
