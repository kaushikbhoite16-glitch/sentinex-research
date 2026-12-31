function resolveApiBase() {
  const raw = (import.meta.env.VITE_API_BASE_URL || "").trim();
  if (!raw) return "/api";
  const cleaned = raw.replace(/\/+$/, "");
  return cleaned.endsWith("/api") ? cleaned : `${cleaned}/api`;
}

const API_BASE = resolveApiBase();
const TOKEN_STORAGE_KEY = "sentinex_auth_token";
const USER_STORAGE_KEY = "sentinex_auth_user";

export function getStoredAuth() {
  try {
    const token = sessionStorage.getItem(TOKEN_STORAGE_KEY);
    const rawUser = sessionStorage.getItem(USER_STORAGE_KEY);
    const user = rawUser ? JSON.parse(rawUser) : null;
    return token && user ? { token, user } : null;
  } catch {
    return null;
  }
}

export function setStoredAuth(token, user) {
  sessionStorage.setItem(TOKEN_STORAGE_KEY, token);
  sessionStorage.setItem(USER_STORAGE_KEY, JSON.stringify(user));
}

export function clearStoredAuth() {
  sessionStorage.removeItem(TOKEN_STORAGE_KEY);
  sessionStorage.removeItem(USER_STORAGE_KEY);
}

async function request(path, options = {}) {
  const auth = getStoredAuth();
  const headers = {
    "Content-Type": "application/json",
    ...(options.headers || {}),
  };
  if (auth?.token) {
    headers.Authorization = `Bearer ${auth.token}`;
  }

  const res = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers,
  });

  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const errBody = await res.json();
      if (errBody?.detail) {
        detail = typeof errBody.detail === "string"
          ? errBody.detail
          : JSON.stringify(errBody.detail);
      }
    } catch {
      // keep default detail
    }
    const err = new Error(detail);
    err.status = res.status;
    throw err;
  }
  return res.json();
}

export const api = {
  getHealth: () => request("/health"),
  login: async (username, password) => {
    const res = await request("/auth/login", {
      method: "POST",
      body: JSON.stringify({ username, password }),
    });
    setStoredAuth(res.access_token, { username: res.username, role: res.role });
    return res;
  },
  logout: () => {
    clearStoredAuth();
  },
  getAuthMe: () => request("/auth/me"),
  getDashboardSummary: () => request("/dashboard/summary"),
  getDashboardAnalytics: () => request("/dashboard/analytics"),
  getTransactions: (params = {}) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && v !== "") qs.set(k, String(v));
    });
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return request(`/transactions${suffix}`);
  },
  getTransactionDetail: (txUid) => request(`/transactions/${encodeURIComponent(txUid)}`),
  submitTransaction: (payload) =>
    request("/transactions", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  predictDryRun: (payload) =>
    request("/predict", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getCustomers: () => request("/customers"),
  getCustomerBehaviour: (customerId) =>
    request(`/customers/${encodeURIComponent(customerId)}/behaviour`),
  getAlerts: (status = "ALL") =>
    request(`/alerts${status && status !== "ALL" ? `?status=${encodeURIComponent(status)}` : ""}`),
  submitFeedback: (payload) =>
    request("/feedback", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getAuditLogs: (limit = 40) => request(`/audit-logs?limit=${limit}`),
  getModelMetrics: () => request("/model/metrics"),
  getExperiments: () => request("/experiments"),
  getPaySimReport: () => request("/model/paysim"),
  getPhase5Report: () => request("/research/phase5"),
  getPhase6Report: () => request("/research/phase6"),
  retrainModel: (includeVerifiedFeedback = true) =>
    request("/model/retrain", {
      method: "POST",
      body: JSON.stringify({
        dataset_name: "synthetic_upi",
        include_verified_feedback: includeVerifiedFeedback,
      }),
    }),
  rollbackModel: (versionTag) =>
    request(`/model/rollback/${encodeURIComponent(versionTag)}`, {
      method: "POST",
    }),
};
