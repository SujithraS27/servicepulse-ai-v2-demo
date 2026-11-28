import type {
  CustomerDetailResponse,
  CustomerListResponse,
  HealthResponse,
} from "../types/api";

const API_BASE = import.meta.env.VITE_API_BASE ?? "/api/v2";

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      if (err?.detail) msg = String(err.detail);
    } catch {
      // ignore non-json error body
    }
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => fetchJson<HealthResponse>("/health"),
  customers: (params: Record<string, string | number | undefined>) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "" && v !== "all") {
        qs.set(k, String(v));
      }
    });
    return fetchJson<CustomerListResponse>(`/customers?${qs.toString()}`);
  },
  customerDetail: (id: number) => fetchJson<CustomerDetailResponse>(`/customers/${id}`),
  post: <T>(path: string, body: unknown) =>
    fetchJson<T>(path, { method: "POST", body: JSON.stringify(body) }),
  get: <T>(path: string) => fetchJson<T>(path),
};
