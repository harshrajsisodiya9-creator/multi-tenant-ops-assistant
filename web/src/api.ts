import type {
  AgentResponse,
  CustomerSnapshot,
  ResumeResponse,
  TenantOverview,
  TenantSummary,
} from "./types";

const API_BASE = import.meta.env.VITE_API_BASE ?? "/api";

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
    public code?: string,
  ) {
    super(message);
  }
}

function detailCode(detail: unknown): string | undefined {
  if (typeof detail === "object" && detail && "code" in detail) {
    return String((detail as { code: unknown }).code);
  }
  return undefined;
}

function describeDetail(detail: unknown, fallback: string): string {
  if (!detail) return fallback;
  if (typeof detail === "string") return detail;
  if (typeof detail === "object" && detail && "message" in detail) {
    return String((detail as { message: unknown }).message);
  }
  return JSON.stringify(detail);
}

async function request<T>(
  path: string,
  { apiKey, token, body, method = body ? "POST" : "GET", signal }: {
    apiKey?: string;
    token?: string;
    body?: unknown;
    method?: string;
    signal?: AbortSignal;
  } = {},
): Promise<T> {
  const headers: Record<string, string> = {};
  if (body !== undefined) headers["Content-Type"] = "application/json";
  if (apiKey) headers["X-API-Key"] = apiKey;
  if (token) headers["Authorization"] = `Bearer ${token}`;

  let resp: Response;
  try {
    resp = await fetch(`${API_BASE}${path}`, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
    });
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new ApiError(0, "Backend unreachable. Check that the API server is running.");
  }
  if (!resp.ok) {
    const data = await resp.json().catch(() => ({}));
    throw new ApiError(resp.status, describeDetail(data.detail, resp.statusText), detailCode(data.detail));
  }
  return resp.json() as Promise<T>;
}

export const api = {
  listTenants: (signal?: AbortSignal) =>
    request<TenantSummary[]>("/dev/tenants", { signal }),

  tenantOverview: (apiKey: string, signal?: AbortSignal) =>
    request<TenantOverview>("/tenant", { apiKey, signal }),

  me: (apiKey: string, token: string, signal?: AbortSignal) =>
    request<CustomerSnapshot>("/me", { apiKey, token, signal }),

  // The API key is ignored in dev but required when the backend runs in prod with the demo console enabled.
  mintToken: (apiKey: string, tenantId: string, customerId: string, role?: "reviewer") =>
    request<{ token: string }>("/dev/token", {
      apiKey,
      body: { tenant_id: tenantId, customer_id: customerId, role, expires_minutes: 60 },
    }).then((r) => r.token),

  sendMessage: (apiKey: string, token: string, message: string, threadId: string | null) =>
    request<AgentResponse>("/agent", {
      apiKey,
      token,
      body: threadId ? { message, thread_id: threadId } : { message },
    }),

  resume: (
    apiKey: string,
    reviewerToken: string,
    threadId: string,
    decisions: { index: number; action: "approve" | "deny" }[],
  ) =>
    request<ResumeResponse>("/agent/resume", {
      apiKey,
      token: reviewerToken,
      body: { thread_id: threadId, decisions },
    }),
};
