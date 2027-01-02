import { proxyFetch } from "./controlPlaneProxy";

/**
 * The single HTTP client for the dashboard. This is the only file allowed to
 * call fetch() directly (enforced by the no-restricted-syntax lint rule and its
 * src/lib/http/** override in eslint.config.mjs).
 *
 * It is framework-agnostic on purpose (no React, no module-level singletons from
 * the component tree) so the same client can run in client components today and
 * in server components later. Everything environment-specific (base URL, auth
 * header name, the logout side effect) is injected through createApiClient.
 */

export type HttpMethod = "GET" | "POST" | "PUT" | "DELETE" | "PATCH";

export type QueryValue = string | number | boolean | null | undefined;

export type QueryParams = Record<string, QueryValue | QueryValue[]>;

export interface RequestOptions {
  /** Bearer token. When present, the auth header is set automatically. */
  accessToken?: string | null;
  /** Serialized to JSON unless `rawBody` is provided. */
  body?: unknown;
  /** Sent verbatim (FormData, Blob, pre-stringified text); disables JSON handling. */
  rawBody?: BodyInit;
  query?: QueryParams;
  headers?: Record<string, string>;
  signal?: AbortSignal;
  /** Send browser cookies with the request; needed for cookie-authenticated proxy routes. */
  credentials?: RequestCredentials;
  redirect?: RequestRedirect;
}

export class ApiError extends Error {
  readonly status: number;
  readonly body: unknown;
  /** The server's `Retry-After` delay, when it sent one. */
  readonly retryAfterMs: number | null;

  constructor(message: string, status: number, body: unknown, retryAfterMs: number | null = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.body = body;
    this.retryAfterMs = retryAfterMs;
  }
}

/** `Retry-After` as milliseconds; the header is whole seconds or an HTTP date. */
export const retryAfterMs = (headers?: Headers): number | null => {
  const header = headers?.get("retry-after");
  if (header === null || header === undefined) return null;
  const seconds = Number(header);
  if (Number.isFinite(seconds)) return Math.max(0, seconds * 1000);
  const at = Date.parse(header);
  return Number.isNaN(at) ? null : Math.max(0, at - Date.now());
};

/**
 * Best-effort extraction of a human-readable message from a proxy error body.
 * Lives here because error parsing is the client's job; networking.tsx re-exports
 * it so existing `@/components/networking` import paths keep working.
 */
const deriveDetailMessage = (detail: any): string | undefined => {
  if (Array.isArray(detail)) return detail.map((d: any) => d?.msg || JSON.stringify(d)).join("; ");
  if (typeof detail === "string") return detail;
  if (typeof detail?.error === "string") return detail.error;
  if (detail && typeof detail === "object") return detail.error?.message || detail.message;
  return undefined;
};

export const deriveErrorMessage = (errorData: any): string => {
  const detailStr = deriveDetailMessage(errorData?.detail);
  return (
    (errorData?.error &&
      (errorData.error.message || (typeof errorData.error === "string" ? errorData.error : undefined))) ||
    errorData?.message ||
    detailStr ||
    JSON.stringify(errorData)
  );
};

/**
 * The proxy serializes HTTPException details as the string form of a Python dict,
 * so a rejection reaches the UI as "{'error': 'actual message'}" (or that string
 * nested inside the JSON error envelope). Unwraps to the actual message; returns
 * the input unchanged when it does not match a known wrapper shape.
 */
export const unwrapProxyErrorMessage = (raw: string): string => {
  const trimmed = raw.trim();
  try {
    const parsed = JSON.parse(trimmed);
    if (parsed && typeof parsed === "object") {
      const derived = deriveErrorMessage(parsed);
      if (typeof derived === "string" && derived !== trimmed) {
        return unwrapProxyErrorMessage(derived);
      }
    }
  } catch {
    const pythonDictMatch = trimmed.match(/^\{'error':\s*(['"])([\s\S]*)\1\}$/);
    if (pythonDictMatch) {
      return pythonDictMatch[2];
    }
  }
  return raw;
};

export const extractProxyErrorMessage = (error: unknown): string => {
  if (error instanceof Error) {
    return unwrapProxyErrorMessage(error.message);
  }
  return unwrapProxyErrorMessage(String(error));
};

export interface ApiClientConfig {
  /** Resolves the API origin at call time (it can change at runtime). */
  getBaseUrl: () => string;
  /** Resolves the auth header name at call time. Defaults to "Authorization". */
  getAuthHeaderName?: () => string;
  /** Invoked with the derived message right before a non-2xx response throws. Fire-and-forget. */
  onError?: (message: string) => void | Promise<void>;
  /** Injectable fetch implementation; defaults to the global. */
  fetchImpl?: typeof fetch;
}

export interface ApiClient {
  request<T = any>(method: HttpMethod, path: string, options?: RequestOptions): Promise<T>;
  get<T = any>(path: string, options?: RequestOptions): Promise<T>;
  getBlob(path: string, options?: RequestOptions): Promise<Blob>;
  getText(path: string, options?: RequestOptions): Promise<string>;
  post<T = any>(path: string, options?: RequestOptions): Promise<T>;
  put<T = any>(path: string, options?: RequestOptions): Promise<T>;
  delete<T = any>(path: string, options?: RequestOptions): Promise<T>;
  patch<T = any>(path: string, options?: RequestOptions): Promise<T>;
}

const encodeQueryPair = (key: string, value: string): string => {
  if (key === "user_id") return `user_id=${encodeURIComponent(value)}`;
  return new URLSearchParams([[key, value]]).toString();
};

const appendQuery = (url: string, query: QueryParams | undefined): string => {
  if (!query) return url;
  const parts: string[] = [];
  for (const [key, value] of Object.entries(query)) {
    if (value === undefined || value === null) continue;
    const values = Array.isArray(value) ? value : [value];
    for (const item of values) {
      if (item === undefined || item === null) continue;
      parts.push(encodeQueryPair(key, String(item)));
    }
  }
  const qs = parts.join("&");
  if (!qs) return url;
  return url.includes("?") ? `${url}&${qs}` : `${url}?${qs}`;
};

export function createApiClient(config: ApiClientConfig): ApiClient {
  const { getBaseUrl, getAuthHeaderName, onError, fetchImpl } = config;
  const doFetch: typeof fetch = (input, init) => (fetchImpl ?? proxyFetch)(input, init);

  async function fetchChecked(method: HttpMethod, path: string, options: RequestOptions = {}): Promise<Response> {
    const { accessToken, body, rawBody, query, headers: extraHeaders, signal, credentials, redirect } = options;

    const url = appendQuery(`${getBaseUrl()}${path}`, query);

    const headers: Record<string, string> = { Accept: "application/json" };
    if (rawBody === undefined) {
      headers["Content-Type"] = "application/json";
    }
    if (accessToken) {
      const headerName = getAuthHeaderName ? getAuthHeaderName() : "Authorization";
      headers[headerName] = `Bearer ${accessToken}`;
    }
    if (extraHeaders) {
      Object.assign(headers, extraHeaders);
    }

    const init: RequestInit = { method, headers, signal, credentials, redirect };
    if (rawBody !== undefined) {
      init.body = rawBody;
    } else if (body !== undefined) {
      init.body = JSON.stringify(body);
    }

    const response = await doFetch(url, init);

    if (!response.ok) {
      const raw = await response.text();
      let errorBody: unknown = raw;
      let message: string;
      try {
        errorBody = JSON.parse(raw);
        message = deriveErrorMessage(errorBody);
      } catch {
        message = raw || `HTTP ${response.status}`;
      }
      onError?.(message);
      throw new ApiError(message, response.status, errorBody, retryAfterMs(response.headers));
    }

    return response;
  }

  async function request<T = any>(method: HttpMethod, path: string, options: RequestOptions = {}): Promise<T> {
    const response = await fetchChecked(method, path, options);
    const text = await response.text();
    if (!text) return undefined as T;
    try {
      return JSON.parse(text) as T;
    } catch {
      const type = response.headers.get("content-type") ?? "an unknown content type";
      throw new ApiError(`Expected JSON from ${path} but the server returned ${type}`, response.status, text);
    }
  }

  async function getBlob(path: string, options: RequestOptions = {}): Promise<Blob> {
    const response = await fetchChecked("GET", path, options);
    return response.blob();
  }

  async function getText(path: string, options: RequestOptions = {}): Promise<string> {
    const response = await fetchChecked("GET", path, options);
    return response.text();
  }

  return {
    request,
    get: (path, options) => request("GET", path, options),
    getBlob,
    getText,
    post: (path, options) => request("POST", path, options),
    put: (path, options) => request("PUT", path, options),
    delete: (path, options) => request("DELETE", path, options),
    patch: (path, options) => request("PATCH", path, options),
  };
}
