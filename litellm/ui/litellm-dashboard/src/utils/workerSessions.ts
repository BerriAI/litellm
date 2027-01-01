import { ApiError, createApiClient, type RequestOptions } from "@/lib/http/client";
import { decodeToken, isJwtExpired } from "./jwtUtils";
import { DEFAULT_PROXY_ADMIN_USER_ID } from "./sentinels";

export const SELECTED_WORKER_KEY = "litellm_selected_worker_id";
export const WORKER_URL_KEY = "litellm_worker_url";
const SESSIONS_KEY = "litellm_worker_sessions";
const ACTIVE_ONLY_SESSION_KEY = "litellm_active_worker_session";
let outgoingWorker: { token: string | null } | null = null;
let documentWorker = readWorkerSelection();
let workerRoute: "pending" | "ready" | "invalidated" = documentWorker.url ? "pending" : "ready";

function readWorkerSelection(): { id: string | null; url: string | null } {
  return { id: readWorkerStorage(SELECTED_WORKER_KEY), url: readWorkerStorage(WORKER_URL_KEY) };
}

export function adoptWorkerSelection(): void {
  if (hasDocumentWorkerSelectionChanged()) clearActiveOnlyWorkerSession();
  documentWorker = readWorkerSelection();
}

export function hasDocumentWorkerSelectionChanged(): boolean {
  const current = readWorkerSelection();
  return current.id !== documentWorker.id || current.url !== documentWorker.url;
}

export function confirmWorkerRoute(): void {
  if (workerRoute !== "invalidated") workerRoute = "ready";
}

export function invalidateWorkerRoute(): void {
  workerRoute = "invalidated";
}

export function isWorkerRouteInvalidated(): boolean {
  return workerRoute === "invalidated";
}

export function isWorkerRoutePending(): boolean {
  return workerRoute === "pending";
}

export function isWorkerNavigationPending(): boolean {
  return outgoingWorker !== null;
}

export function getWorkerSelectionForLogout(): ReturnType<typeof readWorkerSelection> {
  return outgoingWorker ? documentWorker : readWorkerSelection();
}

export function setOutgoingWorker(worker: { token: string | null } | null): void {
  outgoingWorker = worker;
}

export interface WorkerSession {
  url: string;
  token: string;
}

function parseWorkerBase(url: string): URL | null {
  try {
    return new URL(url);
  } catch {
    return null;
  }
}

function retainedSessionBase(url: string): URL | null {
  const base = parseWorkerBase(url);
  if (!base) return null;
  const loopback = ["localhost", "127.0.0.1", "[::1]"].includes(base.hostname);
  return base.protocol === "https:" || (base.protocol === "http:" && loopback) ? base : null;
}

export function canRetainWorkerSession(url: string): boolean {
  return retainedSessionBase(url) !== null;
}

export function storeActiveOnlyWorkerSession(id: string, { url, token }: WorkerSession): void {
  writeWorkerStorage(ACTIVE_ONLY_SESSION_KEY, JSON.stringify({ id, url, token }));
}

export function clearActiveOnlyWorkerSession(): void {
  writeWorkerStorage(ACTIVE_ONLY_SESSION_KEY, null);
}

function readActiveOnlyWorkerToken(id: string, url: string): string | null {
  try {
    const session = JSON.parse(readWorkerStorage(ACTIVE_ONLY_SESSION_KEY) ?? "null");
    return session?.id === id && session.url === url && typeof session.token === "string" ? session.token : null;
  } catch {
    return null;
  }
}

export function readWorkerStorage(key: string): string | null {
  try {
    return window.sessionStorage.getItem(key);
  } catch {
    return null;
  }
}

export function writeWorkerStorage(key: string, value: string | null): void {
  try {
    if (value === null) window.sessionStorage.removeItem(key);
    else window.sessionStorage.setItem(key, value);
  } catch {
    return;
  }
}

export function readWorkerSessions(): Map<string, WorkerSession> {
  try {
    const value: unknown = JSON.parse(readWorkerStorage(SESSIONS_KEY) ?? "{}");
    if (!value || typeof value !== "object" || Array.isArray(value)) return new Map();
    return new Map(
      Object.entries(value).filter(
        (entry): entry is [string, WorkerSession] =>
          typeof entry[1]?.url === "string" && typeof entry[1]?.token === "string",
      ),
    );
  } catch {
    return new Map();
  }
}

export function isSelectedWorker(id: string | null, url: string): boolean {
  return !!id && id === readWorkerStorage(SELECTED_WORKER_KEY) && url === readWorkerStorage(WORKER_URL_KEY);
}

export function getActiveWorkerToken(): string | null {
  if (workerRoute !== "ready") return null;
  if (outgoingWorker) return outgoingWorker.token;
  if (hasDocumentWorkerSelectionChanged()) return null;
  const { id, url } = documentWorker;
  if (!id || !url) return null;
  if (!canRetainWorkerSession(url)) return readActiveOnlyWorkerToken(id, url);
  const session = readWorkerSessions().get(id);
  return session?.url === url ? session.token : null;
}

export function clearActiveWorkerSession(): void {
  if (outgoingWorker) return;
  clearActiveOnlyWorkerSession();
  const id = readWorkerStorage(SELECTED_WORKER_KEY);
  const sessions = readWorkerSessions();
  const session = id ? sessions.get(id) : undefined;
  if (id && session && isSelectedWorker(id, session.url)) {
    sessions.delete(id);
    writeWorkerSessions(sessions);
  }
}

export function writeWorkerSessions(sessions: Map<string, WorkerSession>): void {
  writeWorkerStorage(SESSIONS_KEY, sessions.size ? JSON.stringify(Object.fromEntries(sessions)) : null);
}

export function getActiveOnlyWorkerLogout() {
  if (workerRoute !== "ready" || (!outgoingWorker && hasDocumentWorkerSelectionChanged())) return null;
  const { id, url } = documentWorker;
  if (!id || !url || canRetainWorkerSession(url)) return null;
  const token = outgoingWorker ? outgoingWorker.token : readActiveOnlyWorkerToken(id, url);
  const base = parseWorkerBase(url);
  if (!token || base?.protocol !== "http:") return null;
  return async (workers: readonly { worker_id: string; url: string }[]): Promise<boolean> => {
    if (!workers.some((worker) => worker.worker_id === id && worker.url === url)) return false;
    const result = await requestWorkerSession(base, token, "logout");
    return result === "valid" || result === "rejected";
  };
}

function matchesWorkerIdentity(
  user: { user_id?: unknown; user_role?: unknown } | null | undefined,
  decoded: Record<string, unknown>,
): boolean {
  if (typeof user?.user_id !== "string" || user.user_id.length === 0) return false;
  if (user.user_id === decoded.user_id) return true;
  return (
    decoded.user_id === DEFAULT_PROXY_ADMIN_USER_ID &&
    decoded.user_role === "proxy_admin" &&
    user.user_role === "proxy_admin"
  );
}

type WorkerSessionResult = "valid" | "rejected" | "forbidden" | "unavailable";

export async function workerSessionRequest(
  { url, token }: WorkerSession,
  action: "validate" | "logout",
): Promise<WorkerSessionResult> {
  const base = retainedSessionBase(url);
  if (!base) return "rejected";
  return requestWorkerSession(base, token, action);
}

async function requestWorkerSession(
  base: URL,
  token: string,
  action: "validate" | "logout",
): Promise<WorkerSessionResult> {
  const decoded = decodeToken(token);
  if (typeof decoded?.key !== "string" || (action === "validate" && isJwtExpired(token))) return "rejected";
  const controller = new AbortController();
  const deadline = setTimeout(() => controller.abort(), 3000);
  try {
    const path = action === "validate" ? "/management/v1/users/me" : "/session/logout";
    const client = createApiClient({
      getBaseUrl: () => base.href.replace(/\/+$/, ""),
      getAuthHeaderName: () => decoded.auth_header_name ?? "Authorization",
      skipWorkerRouteGuard: true,
    });
    const options: RequestOptions = {
      accessToken: decoded.key,
      credentials: "omit",
      redirect: "error",
      signal: controller.signal,
    };
    const user = await client.request<{ user_id?: unknown; user_role?: unknown }>(
      action === "validate" ? "GET" : "POST",
      path,
      options,
    );
    return action === "logout" || matchesWorkerIdentity(user, decoded) ? "valid" : "unavailable";
  } catch (error) {
    if (!(error instanceof ApiError)) return "unavailable";
    if (error.status === 401) return "rejected";
    return action === "validate" && error.status === 403 ? "forbidden" : "unavailable";
  } finally {
    clearTimeout(deadline);
  }
}
