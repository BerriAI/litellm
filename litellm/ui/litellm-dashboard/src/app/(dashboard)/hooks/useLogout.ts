import { getUiPageUrl, getWorkersForLogout, sessionLogoutCall, switchToWorkerUrl } from "@/components/networking";
import { clearTokenCookies } from "@/utils/cookieUtils";
import { clearStoredReturnUrl } from "@/utils/returnUrlUtils";
import { reportIncompleteLogout } from "@/utils/logoutNotice";
import useProxySettings from "@/app/(dashboard)/hooks/proxySettings/useProxySettings";
import {
  getActiveOnlyWorkerLogout,
  getWorkerSelectionForLogout,
  isWorkerNavigationPending,
  readWorkerSessions,
  SELECTED_WORKER_KEY,
  setOutgoingWorker,
  workerSessionRequest,
  WORKER_URL_KEY,
  writeWorkerSessions,
  writeWorkerStorage,
} from "@/utils/workerSessions";

let logoutInFlight: { scope: "current" | "all"; promise: Promise<void> } | null = null;

export function isLogoutInFlight(): boolean {
  return logoutInFlight !== null;
}

export function revokeSessionAndClearClientState(accessToken: string | null): Promise<void> {
  if (logoutInFlight?.scope === "current") {
    return logoutInFlight.promise.then(() => revokeSessionAndClearClientState(null));
  }
  return runLogout("all", () => revokeAndClear(accessToken));
}

export function revokeCurrentSessionAndClearClientState(accessToken: string): Promise<void> {
  return runLogout("current", () => revokeCurrentAndClear(accessToken));
}

function runLogout(scope: "current" | "all", revoke: () => Promise<void>): Promise<void> {
  if (logoutInFlight) return logoutInFlight.promise;
  const promise = Promise.resolve()
    .then(revoke)
    .finally(() => {
      logoutInFlight = null;
    });
  logoutInFlight = { scope, promise };
  return promise;
}

async function revokeCurrentAndClear(accessToken: string): Promise<void> {
  const { id, url } = getWorkerSelectionForLogout();
  let revoked = false;
  try {
    if (!url) {
      revoked = await revokeSession(accessToken);
    } else if (id) {
      const session = readWorkerSessions().get(id);
      const current = session?.url === url ? new Map([[id, session]]) : new Map();
      const activeOnly = getActiveOnlyWorkerLogout();
      if (current.size || activeOnly) revoked = await revokeWorkerSessions(current, true, activeOnly);
    }
  } finally {
    const sessions = readWorkerSessions();
    if (id && sessions.get(id)?.url === url) {
      sessions.delete(id);
      writeWorkerSessions(sessions);
    }
    if (isWorkerNavigationPending()) {
      setOutgoingWorker({ token: null });
      clearTokenCookies(true);
      clearStoredReturnUrl();
    } else {
      clearClientState();
    }
  }
  if (!revoked) reportIncompleteLogout();
}

async function revokeAndClear(accessToken: string | null): Promise<void> {
  const sessions = readWorkerSessions();
  const { url: activeUrl } = getWorkerSelectionForLogout();
  let revoked = true;
  try {
    const results = await Promise.all([
      revokeSession(activeUrl ? null : accessToken),
      revokeWorkerSessions(sessions, Boolean(activeUrl)),
    ]);
    revoked = results.every(Boolean);
  } finally {
    writeWorkerSessions(new Map());
    clearClientState();
  }
  if (!revoked) reportIncompleteLogout();
}

function clearClientState(): void {
  clearTokenCookies();
  clearStoredReturnUrl();
  writeWorkerStorage(SELECTED_WORKER_KEY, null);
  writeWorkerStorage(WORKER_URL_KEY, null);
  switchToWorkerUrl(null);
  try {
    localStorage.removeItem(SELECTED_WORKER_KEY);
    localStorage.removeItem(WORKER_URL_KEY);
  } catch {}
}

async function revokeSession(accessToken: string | null): Promise<boolean> {
  if (!accessToken) return true;
  try {
    await sessionLogoutCall(accessToken);
    return true;
  } catch {
    return false;
  }
}

async function revokeWorkerSessions(
  sessions: ReturnType<typeof readWorkerSessions>,
  hasActiveWorker: boolean,
  revokeActiveOnlyWorker = getActiveOnlyWorkerLogout(),
): Promise<boolean> {
  const workers = sessions.size || hasActiveWorker ? await getWorkersForLogout() : [];
  if (workers === null) return false;
  const retained = Promise.all(
    [...sessions].map(([id, session]) => {
      const confirmed = workers.some((worker) => worker.worker_id === id && worker.url === session.url);
      return confirmed ? workerSessionRequest(session, "logout") : null;
    }),
  );
  const [activeRevoked, results] = await Promise.all([revokeActiveOnlyWorker?.(workers) ?? true, retained]);
  return activeRevoked && results.every((result) => result === "valid" || result === "rejected");
}

/**
 * Shared sign-out handler. Used by both the top navbar and the sidebar footer so
 * the two entry points can never drift on which client state gets cleared.
 */
export function useLogout(accessToken: string | null): () => void {
  const proxySettings = useProxySettings(accessToken);

  return () => {
    void revokeSessionAndClearClientState(accessToken).finally(() => {
      window.location.href = getUiPageUrl(proxySettings.PROXY_LOGOUT_URL || "");
    });
  };
}
