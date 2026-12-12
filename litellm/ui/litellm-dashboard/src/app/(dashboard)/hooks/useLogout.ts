import { getUiPageUrl, getWorkersForLogout, sessionLogoutCall } from "@/components/networking";
import { clearTokenCookies } from "@/utils/cookieUtils";
import { clearStoredReturnUrl } from "@/utils/returnUrlUtils";
import { reportIncompleteLogout } from "@/utils/logoutNotice";
import useProxySettings from "@/app/(dashboard)/hooks/proxySettings/useProxySettings";
import {
  getWorkerUrlForLogout,
  readWorkerSessions,
  SELECTED_WORKER_KEY,
  workerSessionRequest,
  WORKER_URL_KEY,
  writeWorkerSessions,
  writeWorkerStorage,
} from "@/utils/workerSessions";

let logoutInFlight: Promise<void> | null = null;

export function isLogoutInFlight(): boolean {
  return logoutInFlight !== null;
}

export function revokeSessionAndClearClientState(accessToken: string | null): Promise<void> {
  logoutInFlight ??= revokeAndClear(accessToken).finally(() => {
    logoutInFlight = null;
  });
  return logoutInFlight;
}

async function revokeAndClear(accessToken: string | null): Promise<void> {
  const sessions = readWorkerSessions();
  const activeUrl = getWorkerUrlForLogout();
  let revoked = true;
  try {
    const results = await Promise.all([
      revokeControlPlaneSession(activeUrl ? null : accessToken),
      revokeWorkerSessions(sessions, Boolean(activeUrl)),
    ]);
    revoked = results.every(Boolean);
  } finally {
    writeWorkerSessions(new Map());
    clearTokenCookies();
    clearStoredReturnUrl();
    writeWorkerStorage(SELECTED_WORKER_KEY, null);
    writeWorkerStorage(WORKER_URL_KEY, null);
    try {
      localStorage.removeItem(SELECTED_WORKER_KEY);
      localStorage.removeItem(WORKER_URL_KEY);
    } catch {}
  }
  if (!revoked) reportIncompleteLogout();
}

async function revokeControlPlaneSession(accessToken: string | null): Promise<boolean> {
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
): Promise<boolean> {
  const workers = sessions.size || hasActiveWorker ? await getWorkersForLogout() : [];
  if (workers === null) return false;
  const results = await Promise.all(
    [...sessions].map(([id, session]) => {
      const confirmed = workers.some((worker) => worker.worker_id === id && worker.url === session.url);
      return confirmed ? workerSessionRequest(session, "logout") : null;
    }),
  );
  return results.every((result) => result === "valid" || result === "rejected");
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
