import { getUiPageUrl, sessionLogoutCall } from "@/components/networking";
import { clearTokenCookies } from "@/utils/cookieUtils";
import { clearStoredReturnUrl } from "@/utils/returnUrlUtils";
import useProxySettings from "@/app/(dashboard)/hooks/proxySettings/useProxySettings";
import {
  readWorkerSessions,
  readWorkerStorage,
  SELECTED_WORKER_KEY,
  workerSessionRequest,
  WORKER_URL_KEY,
  writeWorkerSessions,
  writeWorkerStorage,
} from "@/utils/workerSessions";

/**
 * Revokes the session key server-side, then clears client state. Exported for
 * flows that navigate somewhere other than PROXY_LOGOUT_URL (forced password
 * reset). The server call must happen BEFORE the cookies are
 * cleared (the token authenticates it) and is best-effort: local logout must
 * still complete when the server is unreachable.
 */
export async function revokeSessionAndClearClientState(accessToken: string | null): Promise<void> {
  const sessions = readWorkerSessions();
  const activeUrl = readWorkerStorage(WORKER_URL_KEY);
  writeWorkerSessions(new Map());
  if (!activeUrl && accessToken) {
    try {
      await sessionLogoutCall(accessToken);
    } catch {
      // Best-effort: the key still expires server-side at its session TTL.
    }
  }
  await Promise.all([...sessions.values()].map((session) => workerSessionRequest(session, "logout")));
  clearTokenCookies();
  clearStoredReturnUrl();
  writeWorkerStorage(SELECTED_WORKER_KEY, null);
  writeWorkerStorage(WORKER_URL_KEY, null);
  localStorage.removeItem(SELECTED_WORKER_KEY);
  localStorage.removeItem(WORKER_URL_KEY);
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
