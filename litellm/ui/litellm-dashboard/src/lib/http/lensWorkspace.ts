import { backgroundFetchClient } from "./api";
import { ApiError } from "./client";

export const LENS_UI_AUTH = "bearer-v1";
export type LensCredentials = { accessToken: string; headerName: string };
export type LensWorkspaceAvailability =
  | { state: "served"; auth: "bearer" | "cookie" }
  | { state: "unconfigured" | "unavailable" | "signedOut" | "forbidden" | "originMismatch" }
  | { state: "unsupported"; browserUrl: string };

function unavailable(error: unknown): LensWorkspaceAvailability {
  if (error instanceof ApiError) {
    if (error.status === 401) return { state: "signedOut" };
    if (error.status === 403) return { state: "forbidden" };
  }
  return { state: "unavailable" };
}

export const lensWorkspaceAvailability = async (
  url: string,
  { accessToken, headerName }: LensCredentials,
  signal: AbortSignal,
): Promise<LensWorkspaceAvailability> => {
  if (signal.aborted) return { state: "unavailable" };
  const probe = new AbortController();
  const abortProbe = () => probe.abort();
  signal.addEventListener("abort", abortProbe, { once: true });
  let timeout = setTimeout(abortProbe, 5000);
  const lensUrl = new URL(url, window.location.href);
  const splitOrigin = lensUrl.origin !== window.location.origin;
  try {
    const response = await fetch(lensUrl, {
      signal: probe.signal,
      headers: { Accept: "application/json" },
    });
    if (signal.aborted || (!response.ok && response.status !== 404)) return { state: splitOrigin ? "originMismatch" : "unavailable" };
    const sameOrigin =
      lensUrl.origin === window.location.origin &&
      new URL(response.url || lensUrl.href).origin === window.location.origin;
    const capability = response.headers.get("X-Lens-UI-Auth");
    const supportedAuth = capability === null || capability === LENS_UI_AUTH;
    clearTimeout(timeout);
    timeout = setTimeout(abortProbe, 5000);
    const { data: connection } = await backgroundFetchClient.GET("/lens/service", {
      signal: probe.signal,
      credentials: "include",
      headers: { [headerName]: `Bearer ${accessToken}` },
    });
    if (connection?.configured === false) return { state: "unconfigured" };
    if (connection?.connected !== true) return { state: splitOrigin ? "originMismatch" : "unavailable" };
    if (response.ok && sameOrigin && supportedAuth) {
      return { state: "served", auth: capability === LENS_UI_AUTH ? "bearer" : "cookie" };
    }
    return { state: "unsupported", browserUrl: connection.browser_url ?? "" };
  } catch (error) {
    const result = unavailable(error);
    return splitOrigin && result.state === "unavailable" ? { state: "originMismatch" } : result;
  } finally {
    clearTimeout(timeout);
    signal.removeEventListener("abort", abortProbe);
  }
};
