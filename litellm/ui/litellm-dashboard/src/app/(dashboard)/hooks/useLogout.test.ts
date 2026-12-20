import { beforeEach, describe, expect, it, vi } from "vitest";
import { showPendingLogoutNotice } from "@/utils/logoutNotice";
import {
  adoptWorkerSelection,
  getActiveWorkerToken,
  readWorkerSessions,
  SELECTED_WORKER_KEY,
  setOutgoingWorker,
  storeActiveOnlyWorkerSession,
  WORKER_URL_KEY,
  writeWorkerSessions,
} from "@/utils/workerSessions";

const sessionLogoutCall = vi.hoisted(() => vi.fn());
const getWorkersForLogout = vi.hoisted(() => vi.fn());
const clearTokenCookies = vi.hoisted(() => vi.fn());
const clearStoredReturnUrl = vi.hoisted(() => vi.fn());
const warning = vi.hoisted(() => vi.fn());

vi.mock("@/lib/toast", () => ({ toast: { warning } }));

vi.mock("@/components/networking", () => ({
  sessionLogoutCall,
  getWorkersForLogout,
  switchToWorkerUrl: vi.fn(),
}));
vi.mock("@/utils/cookieUtils", () => ({
  clearTokenCookies,
}));
vi.mock("@/utils/returnUrlUtils", () => ({
  clearStoredReturnUrl,
}));
vi.mock("@/app/(dashboard)/hooks/proxySettings/useProxySettings", () => ({
  default: vi.fn(() => ({ PROXY_LOGOUT_URL: "" })),
}));

import {
  isLogoutInFlight,
  revokeCurrentSessionAndClearClientState,
  revokeSessionAndClearClientState,
} from "./useLogout";

describe("revokeSessionAndClearClientState", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    sessionStorage.clear();
    sessionLogoutCall.mockResolvedValue({ message: "Session revoked." });
    getWorkersForLogout.mockResolvedValue([
      { worker_id: "a", url: "https://a.example" },
      { worker_id: "b", url: "https://b.example" },
    ]);
    localStorage.setItem("litellm_selected_worker_id", "w1");
    localStorage.setItem("litellm_worker_url", "https://worker.example");
  });

  it("revokes the session server-side before clearing the token cookie", async () => {
    const order: string[] = [];
    sessionLogoutCall.mockImplementation(async () => {
      order.push("revoke");
      return { message: "Session revoked." };
    });
    clearTokenCookies.mockImplementation(() => {
      order.push("clearCookies");
    });

    await revokeSessionAndClearClientState("sk-token");

    expect(sessionLogoutCall).toHaveBeenCalledWith("sk-token");
    // The cookie holds the credential that authenticates the revoke call, so
    // clearing it first would orphan the server-side key.
    expect(order).toEqual(["revoke", "clearCookies"]);
  });

  it("clears all client state", async () => {
    await revokeSessionAndClearClientState("sk-token");

    expect(clearTokenCookies).toHaveBeenCalled();
    expect(clearStoredReturnUrl).toHaveBeenCalled();
    expect(localStorage.getItem("litellm_selected_worker_id")).toBeNull();
    expect(localStorage.getItem("litellm_worker_url")).toBeNull();
  });

  it("still clears client state when the revoke call rejects", async () => {
    sessionLogoutCall.mockRejectedValue(new Error("proxy unreachable"));

    await revokeSessionAndClearClientState("sk-token");

    expect(clearTokenCookies).toHaveBeenCalled();
    expect(localStorage.getItem("litellm_selected_worker_id")).toBeNull();
  });

  it("skips the server call without a token but still clears client state", async () => {
    await revokeSessionAndClearClientState(null);

    expect(sessionLogoutCall).not.toHaveBeenCalled();
    expect(clearTokenCookies).toHaveBeenCalled();
  });

  it("revokes each retained session and the active session only at their issuing workers", async () => {
    const jwt = (key: string) => `eyJhbGciOiJIUzI1NiJ9.${btoa(JSON.stringify({ key }))}.signature`;
    const keyA = "key-a";
    const keyB = "key-b";
    sessionStorage.setItem("litellm_selected_worker_id", "b");
    sessionStorage.setItem("litellm_worker_url", "https://b.example");
    sessionStorage.setItem(
      "litellm_worker_sessions",
      JSON.stringify({
        a: { url: "https://a.example", token: jwt(keyA) },
        b: { url: "https://b.example", token: jwt(keyB) },
      }),
    );
    const fetchWorker = vi.fn(async (url: string, _options: RequestInit) =>
      Response.json({}, { status: url.includes("a.example") ? 200 : 503 }),
    );
    vi.stubGlobal("fetch", fetchWorker);
    try {
      await revokeSessionAndClearClientState(keyB);
      expect(
        fetchWorker.mock.calls.map(([url, options]) => [
          url,
          options.method,
          new Headers(options.headers).get("authorization"),
        ]),
      ).toEqual([
        ["https://a.example/session/logout", "POST", `Bearer ${keyA}`],
        ["https://b.example/session/logout", "POST", `Bearer ${keyB}`],
      ]);
      expect(sessionLogoutCall).not.toHaveBeenCalled();
      expect(sessionStorage.getItem("litellm_worker_sessions")).toBeNull();
      expect(sessionStorage.getItem("litellm_selected_worker_id")).toBeNull();
      expect(sessionStorage.getItem("litellm_worker_url")).toBeNull();
      expect(clearTokenCookies).toHaveBeenCalled();
      expect(warning).toHaveBeenCalledOnce();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it.each([
    { status: 200, registered: true, warnings: 0 },
    { status: 503, registered: true, warnings: 2 },
    { status: 200, registered: false, warnings: 2 },
  ])(
    "revokes the active-only HTTP session only at its registered worker (status: $status, registered: $registered)",
    async ({ status, registered, warnings }) => {
      const url = "http://worker.example";
      const key = "active-key";
      const token = ["e30", btoa(JSON.stringify({ key, auth_header_name: "X-Worker-Auth" })), "signature"].join(".");
      sessionStorage.setItem("litellm_selected_worker_id", "a");
      sessionStorage.setItem("litellm_worker_url", url);
      adoptWorkerSelection();
      storeActiveOnlyWorkerSession("a", { url, token });
      getWorkersForLogout.mockResolvedValue([{ worker_id: "a", url: registered ? url : "http://moved.example" }]);
      const fetchWorker = vi.fn().mockResolvedValue(Response.json({}, { status }));
      vi.stubGlobal("fetch", fetchWorker);
      try {
        await revokeSessionAndClearClientState(key);
        showPendingLogoutNotice();

        if (registered) {
          const logoutOptions = {
            method: "POST",
            headers: expect.objectContaining({ "X-Worker-Auth": `Bearer ${key}` }),
            credentials: "omit",
            redirect: "error",
          };
          expect(fetchWorker).toHaveBeenCalledExactlyOnceWith(
            `${url}/session/logout`,
            expect.objectContaining(logoutOptions),
          );
        } else {
          expect(fetchWorker).not.toHaveBeenCalled();
        }
        expect(sessionLogoutCall).not.toHaveBeenCalled();
        expect(clearTokenCookies).toHaveBeenCalledOnce();
        expect(sessionStorage.getItem("litellm_worker_url")).toBeNull();
        expect(warning).toHaveBeenCalledTimes(warnings);
      } finally {
        adoptWorkerSelection();
        vi.unstubAllGlobals();
      }
    },
  );

  it.each([
    { status: 401, warnings: 0 },
    { status: 403, warnings: 2 },
  ])("shows $warnings warnings when worker logout returns $status", async ({ status, warnings }) => {
    const url = "https://a.example";
    const key = "expired-key";
    const token = `eyJhbGciOiJIUzI1NiJ9.${btoa(JSON.stringify({ key }))}.signature`;
    sessionStorage.setItem("litellm_selected_worker_id", "a");
    sessionStorage.setItem("litellm_worker_url", url);
    sessionStorage.setItem("litellm_worker_sessions", JSON.stringify({ a: { url, token } }));
    const fetchWorker = vi.fn().mockResolvedValue(Response.json({}, { status }));
    vi.stubGlobal("fetch", fetchWorker);
    try {
      await revokeSessionAndClearClientState(key);
      showPendingLogoutNotice();

      expect(fetchWorker).toHaveBeenCalledExactlyOnceWith(
        `${url}/session/logout`,
        expect.objectContaining({ method: "POST" }),
      );
      expect(sessionStorage.getItem("litellm_worker_sessions")).toBeNull();
      expect(warning).toHaveBeenCalledTimes(warnings);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("does not send retained credentials to removed or moved workers", async () => {
    const jwt = (key: string) => `eyJhbGciOiJIUzI1NiJ9.${btoa(JSON.stringify({ key }))}.signature`;
    const currentUrl = "https://current.example";
    const removedUrl = "https://removed.example";
    const oldUrl = "https://old.example";
    getWorkersForLogout.mockResolvedValue([
      { worker_id: "current", url: currentUrl },
      { worker_id: "moved", url: "https://new.example" },
      { worker_id: "different-id", url: removedUrl },
    ]);
    sessionStorage.setItem("litellm_selected_worker_id", "current");
    sessionStorage.setItem("litellm_worker_url", currentUrl);
    sessionStorage.setItem(
      "litellm_worker_sessions",
      JSON.stringify({
        current: { url: currentUrl, token: jwt("current-key") },
        moved: { url: oldUrl, token: jwt("moved-key") },
        removed: { url: removedUrl, token: jwt("removed-key") },
      }),
    );
    const fetchWorker = vi.fn(async () => Response.json({}));
    vi.stubGlobal("fetch", fetchWorker);
    try {
      await revokeSessionAndClearClientState("current-key");

      expect(fetchWorker).toHaveBeenCalledExactlyOnceWith(
        `${currentUrl}/session/logout`,
        expect.objectContaining({ method: "POST" }),
      );
      expect(sessionStorage.getItem("litellm_worker_sessions")).toBeNull();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("shares the in-flight revocation across repeated logout attempts", async () => {
    const url = "https://a.example";
    const key = "active-key";
    const token = ["e30", btoa(JSON.stringify({ key })), "signature"].join(".");
    sessionStorage.setItem("litellm_selected_worker_id", "a");
    sessionStorage.setItem("litellm_worker_url", url);
    sessionStorage.setItem("litellm_worker_sessions", JSON.stringify({ a: { token, url } }));
    const discovery = Promise.withResolvers<{ worker_id: string; url: string }[]>();
    getWorkersForLogout.mockReturnValue(discovery.promise);
    const fetchWorker = vi.fn(async () => Response.json({}));
    vi.stubGlobal("fetch", fetchWorker);
    adoptWorkerSelection();
    try {
      const first = revokeSessionAndClearClientState(key);
      const second = revokeSessionAndClearClientState(key);
      const completed = vi.fn();
      void second.then(completed);
      await Promise.resolve();
      const completedBeforeDiscovery = completed.mock.calls.length;
      const clearedBeforeDiscovery = clearTokenCookies.mock.calls.length;
      const activeTokenBeforeDiscovery = getActiveWorkerToken();

      discovery.resolve([{ worker_id: "a", url }]);
      await Promise.all([first, second]);

      expect(completedBeforeDiscovery).toBe(0);
      expect(clearedBeforeDiscovery).toBe(0);
      expect(activeTokenBeforeDiscovery).toBe(token);
      expect(getActiveWorkerToken()).toBeNull();
      expect(second).toBe(first);
      expect(getWorkersForLogout).toHaveBeenCalledOnce();
      expect(fetchWorker).toHaveBeenCalledExactlyOnceWith(
        `${url}/session/logout`,
        expect.objectContaining({ method: "POST" }),
      );
      expect(clearTokenCookies).toHaveBeenCalledOnce();
    } finally {
      discovery.resolve([]);
      adoptWorkerSelection();
      vi.unstubAllGlobals();
    }
  });

  it("holds the worker switch lock while revoking the current session", async () => {
    const response = Promise.withResolvers<{ message: string }>();
    sessionLogoutCall.mockReturnValue(response.promise);
    const logout = revokeCurrentSessionAndClearClientState("current-session");

    try {
      expect(isLogoutInFlight()).toBe(true);
      expect(clearTokenCookies).not.toHaveBeenCalled();
    } finally {
      response.resolve({ message: "Session revoked." });
      await logout;
    }

    expect(isLogoutInFlight()).toBe(false);
    expect(clearTokenCookies).toHaveBeenCalledOnce();
  });

  it.each(["https", "http"])(
    "revokes the outgoing %s worker without clearing the pending destination",
    async (scheme) => {
      const sourceUrl = `${scheme}://a.example`;
      const key = "current-session";
      const token = ["e30", btoa(JSON.stringify({ key })), "signature"].join(".");
      const destination = { token: "other-session", url: "https://b.example" };
      sessionStorage.setItem(SELECTED_WORKER_KEY, "a");
      sessionStorage.setItem(WORKER_URL_KEY, sourceUrl);
      adoptWorkerSelection();
      const sessions = new Map([["b", destination]]);
      if (scheme === "https") sessions.set("a", { url: sourceUrl, token });
      writeWorkerSessions(sessions);
      setOutgoingWorker({ token });
      sessionStorage.setItem(SELECTED_WORKER_KEY, "b");
      sessionStorage.setItem(WORKER_URL_KEY, destination.url);
      getWorkersForLogout.mockResolvedValue([
        { worker_id: "a", url: sourceUrl },
        { worker_id: "b", url: destination.url },
      ]);
      const fetchWorker = vi.fn(async () => Response.json({}));
      vi.stubGlobal("fetch", fetchWorker);

      try {
        await revokeCurrentSessionAndClearClientState(key);

        expect(fetchWorker).toHaveBeenCalledExactlyOnceWith(
          `${sourceUrl}/session/logout`,
          expect.objectContaining({ method: "POST", redirect: "error" }),
        );
        expect(sessionLogoutCall).not.toHaveBeenCalled();
        expect(clearTokenCookies).toHaveBeenCalledOnce();
        expect(readWorkerSessions()).toEqual(new Map([["b", destination]]));
        expect(getActiveWorkerToken()).toBeNull();
        expect(sessionStorage.getItem(SELECTED_WORKER_KEY)).toBe("b");
        expect(sessionStorage.getItem(WORKER_URL_KEY)).toBe(destination.url);
      } finally {
        setOutgoingWorker(null);
        adoptWorkerSelection();
        vi.unstubAllGlobals();
      }
    },
  );

  it.each([
    { registry: null, active: true },
    { registry: null, active: false },
    { registry: [], active: true },
  ])(
    "clears locally and skips worker revocation when discovery cannot match retained workers (active worker: $active)",
    async ({ registry, active }) => {
      const url = "https://active.example";
      const key = "active-key";
      const token = ["e30", btoa(JSON.stringify({ key })), "signature"].join(".");
      if (active) {
        sessionStorage.setItem("litellm_selected_worker_id", "active");
        sessionStorage.setItem("litellm_worker_url", url);
      }
      sessionStorage.setItem(
        "litellm_worker_sessions",
        JSON.stringify({ active: { token, url }, retained: { token, url: "https://retained.example" } }),
      );
      getWorkersForLogout.mockResolvedValue(registry);
      const fetchWorker = vi.fn(async () => Response.json({}));
      const accessToken = active ? key : "control-plane-key";
      vi.stubGlobal("fetch", fetchWorker);
      try {
        await revokeSessionAndClearClientState(accessToken);

        expect(fetchWorker).not.toHaveBeenCalled();
        if (active) {
          expect(sessionLogoutCall).not.toHaveBeenCalled();
        } else {
          expect(sessionLogoutCall).toHaveBeenCalledExactlyOnceWith(accessToken);
        }
        expect(sessionStorage.getItem("litellm_worker_sessions")).toBeNull();
        expect(sessionStorage.getItem("litellm_worker_url")).toBeNull();
        expect(clearTokenCookies).toHaveBeenCalled();
        expect(warning).toHaveBeenCalledTimes(1);
        showPendingLogoutNotice();
        showPendingLogoutNotice();
        expect(warning).toHaveBeenCalledTimes(2);
      } finally {
        vi.unstubAllGlobals();
      }
    },
  );
});
