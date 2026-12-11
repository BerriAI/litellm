import { render, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { getProxyBaseUrl, getProxyUISettings, switchToWorkerUrl } from "@/components/networking";
import { fetchClient } from "@/lib/http/api";
import { createApiClient } from "@/lib/http/client";
import { getCookie, storeLoginToken } from "@/utils/cookieUtils";
import { AuthProvider, useAuth } from "./AuthContext";

afterEach(() => {
  sessionStorage.clear();
  vi.unstubAllGlobals();
});

it("clears a rotated worker binding on a route without a worker selector", async () => {
  const oldUrl = "https://old-worker.example";
  sessionStorage.setItem("litellm_selected_worker_id", "primary");
  switchToWorkerUrl(oldUrl);
  const token = `eyJhbGciOiJIUzI1NiJ9.${btoa(JSON.stringify({ key: "old-key" }))}.signature`;
  storeLoginToken(token, { id: "primary", url: oldUrl });
  const pluginClient = createApiClient({ getBaseUrl: getProxyBaseUrl });
  const assign = vi.fn();
  vi.stubGlobal("location", { ...location, assign });
  const fetch = vi.fn(async (input: RequestInfo | URL) =>
    String(input).endsWith("/litellm/.well-known/litellm-ui-config")
      ? Response.json({
          server_root_path: "",
          is_control_plane: true,
          workers: [{ worker_id: "primary", url: "https://new-worker.example" }],
        })
      : new Response(null, { status: 404 }),
  );
  vi.stubGlobal("fetch", fetch);
  const requestPrepared = Promise.withResolvers<void>();
  const resumeRequest = Promise.withResolvers<void>();
  const pauseDispatch = {
    onRequest: () => {
      requestPrepared.resolve();
      return resumeRequest.promise;
    },
  };
  fetchClient.use(pauseDispatch);
  const pendingRequest = fetchClient.GET("/management/v1/users/me");
  fetchClient.eject(pauseDispatch);
  await requestPrepared.promise;
  const observedToken = vi.fn();
  function RouteContent() {
    observedToken(useAuth().accessToken);
    return null;
  }
  render(
    <AuthProvider>
      <RouteContent />
    </AuthProvider>,
  );

  await waitFor(() => expect(assign).toHaveBeenCalledExactlyOnceWith("/ui/login/?worker=primary"));
  expect(observedToken.mock.calls.every(([key]) => key === null)).toBe(true);
  expect(getCookie("token")).toBeNull();
  expect(sessionStorage.getItem("litellm_worker_sessions")).toBeNull();
  expect(getProxyBaseUrl()).not.toBe(oldUrl);
  fetch.mockClear();
  await expect(getProxyUISettings("old-key")).rejects.toThrow("Worker route is no longer available.");
  await expect(pluginClient.get("/api/plugins", { accessToken: "old-key" })).rejects.toThrow(
    "Worker route is no longer available.",
  );
  resumeRequest.resolve();
  await expect(pendingRequest).rejects.toThrow("Worker route is no longer available.");
  expect(fetch).not.toHaveBeenCalled();
});

it.each([true, false])("reloads a cached worker document with outgoing navigation: %s", async (outgoing) => {
  vi.resetModules();
  const page = new EventTarget();
  const reload = vi.fn();
  vi.stubGlobal("window", {
    addEventListener: page.addEventListener.bind(page),
    location: { ...location, reload },
    sessionStorage,
  });
  const fetch = vi.fn(async () => Response.json({}));
  vi.stubGlobal("fetch", fetch);
  const { getProxyUISettings: getSettings, switchToWorkerUrl: setWorkerUrl } = await import("@/components/networking");
  const { setOutgoingWorker } = await import("@/utils/workerSessions");
  setWorkerUrl("https://worker.example");
  if (outgoing) {
    setOutgoingWorker({ token: null });
    await expect(getSettings("retained-key")).rejects.toThrow("Worker route is no longer available.");
  }
  page.dispatchEvent(Object.assign(new Event("pagehide"), { persisted: true }));
  page.dispatchEvent(Object.assign(new Event("pageshow"), { persisted: true }));

  expect(reload).toHaveBeenCalledOnce();
  await expect(getSettings("retained-key")).rejects.toThrow("Worker route is no longer available.");
  expect(fetch).not.toHaveBeenCalled();
});

it.each([true, false])(
  "reloads a cached control-plane document only if its worker selection changed: %s",
  async (changed) => {
    vi.resetModules();
    const page = new EventTarget();
    const reload = vi.fn();
    vi.stubGlobal("window", {
      addEventListener: page.addEventListener.bind(page),
      location: { ...location, reload },
      sessionStorage,
    });
    const fetch = vi.fn(async () => Response.json({}));
    vi.stubGlobal("fetch", fetch);
    const { getProxyUISettings: getSettings } = await import("@/components/networking");
    const { fetchClient: freshClient } = await import("@/lib/http/api");
    const { getCookie: readCookie } = await import("@/utils/cookieUtils");

    page.dispatchEvent(Object.assign(new Event("pagehide"), { persisted: true }));
    if (changed) {
      const url = "https://worker.example";
      const token = ["e30", btoa(JSON.stringify({ key: "worker-key" })), "signature"].join(".");
      sessionStorage.setItem("litellm_selected_worker_id", "primary");
      sessionStorage.setItem("litellm_worker_url", url);
      sessionStorage.setItem("litellm_worker_sessions", JSON.stringify({ primary: { url, token } }));

      expect(readCookie("token")).toBeNull();
      await expect(freshClient.GET("/management/v1/users/me")).rejects.toThrow("Worker route is no longer available.");
    }
    page.dispatchEvent(Object.assign(new Event("pageshow"), { persisted: true }));

    if (changed) {
      expect(reload).toHaveBeenCalledOnce();
      await expect(getSettings("old-key")).rejects.toThrow("Worker route is no longer available.");
      expect(fetch).not.toHaveBeenCalled();
    } else {
      expect(reload).not.toHaveBeenCalled();
    }
  },
);

it("restores auth without reloading after worker discovery recovers", async () => {
  const url = "https://saved-worker.example";
  const token = `eyJhbGciOiJIUzI1NiJ9.${btoa(JSON.stringify({ key: "saved-key" }))}.signature`;
  sessionStorage.setItem("litellm_selected_worker_id", "primary");
  sessionStorage.setItem("litellm_worker_url", url);
  sessionStorage.setItem("litellm_worker_sessions", JSON.stringify({ primary: { url, token } }));
  vi.resetModules();
  const { AuthProvider: FreshAuthProvider, useAuth: useFreshAuth } = await import("./AuthContext");
  const { getUiConfig: discover, getProxyBaseUrl: getBase } = await import("@/components/networking");
  const { getCookie: readCookie } = await import("@/utils/cookieUtils");
  const failed = Promise.withResolvers<Response>();
  const recovered = Promise.withResolvers<Response>();
  const discovery = vi.fn().mockReturnValueOnce(failed.promise).mockReturnValue(recovered.promise);
  vi.stubGlobal("fetch", (input: RequestInfo | URL) =>
    String(input).endsWith("/litellm/.well-known/litellm-ui-config")
      ? discovery()
      : Promise.resolve(new Response(null, { status: 404 })),
  );

  const observe = vi.fn();
  function RouteContent() {
    const { authLoading, accessToken } = useFreshAuth();
    observe(authLoading, accessToken);
    return null;
  }
  render(
    <FreshAuthProvider>
      <RouteContent />
    </FreshAuthProvider>,
  );
  await waitFor(() => expect(discovery).toHaveBeenCalledTimes(1));
  failed.resolve(new Response(null, { status: 503 }));

  const laterDiscovery = discover();
  await waitFor(() => expect(discovery).toHaveBeenCalledTimes(2));
  expect(readCookie("token")).toBeNull();
  recovered.resolve(Response.json({ is_control_plane: true, workers: [{ worker_id: "primary", url }] }));
  await laterDiscovery;
  expect(getBase()).toBe(url);
  expect(readCookie("token")).toBe(token);
  await waitFor(() => expect(observe).toHaveBeenLastCalledWith(false, "saved-key"), { timeout: 2500 });
});

it("falls back to prefixed login when worker discovery keeps failing without using the retained key", async () => {
  const url = "https://saved-worker.example";
  const token = ["e30", btoa(JSON.stringify({ key: "saved-key" })), "signature"].join(".");
  const sessions = JSON.stringify({ primary: { url, token } });
  sessionStorage.setItem("litellm_selected_worker_id", "primary");
  sessionStorage.setItem("litellm_worker_url", url);
  sessionStorage.setItem("litellm_worker_sessions", sessions);
  vi.resetModules();
  const assign = vi.fn();
  vi.stubGlobal("location", { ...location, pathname: "/team-x/ui/logs", assign });
  const { AuthProvider: FreshAuthProvider, useAuth: useFreshAuth } = await import("./AuthContext");
  const discovery = vi.fn(() => new Response(null, { status: 503 }));
  vi.stubGlobal("fetch", async (input: RequestInfo | URL) =>
    String(input).endsWith("/litellm/.well-known/litellm-ui-config")
      ? discovery()
      : new Response(null, { status: 404 }),
  );

  const observe = vi.fn();
  function RouteContent() {
    observe(useFreshAuth().accessToken);
    return null;
  }
  render(
    <FreshAuthProvider>
      <RouteContent />
    </FreshAuthProvider>,
  );

  await waitFor(() => expect(assign).toHaveBeenCalledExactlyOnceWith("/team-x/ui/login/?worker=primary"), {
    timeout: 2500,
  });
  expect(discovery).toHaveBeenCalledTimes(2);
  expect(observe.mock.calls.every(([key]) => key === null)).toBe(true);
  expect(sessionStorage.getItem("litellm_worker_url")).toBeNull();
  expect(sessionStorage.getItem("litellm_selected_worker_id")).toBeNull();
  expect(sessionStorage.getItem("litellm_worker_sessions")).toBe(sessions);
});
