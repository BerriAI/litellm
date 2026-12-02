import { render, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { getProxyBaseUrl, switchToWorkerUrl } from "@/components/networking";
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
});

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
