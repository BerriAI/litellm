import { act, renderHook, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import useAuthorized from "./useAuthorized";
import { useLogout } from "./useLogout";
import useProxySettings from "./proxySettings/useProxySettings";

vi.unmock("@/app/(dashboard)/hooks/useAuthorized");

const DASHBOARD_URL = "http://proxy.example/ui/";
const LOGOUT_URL = "https://logout.example/signed-out";

const responses: Record<string, unknown> = {
  "/litellm/.well-known/litellm-ui-config": {
    server_root_path: "/",
    proxy_base_url: null,
    auto_redirect_to_sso: false,
    admin_ui_disabled: false,
    sso_configured: false,
  },
  "/management/v1/users/me": { user_id: "user-1", user_email: null, user_role: "proxy_admin" },
  "/sso/get/ui_settings": { PROXY_BASE_URL: "", PROXY_LOGOUT_URL: LOGOUT_URL },
  "/session/logout": { message: "Session revoked." },
};

const sessionToken = () => {
  const payload = { key: "session-key", exp: Math.floor(Date.now() / 1000) + 3600 };
  return [{ alg: "none" }, payload, "signature"].map((part) => btoa(JSON.stringify(part))).join(".");
};

const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });

const wrapper = ({ children }: { children: ReactNode }) => (
  <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
);

const useDashboardSession = () => {
  const { accessToken, userId } = useAuthorized();
  const { PROXY_LOGOUT_URL } = useProxySettings(accessToken);
  return { userId, logoutUrl: PROXY_LOGOUT_URL, logout: useLogout(accessToken) };
};

const originalLocation = window.location;
const replace = vi.fn();

beforeEach(() => {
  const { origin, hostname, pathname, protocol } = new URL(DASHBOARD_URL);
  Object.defineProperty(window, "location", {
    value: { href: DASHBOARD_URL, origin, hostname, pathname, protocol, search: "", hash: "", replace },
    writable: true,
  });
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL) => {
      const url = input instanceof Request ? input.url : input.toString();
      return Response.json(responses[new URL(url, DASHBOARD_URL).pathname]);
    }),
  );
  sessionStorage.setItem("token", sessionToken());
});

afterEach(() => {
  Object.defineProperty(window, "location", { value: originalLocation, writable: true });
  vi.unstubAllGlobals();
  sessionStorage.clear();
});

it("lets the logout navigation finish when the dashboard re-renders before the page unloads", async () => {
  const { result, rerender } = renderHook(useDashboardSession, { wrapper });
  await waitFor(() => expect(result.current).toMatchObject({ userId: "user-1", logoutUrl: LOGOUT_URL }));

  act(() => result.current.logout());
  await waitFor(() => expect(window.location.href).toBe(LOGOUT_URL));
  rerender();

  expect(result.current.userId).toBeNull();
  expect(replace).not.toHaveBeenCalled();
});
