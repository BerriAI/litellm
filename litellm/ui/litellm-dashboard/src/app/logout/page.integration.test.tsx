import { render, renderHook, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { useLogout } from "@/app/(dashboard)/hooks/useLogout";
import { AuthProvider } from "@/contexts/AuthContext";
import LogoutPage from "./page";

vi.unmock("@/app/(dashboard)/hooks/useAuthorized");

const { routerReplace } = vi.hoisted(() => ({ routerReplace: vi.fn() }));
vi.mock("next/navigation", () => ({ useRouter: () => ({ replace: routerReplace }) }));

const ORIGIN = "http://proxy.example";
const LOGOUT_URL = "https://logout.example/signed-out";
const LOGIN_URL = `${ORIGIN}/ui/login/`;

const originalLocation = window.location;
const locationReplace = vi.fn();
const fetchMock = vi.fn<(input: RequestInfo | URL, init?: RequestInit) => Promise<Response>>();

const sessionToken = () => {
  const payload = { key: "session-key", exp: Math.floor(Date.now() / 1000) + 3600 };
  return [{ alg: "none" }, payload, "signature"].map((part) => btoa(JSON.stringify(part))).join(".");
};

const serveProxy = ({ logoutUrl, sessionLogoutStatus = 200 }: { logoutUrl: string; sessionLogoutStatus?: number }) => {
  const routes: Record<string, () => Response> = {
    "/litellm/.well-known/litellm-ui-config": () =>
      Response.json({ server_root_path: "/", proxy_base_url: null, admin_ui_disabled: false }),
    "/management/v1/users/me": () => Response.json({ user_id: "user-1", user_email: null, user_role: "proxy_admin" }),
    "/sso/get/ui_settings": () => Response.json({ PROXY_BASE_URL: "", PROXY_LOGOUT_URL: logoutUrl }),
    "/session/logout": () => Response.json({}, { status: sessionLogoutStatus }),
  };
  fetchMock.mockImplementation(async (input) => {
    const url = input instanceof Request ? input.url : input.toString();
    const route = routes[new URL(url, ORIGIN).pathname];
    return route ? route() : Response.json({}, { status: 404 });
  });
};

const revokedKeys = () =>
  fetchMock.mock.calls
    .filter(([input]) => input.toString().endsWith("/session/logout"))
    .map(([, init]) => new Headers(init?.headers).get("Authorization"));

const wrapper = ({ children }: { children: ReactNode }) => (
  <QueryClientProvider client={queryClient}>
    <AuthProvider>{children}</AuthProvider>
  </QueryClientProvider>
);

let queryClient: QueryClient;

beforeEach(() => {
  queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  Object.defineProperty(window, "location", {
    value: {
      href: `${ORIGIN}/ui/`,
      origin: ORIGIN,
      hostname: "proxy.example",
      pathname: "/ui/",
      protocol: "http:",
      search: "",
      hash: "",
      replace: locationReplace,
    },
    writable: true,
  });
  vi.stubGlobal("fetch", fetchMock);
  sessionStorage.setItem("token", sessionToken());
});

afterEach(() => {
  Object.defineProperty(window, "location", { value: originalLocation, writable: true });
  vi.unstubAllGlobals();
  vi.clearAllMocks();
  sessionStorage.clear();
});

describe("logging out", () => {
  it("keeps the dashboard signed in until the logout page takes over", async () => {
    serveProxy({ logoutUrl: LOGOUT_URL });
    const { result, rerender } = renderHook(
      () => {
        const { accessToken, userId } = useAuthorized();
        return { userId, logout: useLogout(accessToken) };
      },
      { wrapper },
    );
    await waitFor(() => expect(result.current.userId).toBe("user-1"));

    result.current.logout();
    await waitFor(() => expect(routerReplace).toHaveBeenCalledWith("/ui/logout"));
    rerender();

    expect(result.current.userId).toBe("user-1");
    expect(locationReplace).not.toHaveBeenCalled();
  });

  it.each([
    { name: "PROXY_LOGOUT_URL when it is set", logoutUrl: LOGOUT_URL, destination: LOGOUT_URL },
    { name: "the login page when PROXY_LOGOUT_URL is not set", logoutUrl: "", destination: LOGIN_URL },
  ])("ends the session and leaves for $name", async ({ logoutUrl, destination }) => {
    serveProxy({ logoutUrl });
    render(<LogoutPage />, { wrapper });

    await waitFor(() => expect(locationReplace).toHaveBeenCalled());

    expect(locationReplace).toHaveBeenCalledExactlyOnceWith(destination);
    expect(revokedKeys()).toEqual(["Bearer session-key"]);
    expect(sessionStorage.getItem("token")).toBeNull();
  });

  it("still leaves when the proxy cannot end the session", async () => {
    serveProxy({ logoutUrl: LOGOUT_URL, sessionLogoutStatus: 500 });
    render(<LogoutPage />, { wrapper });

    await waitFor(() => expect(locationReplace).toHaveBeenCalledExactlyOnceWith(LOGOUT_URL));
    expect(sessionStorage.getItem("token")).toBeNull();
  });

  it("sends a visitor with no session to the login page", async () => {
    sessionStorage.clear();
    serveProxy({ logoutUrl: LOGOUT_URL });
    render(<LogoutPage />, { wrapper });

    await waitFor(() => expect(locationReplace).toHaveBeenCalledExactlyOnceWith(LOGIN_URL));
    expect(revokedKeys()).toEqual([]);
  });
});
