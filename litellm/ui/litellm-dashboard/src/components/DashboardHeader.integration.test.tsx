import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { PluginModeProvider } from "@/contexts/PluginModeContext";
import { CommandPaletteProvider } from "@/components/CommandPalette/CommandPaletteProvider";
import { revokeSessionAndClearClientState } from "@/app/(dashboard)/hooks/useLogout";
import { DashboardHeader } from "./DashboardHeader";
import { getProxyBaseUrl, getProxyUISettings, switchToWorkerUrl } from "./networking";
import { getCookie, storeLoginToken } from "@/utils/cookieUtils";
import { setOutgoingWorker, workerSessionRequest } from "@/utils/workerSessions";
import { toast } from "@/lib/toast";

vi.mock("next/navigation", () => ({
  usePathname: () => "/ui/logs",
  useRouter: () => ({ push: vi.fn() }),
  useSearchParams: () => new URLSearchParams(),
}));

let role = "proxy_admin";
const alertRequests: string[] = [];
const performanceAlert = {
  id: "9007199254740993",
  type: "spend",
  resource_type: "team",
  resource_id: "example-team",
  resource_name: "Research",
  status: "open",
  window_start: "2026-11-10T00:00:00Z",
  window_end: "2026-11-11T00:00:00Z",
  created_at: "2026-11-11T03:00:00Z",
  updated_at: "2026-11-11T03:00:00Z",
  evidence: { value: 1200, baseline: 200, unit: "usd", sample_size: 1000 },
};
let openAlerts = [performanceAlert];
let rejectAlerts = false;
let rejectDeprecations = false;
let uiSettingsValues: Record<string, unknown> = {};
let workerStatus = 200;
let workerUserId = "example-admin";
let workerUserRole: string | undefined;
let registryStatus = 200;
let serverRoot = "";
let workerError: Error | undefined;
const workerRequests: [string, string | null][] = [];
const assign = vi.fn();
const workerA = "https://primary.test";
const workerB = "https://backup.test";
let registeredWorkerA = workerA;
const jwt = (key: string, claims?: { user_id?: string; user_role?: string }) =>
  `eyJhbGciOiJIUzI1NiJ9.${btoa(JSON.stringify({ key, user_id: "example-admin", ...claims }))}.signature`;
const keyA = "key-a";
const tokenA = jwt(keyA);
const tokenB = jwt("key-b");

beforeEach(() => {
  uiSettingsValues = {};
  role = "proxy_admin";
  alertRequests.length = 0;
  openAlerts = [performanceAlert];
  rejectAlerts = false;
  rejectDeprecations = false;
  localStorage.clear();
  sessionStorage.clear();
  workerStatus = 200;
  workerUserId = "example-admin";
  workerUserRole = undefined;
  registryStatus = 200;
  serverRoot = "";
  workerError = undefined;
  registeredWorkerA = workerA;
  workerRequests.length = 0;
  assign.mockClear();
  vi.stubGlobal("location", { ...window.location, assign });
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = input instanceof Request ? input.url : String(input);
      if (url.endsWith("/management/v1/users/me")) {
        if (/^https?:\/\/(primary|backup|old-primary)\.test/.test(url) && init) {
          workerRequests.push([url, new Headers(init.headers).get("authorization")]);
          if (workerError) throw workerError;
          if (workerStatus !== 200) return Response.json({}, { status: workerStatus });
        }
        return Response.json({ user_id: workerUserId, user_role: workerUserRole ?? role });
      }
      if (url.endsWith("/session/logout")) {
        workerRequests.push([url, new Headers(init?.headers).get("authorization")]);
        return Response.json({});
      }
      if (url.endsWith("/alerts/monitoring")) {
        const monitoring = {
          enabled: true,
          model_deprecations_enabled: true,
          alerts_used: 0,
          alert_limit: 5,
          disabled_by_config: false,
        };
        return Response.json(monitoring);
      }
      if (url.endsWith("/model/deprecations?warn_within_days=30")) {
        if (rejectDeprecations) return Response.json({ detail: "Unavailable" }, { status: 503 });
        return Response.json({ deprecated: [], imminent: [] });
      }
      if (url.includes("/alerts?")) {
        alertRequests.push(url);
        if (rejectAlerts) return Response.json({ detail: "Unavailable" }, { status: 503 });
        return Response.json({ data: openAlerts, next_cursor: "next-page" });
      }
      if (url.endsWith("/get/ui_settings")) return Response.json({ values: uiSettingsValues });
      if (url.endsWith("/litellm/.well-known/litellm-ui-config")) {
        if (registryStatus !== 200) return Response.json({}, { status: registryStatus });
        const config = {
          server_root_path: serverRoot,
          proxy_base_url: "",
          is_control_plane: true,
          workers: [
            { worker_id: "primary", name: "Primary worker", url: registeredWorkerA },
            { worker_id: "backup", name: "Backup worker", url: workerB },
          ],
        };
        return Response.json(config);
      }
      if (url.endsWith("/api/plugins")) {
        return Response.json([{ name: "metrics", display_name: "Metrics", url: "/metrics" }]);
      }
      if (url.endsWith("/public/litellm_blog_posts")) {
        return Response.json({
          posts: [
            {
              title: "Gateway update",
              description: "Release notes",
              date: "2026-01-01",
              url: "https://example.com/update",
            },
          ],
        });
      }
      return Response.json({}, { status: 404 });
    }),
  );
});

afterEach(() => {
  vi.restoreAllMocks();
  sessionStorage.clear();
  switchToWorkerUrl(null);
  vi.unstubAllGlobals();
  localStorage.clear();
});

function renderHeader(accessToken: string | null = null) {
  const user = userEvent.setup();
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const mounted = render(
    <QueryClientProvider client={client}>
      <PluginModeProvider accessToken="test-session">
        <CommandPaletteProvider>
          <DashboardHeader accessToken={accessToken} />
        </CommandPaletteProvider>
      </PluginModeProvider>
    </QueryClientProvider>,
  );
  return { user, client, unmount: mounted.unmount };
}

describe("dashboard header controls", () => {
  it("opens search from both header controls", async () => {
    const { user } = renderHeader();
    await user.click(screen.getByRole("button", { name: "Search or jump to…" }));
    expect(await screen.findByRole("dialog", { name: "Command palette" })).toBeVisible();
    await user.keyboard("{Escape}");
    await user.click(screen.getByRole("button", { name: "Search", exact: true }));
    expect(await screen.findByRole("dialog", { name: "Command palette" })).toBeVisible();
  });

  it("offers docs, community and latest posts under the bell", async () => {
    const { user } = renderHeader();
    await user.click(screen.getByRole("button", { name: /Notifications/ }));
    const tools = await screen.findByRole("dialog", { name: "Notifications" });
    expect(await within(tools).findByRole("link", { name: /Gateway update/ })).toHaveAttribute(
      "href",
      "https://example.com/update",
    );
    expect(within(tools).getByRole("link", { name: "Docs", exact: true })).toHaveAttribute(
      "href",
      "https://docs.litellm.ai/docs/",
    );
    expect(within(tools).getByRole("link", { name: "Discord", exact: true })).toBeVisible();
  });

  it("respects the saved blog and community visibility settings", async () => {
    localStorage.setItem("disableBlogPosts", "true");
    localStorage.setItem("disableShowPrompts", "true");
    const { user } = renderHeader();
    expect(screen.queryByRole("link", { name: "Join Slack" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Notifications/ }));
    const tools = await screen.findByRole("dialog", { name: "Notifications" });
    expect(within(tools).getByRole("link", { name: "Docs", exact: true })).toBeVisible();
    expect(within(tools).queryByRole("link", { name: "Blog", exact: true })).not.toBeInTheDocument();
    expect(within(tools).queryByRole("link", { name: "Discord", exact: true })).not.toBeInTheDocument();
  });

  it("drops latest posts and the Blog link when the deployment hides blog posts", async () => {
    uiSettingsValues = { disable_blog_posts: true };
    const { user } = renderHeader();
    await user.click(screen.getByRole("button", { name: /Notifications/ }));
    const tools = await screen.findByRole("dialog", { name: "Notifications" });
    expect(await within(tools).findByRole("link", { name: "Discord", exact: true })).toBeVisible();
    expect(within(tools).getByRole("link", { name: "Docs", exact: true })).toBeVisible();
    expect(within(tools).queryByRole("link", { name: "Blog", exact: true })).not.toBeInTheDocument();
    expect(within(tools).queryByRole("link", { name: /Gateway update/ })).not.toBeInTheDocument();
    expect(fetch).not.toHaveBeenCalledWith(expect.stringMatching(/\/public\/litellm_blog_posts$/));
  });

  it("allows filtering and selecting a worker", async () => {
    sessionStorage.setItem("litellm_selected_worker_id", "primary");
    const { user } = renderHeader();
    const worker = await screen.findByRole("combobox", { name: "Worker" });
    await user.clear(worker);
    await user.type(worker, "Backup");
    await user.click(await screen.findByRole("option", { name: "Backup worker" }));
    expect(sessionStorage.getItem("litellm_selected_worker_id")).toBeNull();
  });

  it("returns to HTTPS worker A without login after a first visit to B without crossing credentials", async () => {
    sessionStorage.setItem("litellm_selected_worker_id", "primary");
    switchToWorkerUrl(workerA);
    storeLoginToken(tokenA, { id: "primary", url: workerA });
    const a = renderHeader();
    await a.user.click(await screen.findByRole("combobox", { name: "Worker" }));
    await a.user.click(await screen.findByRole("option", { name: "Backup worker" }));
    expect(assign).toHaveBeenCalledWith("/ui/login/?worker=backup");
    expect(workerRequests).toEqual([]);
    expect(getCookie("token")).toBe(tokenA);
    a.unmount();

    sessionStorage.setItem("litellm_selected_worker_id", "backup");
    switchToWorkerUrl(workerB);
    storeLoginToken(tokenB, { id: "backup", url: workerB });
    const b = renderHeader();
    await b.user.click(await screen.findByRole("combobox", { name: "Worker" }));
    await b.user.click(await screen.findByRole("option", { name: "Primary worker" }));
    await waitFor(() => expect(assign).toHaveBeenLastCalledWith("/ui/"));
    expect(workerRequests).toEqual([[`${workerA}/management/v1/users/me`, `Bearer ${keyA}`]]);
    expect(getProxyBaseUrl()).toBe(workerB);
    expect(getCookie("token")).toBe(tokenB);
    expect(sessionStorage.getItem("litellm_selected_worker_id")).toBe("primary");
    expect(sessionStorage.getItem("litellm_worker_url")).toBe(workerA);
    switchToWorkerUrl(workerA);
    expect(getCookie("token")).toBe(tokenA);
  });

  it("requires login on return to a non-loopback HTTP worker without validating a previously saved key", async () => {
    const url = "http://primary.test";
    registeredWorkerA = url;
    sessionStorage.setItem("litellm_selected_worker_id", "backup");
    switchToWorkerUrl(workerB);
    sessionStorage.setItem("litellm_worker_sessions", JSON.stringify({ primary: { url, token: tokenA } }));
    const { user } = renderHeader();

    await user.click(await screen.findByRole("combobox", { name: "Worker" }));
    await user.click(await screen.findByRole("option", { name: "Primary worker" }));

    await waitFor(() => expect(assign).toHaveBeenCalledWith("/ui/login/?worker=primary"));
    expect(workerRequests).toEqual([]);
    expect(sessionStorage.getItem("litellm_worker_sessions")).toBeNull();
  });

  it("clears a previously retained non-loopback HTTP session on logout without sending its key", async () => {
    const url = "http://primary.test";
    registeredWorkerA = url;
    sessionStorage.setItem("litellm_worker_sessions", JSON.stringify({ primary: { url, token: tokenA } }));

    await revokeSessionAndClearClientState(null);

    expect(workerRequests).toEqual([]);
    expect(sessionStorage.getItem("litellm_worker_sessions")).toBeNull();
  });

  it("opens worker login under the discovered server root when no session is saved", async () => {
    serverRoot = "/team-x";
    sessionStorage.setItem("litellm_selected_worker_id", "primary");
    switchToWorkerUrl(workerA);
    const { user } = renderHeader();
    await user.click(await screen.findByRole("combobox", { name: "Worker" }));
    await user.click(await screen.findByRole("option", { name: "Backup worker" }));

    expect(assign).toHaveBeenCalledExactlyOnceWith("/team-x/ui/login/?worker=backup");
  });

  it("reloads the dashboard root when switching to a saved worker", async () => {
    const reload = vi.fn();
    vi.stubGlobal("location", { ...window.location, href: `${window.location.origin}/ui/`, pathname: "/ui/", reload });
    sessionStorage.setItem("litellm_selected_worker_id", "backup");
    switchToWorkerUrl(workerB);
    storeLoginToken(tokenB, { id: "backup", url: workerB });
    sessionStorage.setItem("litellm_selected_worker_id", "primary");
    switchToWorkerUrl(workerA);
    storeLoginToken(tokenA, { id: "primary", url: workerA });
    const { user } = renderHeader();
    await user.click(await screen.findByRole("combobox", { name: "Worker" }));
    await user.click(await screen.findByRole("option", { name: "Backup worker" }));

    await waitFor(() => expect(reload).toHaveBeenCalledOnce());
    expect(assign).not.toHaveBeenCalled();
    expect(sessionStorage.getItem("litellm_selected_worker_id")).toBe("backup");
  });

  it("ignores worker selection while logout waits for the registry and still revokes the active key", async () => {
    sessionStorage.setItem("litellm_selected_worker_id", "primary");
    switchToWorkerUrl(workerA);
    storeLoginToken(tokenA, { id: "primary", url: workerA });
    const { user } = renderHeader();
    await user.click(await screen.findByRole("combobox", { name: "Worker" }));
    const backup = await screen.findByRole("option", { name: "Backup worker" });
    const discovery = Promise.withResolvers<Response>();
    const registry = { is_control_plane: true, workers: [{ worker_id: "primary", url: workerA }] };
    vi.mocked(fetch).mockImplementationOnce(() => discovery.promise);
    const logout = revokeSessionAndClearClientState(keyA);
    try {
      await user.click(backup);
    } finally {
      discovery.resolve(Response.json(registry));
      await logout;
    }
    expect(workerRequests).toEqual([[`${workerA}/session/logout`, `Bearer ${keyA}`]]);
    expect(assign).not.toHaveBeenCalled();
  });

  it("revokes the issuing worker session during an outgoing switch without sending its key to the control plane", async () => {
    sessionStorage.setItem("litellm_selected_worker_id", "primary");
    switchToWorkerUrl(workerA);
    storeLoginToken(tokenA, { id: "primary", url: workerA });
    const { user } = renderHeader();
    await user.click(await screen.findByRole("combobox", { name: "Worker" }));
    await user.click(await screen.findByRole("option", { name: "Backup worker" }));
    expect(assign).toHaveBeenCalledExactlyOnceWith("/ui/login/?worker=backup");
    expect(sessionStorage.getItem("litellm_worker_url")).toBeNull();

    await expect(getProxyUISettings(keyA)).rejects.toThrow("Worker route is no longer available.");
    await expect(workerSessionRequest({ url: workerA, token: tokenA }, "validate")).resolves.toBe("valid");
    await revokeSessionAndClearClientState(keyA);

    expect(workerRequests).toEqual([
      [`${workerA}/management/v1/users/me`, `Bearer ${keyA}`],
      [`${workerA}/session/logout`, `Bearer ${keyA}`],
    ]);
    expect(sessionStorage.getItem("litellm_worker_sessions")).toBeNull();
  });

  it("revokes an outgoing control-plane session at the control plane despite the new worker binding", async () => {
    switchToWorkerUrl(null);
    const controlPlane = getProxyBaseUrl();
    setOutgoingWorker({ token: null });
    sessionStorage.setItem("litellm_selected_worker_id", "backup");
    sessionStorage.setItem("litellm_worker_url", workerB);
    const key = "control-plane-key";

    await revokeSessionAndClearClientState(key);

    expect(workerRequests).toEqual([[`${controlPlane}/session/logout`, `Bearer ${key}`]]);
  });

  it.each([
    { registeredUrl: "http://new-primary.test", status: 200, expectedRequests: [] },
    {
      registeredUrl: workerA,
      status: 401,
      expectedRequests: [[`${workerA}/management/v1/users/me`, `Bearer ${keyA}`]],
    },
    {
      registeredUrl: workerA,
      status: 403,
      expectedRequests: [[`${workerA}/management/v1/users/me`, `Bearer ${keyA}`]],
    },
  ])(
    "returns to login when A's URL has changed or A rejects the credential ($status)",
    async ({ registeredUrl, status, expectedRequests }) => {
      workerStatus = status;
      sessionStorage.setItem("litellm_worker_sessions", JSON.stringify({ primary: { url: workerA, token: tokenA } }));
      sessionStorage.setItem("litellm_selected_worker_id", "backup");
      switchToWorkerUrl(workerB);
      storeLoginToken(tokenB, { id: "backup", url: workerB });
      const b = renderHeader();
      await b.user.click(await screen.findByRole("combobox", { name: "Worker" }));
      registeredWorkerA = registeredUrl;
      await b.user.click(await screen.findByRole("option", { name: "Primary worker" }));
      await waitFor(() => expect(assign).toHaveBeenCalledWith("/ui/login/?worker=primary"));
      expect(workerRequests).toEqual(expectedRequests);
      expect(sessionStorage.getItem("litellm_selected_worker_id")).toBeNull();
      expect(JSON.parse(sessionStorage.getItem("litellm_worker_sessions") ?? "{}")).toEqual({
        ...(status === 403 ? { primary: { url: workerA, token: tokenA } } : {}),
        backup: { url: workerB, token: tokenB },
      });
    },
  );

  it("reuses saved worker sessions without AbortSignal.timeout", async () => {
    vi.stubGlobal("AbortSignal", Object.defineProperty(class extends AbortSignal {}, "timeout", { value: undefined }));
    sessionStorage.setItem("litellm_selected_worker_id", "backup");
    switchToWorkerUrl(workerB);
    sessionStorage.setItem("litellm_worker_sessions", JSON.stringify({ primary: { url: workerA, token: tokenA } }));
    const { user } = renderHeader();

    await user.click(await screen.findByRole("combobox", { name: "Worker" }));
    await user.click(await screen.findByRole("option", { name: "Primary worker" }));

    await waitFor(() => expect(assign).toHaveBeenCalledWith("/ui/"));
    expect(workerRequests).toEqual([[`${workerA}/management/v1/users/me`, `Bearer ${keyA}`]]);
  });

  it("reopens a saved proxy_admin session when PROXY_ADMIN_ID differs from default_user_id", async () => {
    const adminTokenA = jwt("key-a", { user_id: "default_user_id", user_role: "proxy_admin" });
    workerUserId = "custom-proxy-admin";
    workerUserRole = "proxy_admin";
    sessionStorage.setItem("litellm_selected_worker_id", "backup");
    switchToWorkerUrl(workerB);
    sessionStorage.setItem(
      "litellm_worker_sessions",
      JSON.stringify({ primary: { url: workerA, token: adminTokenA } }),
    );
    const { user } = renderHeader();

    await user.click(await screen.findByRole("combobox", { name: "Worker" }));
    await user.click(await screen.findByRole("option", { name: "Primary worker" }));

    await waitFor(() => expect(assign).toHaveBeenCalledWith("/ui/"));
    expect(workerRequests).toEqual([[`${workerA}/management/v1/users/me`, `Bearer ${keyA}`]]);
  });

  it("rejects as unavailable when /management/v1/users/me returns a different non-admin identity", async () => {
    const showError = vi.spyOn(toast, "error").mockImplementation(() => undefined);
    const viewerTokenA = jwt("key-a", { user_id: "default_user_id", user_role: "proxy_admin" });
    workerUserId = "other-user";
    workerUserRole = "internal_user";
    sessionStorage.setItem("litellm_selected_worker_id", "backup");
    switchToWorkerUrl(workerB);
    sessionStorage.setItem(
      "litellm_worker_sessions",
      JSON.stringify({ primary: { url: workerA, token: viewerTokenA }, backup: { url: workerB, token: tokenB } }),
    );
    const { user } = renderHeader();

    await user.click(await screen.findByRole("combobox", { name: "Worker" }));
    await user.click(await screen.findByRole("option", { name: "Primary worker" }));

    await waitFor(() => expect(showError).toHaveBeenCalledWith("Service Unavailable"));
    expect(assign).not.toHaveBeenCalled();
  });

  it("stays on the current worker when it is selected while a switch is pending", async () => {
    sessionStorage.setItem("litellm_selected_worker_id", "backup");
    switchToWorkerUrl(workerB);
    sessionStorage.setItem(
      "litellm_worker_sessions",
      JSON.stringify({ primary: { url: workerA, token: tokenA }, backup: { url: workerB, token: tokenB } }),
    );
    const validation = Promise.withResolvers<Response>();
    const started = Promise.withResolvers<void>();
    const fetchOriginal = globalThis.fetch;
    vi.stubGlobal("fetch", (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input) !== `${workerA}/management/v1/users/me`) return fetchOriginal(input, init);
      started.resolve();
      return validation.promise;
    });
    const { user } = renderHeader();
    const selector = await screen.findByRole("combobox", { name: "Worker" });
    await user.click(selector);
    await user.click(await screen.findByRole("option", { name: "Primary worker" }));
    await started.promise;
    await user.click(selector);
    await user.click(await screen.findByRole("option", { name: "Backup worker" }));
    await act(async () => validation.resolve(Response.json({ user_id: "example-admin" })));

    expect(selector).toHaveValue("Backup worker");
    expect(assign).not.toHaveBeenCalled();
  });

  it.each(["registry", "worker", "network", "timeout"])(
    "keeps both sessions and the current binding on a transient %s error",
    async (failure) => {
      const showError = vi.spyOn(toast, "error").mockImplementation(() => undefined);
      const sessions = { primary: { url: workerA, token: tokenA }, backup: { url: workerB, token: tokenB } };
      sessionStorage.setItem("litellm_worker_sessions", JSON.stringify(sessions));
      sessionStorage.setItem("litellm_selected_worker_id", "backup");
      switchToWorkerUrl(workerB);
      const { user } = renderHeader();
      await user.click(await screen.findByRole("combobox", { name: "Worker" }));
      if (failure === "registry") registryStatus = 503;
      if (failure === "worker") workerStatus = 503;
      if (failure === "network") workerError = new TypeError("Network error");
      if (failure === "timeout") workerError = new DOMException("Timed out", "AbortError");
      await user.click(await screen.findByRole("option", { name: "Primary worker" }));

      await waitFor(() => expect(showError).toHaveBeenCalledWith("Service Unavailable"));
      expect(assign).not.toHaveBeenCalled();
      expect(sessionStorage.getItem("litellm_worker_sessions")).toBe(JSON.stringify(sessions));
      expect(sessionStorage.getItem("litellm_selected_worker_id")).toBe("backup");
      expect(sessionStorage.getItem("litellm_worker_url")).toBe(workerB);
      expect(getProxyBaseUrl()).toBe(workerB);
      expect(getCookie("token")).toBe(tokenB);
      expect(workerRequests).toEqual(
        failure === "registry" ? [] : [[`${workerA}/management/v1/users/me`, `Bearer ${keyA}`]],
      );
    },
  );
});

describe("header performance notifications", () => {
  it.each(["proxy_admin", "proxy_admin_viewer"])(
    "loads open alerts for %s and refreshes after resolution",
    async (userRole) => {
      role = userRole;
      const { user, client } = renderHeader("example-session");
      await user.click(await screen.findByRole("button", { name: "Notifications, alerts need attention" }));
      expect(screen.getByRole("link", { name: /Spend on Research/ })).toHaveAttribute(
        "href",
        `/ui/alerts?alert=${performanceAlert.id}`,
      );
      expect(alertRequests).toHaveLength(1);
      const query = new URL(alertRequests[0]).searchParams;
      expect(query.get("status")).toBe("open");
      expect(query.get("type")).toBe("performance");
      openAlerts = [];
      await client.invalidateQueries({ queryKey: ["alerts"] });
      expect(await screen.findByText("No open alerts.")).toBeVisible();
      expect(screen.queryByRole("link", { name: /Spend on Research/ })).not.toBeInTheDocument();
      client.clear();
    },
  );

  it("hides cached performance alerts when refreshing fails", async () => {
    const { user, client } = renderHeader("example-session");
    await user.click(await screen.findByRole("button", { name: "Notifications, alerts need attention" }));
    expect(screen.getByRole("link", { name: /Spend on Research/ })).toHaveTextContent("$1,200.00 vs. $200.00 usual");
    rejectAlerts = true;
    await client.invalidateQueries({ queryKey: ["alerts"] });
    expect(await screen.findByText("Could not load performance alerts.")).toBeVisible();
    expect(screen.queryByRole("link", { name: /Spend on Research/ })).not.toBeInTheDocument();
    expect(screen.queryByText("No open alerts.")).not.toBeInTheDocument();
    client.clear();
  });

  it.each([false, true])("reports deprecation failures with performance failure %s", async (performanceFails) => {
    openAlerts = [];
    rejectAlerts = performanceFails;
    const { user, client } = renderHeader("example-session");
    await user.click(screen.getByRole("button", { name: /Notifications/ }));
    if (performanceFails) {
      expect(await screen.findByText("Could not load performance alerts.")).toBeVisible();
    } else {
      expect(await screen.findByText("No open alerts.")).toBeVisible();
    }
    rejectDeprecations = true;
    await client.invalidateQueries({ queryKey: ["deprecationAlerts"] });
    expect(await screen.findByText("Could not load model deprecations.")).toBeVisible();
    expect(screen.queryByText("No open alerts.")).not.toBeInTheDocument();
    client.clear();
  });

  it.each(["internal_user", "org_admin"])("does not request performance alerts for %s", async (userRole) => {
    role = userRole;
    const { user, client } = renderHeader("example-session");
    await user.click(screen.getByRole("button", { name: /Notifications/ }));
    expect(await screen.findByRole("link", { name: /Gateway update/ })).toBeVisible();
    expect(alertRequests).toHaveLength(0);
    expect(screen.queryByRole("link", { name: /Spend on Research/ })).not.toBeInTheDocument();
    client.clear();
  });
});

it("requires login when clicking the current worker discovers an address change", async () => {
  sessionStorage.setItem("litellm_selected_worker_id", "primary");
  switchToWorkerUrl(workerA);
  storeLoginToken(tokenA, { id: "primary", url: workerA });
  const { user } = renderHeader();
  await user.click(await screen.findByRole("combobox", { name: "Worker" }));
  registeredWorkerA = "http://new-primary.test";
  await user.click(await screen.findByRole("option", { name: "Primary worker" }));

  await waitFor(() => expect(assign).toHaveBeenCalledWith("/ui/login/?worker=primary"));
  expect(sessionStorage.getItem("litellm_worker_url")).toBeNull();
  expect(sessionStorage.getItem("litellm_worker_sessions")).toBeNull();
  expect(getCookie("token")).toBeNull();
  expect(getProxyBaseUrl()).not.toBe(workerA);
  expect(workerRequests).toEqual([]);
});
