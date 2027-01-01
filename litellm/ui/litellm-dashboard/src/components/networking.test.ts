import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { clearTokenCookies } from "@/utils/cookieUtils";
import * as Networking from "./networking";
import { uiHref } from "@/utils/uiHref";

vi.mock("@/utils/cookieUtils", () => ({
  clearTokenCookies: vi.fn(),
  getCookie: vi.fn(),
  storeLoginToken: vi.fn(),
}));

describe("networking - expired session handling", () => {
  const originalFetch = global.fetch;

  beforeEach(() => {
    vi.clearAllMocks();
  });

  afterEach(() => {
    global.fetch = originalFetch;
  });

  const loadFreshHandleError = async () => {
    vi.resetModules();
    const fresh = await import("./networking");
    return fresh.handleError;
  };

  const stubLocation = (pathname: string, search: string, hash: string) => {
    const location = { pathname, search, hash, href: "" };
    vi.stubGlobal("window", { location });
    return location;
  };

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("keeps the query string and hash on the redirect after session expiry", async () => {
    const handleError = await loadFreshHandleError();
    const location = stubLocation("/ui/api-keys/", "?filter_team=t1&page=2", "#row-3");

    await handleError("Authentication Error - Expired Key");

    expect(location.href).toBe("/ui/api-keys/?filter_team=t1&page=2#row-3");
    expect(clearTokenCookies).toHaveBeenCalledOnce();
  });

  it("does not navigate or clear cookies for other errors", async () => {
    const handleError = await loadFreshHandleError();
    const location = stubLocation("/ui/api-keys/", "?filter_team=t1&page=2", "");

    await handleError("Some other error");

    expect(location.href).toBe("");
    expect(clearTokenCookies).not.toHaveBeenCalled();
  });

  it("should surface backend detail error when updateSSOSettings fails", async () => {
    expect.hasAssertions();

    const backendError = {
      detail: {
        error: "Set `'STORE_MODEL_IN_DB='True'` in your env to enable this feature.",
      },
    };

    const mockFetch = vi.fn().mockResolvedValue({
      ok: false,
      json: vi.fn().mockResolvedValue(backendError),
    } as any);

    global.fetch = mockFetch as any;

    try {
      await Networking.updateSSOSettings("token", { some: "setting" });
    } catch (error) {
      const thrownError = error as any;
      expect(thrownError).toBeInstanceOf(Error);
      expect(thrownError.message).toBe(backendError.detail.error);
      expect(thrownError.detail).toEqual(backendError.detail);
      expect(thrownError.rawError).toEqual(backendError);
    }

    expect(mockFetch).toHaveBeenCalledOnce();
  });
});

describe("loginCall - storeLoginToken integration", () => {
  const originalFetch = global.fetch;

  beforeEach(() => {
    vi.clearAllMocks();
  });

  afterEach(() => {
    global.fetch = originalFetch;
  });

  it("calls storeLoginToken when response includes token", async () => {
    global.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ redirect_url: "/ui/?login=success", token: "my-jwt" }),
    }) as any;
    const { storeLoginToken } = await import("@/utils/cookieUtils");
    await Networking.loginCall("admin", "pass");
    expect(storeLoginToken).toHaveBeenCalledWith("my-jwt");
  });

  it("does not call storeLoginToken when response has no token", async () => {
    global.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ redirect_url: "/ui/?login=success" }),
    }) as any;
    const { storeLoginToken } = await import("@/utils/cookieUtils");
    await Networking.loginCall("admin", "pass");
    expect(storeLoginToken).not.toHaveBeenCalled();
  });

  it("accepts the worker session cookie when exchanging a password login code", async () => {
    const fetchMock = vi
      .fn<typeof fetch>()
      .mockResolvedValueOnce(Response.json({ code: "worker-login-code" }))
      .mockResolvedValueOnce(Response.json({ token: "worker-session" }));
    global.fetch = fetchMock;

    await Networking.loginCall("admin", "pass", true);

    expect(fetchMock).toHaveBeenNthCalledWith(
      2,
      expect.stringMatching(/\/v3\/login\/exchange$/),
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({ code: "worker-login-code" }),
        credentials: "include",
      }),
    );
  });
});

describe("getWorkersForLogout", () => {
  afterEach(() => vi.unstubAllGlobals());

  it.each([
    { status: 503, workers: null },
    { status: 200, workers: [] },
  ])("distinguishes a discovery response with status $status from an empty registry", async ({ status, workers }) => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) =>
        url.includes("/.well-known/")
          ? Response.json({ is_control_plane: true, workers: [] }, { status })
          : new Response(null, { status: 404 }),
      ),
    );

    await expect(Networking.getWorkersForLogout()).resolves.toEqual(workers);
  });
});

describe("exchangeLoginCode - storeLoginToken integration", () => {
  const originalFetch = global.fetch;

  beforeEach(() => {
    vi.clearAllMocks();
  });

  afterEach(() => {
    global.fetch = originalFetch;
  });

  it("calls storeLoginToken when exchange response includes token", async () => {
    global.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ token: "sso-jwt" }),
    }) as unknown as typeof global.fetch;
    const { storeLoginToken } = await import("@/utils/cookieUtils");
    const token = await Networking.exchangeLoginCode("some-login-code");
    expect(token).toBe("sso-jwt");
    expect(storeLoginToken).toHaveBeenCalledWith("sso-jwt");
  });

  it("does not call storeLoginToken when exchange response has no token", async () => {
    global.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({}),
    }) as unknown as typeof global.fetch;
    const { storeLoginToken } = await import("@/utils/cookieUtils");
    const token = await Networking.exchangeLoginCode("some-login-code");
    expect(token).toBeUndefined();
    expect(storeLoginToken).not.toHaveBeenCalled();
  });
});

describe("modelInfoCall", () => {
  let currentFetch: typeof global.fetch;

  beforeEach(() => {
    currentFetch = global.fetch;
  });

  afterEach(() => {
    global.fetch = currentFetch;
  });

  it("sends the exact model name as the model query param and leaves search alone", async () => {
    const mockFetch = vi.fn().mockResolvedValue({ ok: true, json: vi.fn().mockResolvedValue({ data: [] }) } as any);
    global.fetch = mockFetch as any;

    await Networking.modelInfoCall(
      "token",
      "user",
      "Admin",
      2,
      25,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      true,
      "gpt-4",
    );

    const parsed = new URL(mockFetch.mock.calls[0][0] as string, "http://example.com");
    expect(parsed.pathname).toBe("/v2/model/info");
    expect(parsed.searchParams.get("model")).toBe("gpt-4");
    expect(parsed.searchParams.has("search")).toBe(false);
    expect(parsed.searchParams.get("page")).toBe("2");
    expect(parsed.searchParams.get("exclude_auto_routers")).toBe("true");
    expect(parsed.searchParams.get("include_team_models")).toBe("true");
  });

  it("sends include_team_models=false when includeTeamModels option is false", async () => {
    const mockFetch = vi.fn().mockResolvedValue(new Response(JSON.stringify({ data: [] }), { status: 200 }));
    global.fetch = mockFetch as any;

    await Networking.modelInfoCall(
      "token",
      "user",
      "Admin",
      1,
      1000,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      { includeTeamModels: false, suppressToast: true },
    );

    const parsed = new URL(mockFetch.mock.calls[0][0] as string, "http://example.com");
    expect(parsed.pathname).toBe("/v2/model/info");
    expect(parsed.searchParams.get("include_team_models")).toBe("false");
  });
});

describe("modelHubCall", () => {
  let currentFetch: typeof global.fetch;

  beforeEach(() => {
    currentFetch = global.fetch;
  });

  afterEach(() => {
    global.fetch = currentFetch;
  });

  it.each([
    ["scopes the listing to the given team", "team-1", "team-1"],
    ["sends no team scope without a team", undefined, null],
  ])("%s", async (_name, teamId, expected) => {
    const mockFetch = vi.fn().mockResolvedValue(new Response(JSON.stringify({ data: [] }), { status: 200 }));
    global.fetch = mockFetch as any;

    await Networking.modelHubCall("token", teamId);

    const parsed = new URL(mockFetch.mock.calls[0][0] as string, "http://example.com");
    expect(parsed.pathname).toBe("/model_group/info");
    expect(parsed.searchParams.get("team_id")).toBe(expected);
  });
});

describe("createGuardrailCall", () => {
  let currentFetch: typeof global.fetch;

  beforeEach(() => {
    currentFetch = global.fetch;
  });

  afterEach(() => {
    global.fetch = currentFetch;
  });

  it("asks for JSON, since POST /guardrails shares its path with the dashboard's guardrails page", async () => {
    const mockFetch = vi.fn().mockResolvedValue({ ok: true, json: vi.fn().mockResolvedValue({}) });
    global.fetch = mockFetch as unknown as typeof global.fetch;

    await Networking.createGuardrailCall("token", { guardrail_name: "my-guard" });

    const [url, init] = mockFetch.mock.calls[0] as [string, RequestInit];
    expect(new URL(url, "http://example.com").pathname).toBe("/guardrails");
    expect(init.method).toBe("POST");
    expect(new Headers(init.headers).get("Accept")).toBe("application/json");
  });
});

describe("UI config and public endpoints", () => {
  const originalFetch = global.fetch;

  const setupMockFetch = (responses: Array<{ url: string; data: any }>) => {
    const mockFetch = vi.fn().mockImplementation((url: string) => {
      const response = responses.find((r) => url.includes(r.url));
      if (response) {
        return Promise.resolve({
          ok: true,
          json: vi.fn().mockResolvedValue(response.data),
          text: vi.fn().mockResolvedValue(JSON.stringify(response.data)),
        } as any);
      }
      return Promise.resolve({
        ok: true,
        json: vi.fn().mockResolvedValue({}),
        text: vi.fn().mockResolvedValue("{}"),
      } as any);
    });
    global.fetch = mockFetch as any;
    return mockFetch;
  };

  beforeEach(() => {
    vi.clearAllMocks();
  });

  afterEach(() => {
    global.fetch = originalFetch;
  });

  it("should use proxyBaseURL and server_root_path for /public/providers/fields when server_root_path is defined", async () => {
    const uiConfig = {
      server_root_path: "/api/v1",
      proxy_base_url: "https://example.com",
    };

    const mockFetch = setupMockFetch([
      { url: "/litellm/.well-known/litellm-ui-config", data: uiConfig },
      { url: "/public/providers/fields", data: [] },
    ]);

    // First call getUiConfig to set up proxyBaseUrl
    await Networking.getUiConfig();

    // Then call the public endpoint
    await Networking.getProviderCreateMetadata();

    expect(mockFetch).toHaveBeenCalledTimes(3);
    const publicEndpointCall = mockFetch.mock.calls.find((call) =>
      (call[0] as string).includes("/public/providers/fields"),
    );
    expect(publicEndpointCall).toBeDefined();
    const calledUrl = publicEndpointCall![0] as string;
    expect(calledUrl).toBe("https://example.com/api/v1/public/providers/fields");
  });

  it("should use proxyBaseURL and server_root_path for /public/model_hub/info when server_root_path is defined", async () => {
    const uiConfig = {
      server_root_path: "/api/v1",
      proxy_base_url: "https://example.com",
    };

    const mockFetch = setupMockFetch([
      { url: "/litellm/.well-known/litellm-ui-config", data: uiConfig },
      { url: "/public/model_hub/info", data: {} },
    ]);

    await Networking.getUiConfig();
    await Networking.getPublicModelHubInfo();

    expect(mockFetch).toHaveBeenCalledTimes(3);
    const publicEndpointCall = mockFetch.mock.calls.find((call) =>
      (call[0] as string).includes("/public/model_hub/info"),
    );
    expect(publicEndpointCall).toBeDefined();
    const calledUrl = publicEndpointCall![0] as string;
    expect(calledUrl).toBe("https://example.com/api/v1/public/model_hub/info");
  });

  it("should use proxyBaseURL and server_root_path for /public/model_hub when server_root_path is defined", async () => {
    const uiConfig = {
      server_root_path: "/api/v1",
      proxy_base_url: "https://example.com",
    };

    const mockFetch = setupMockFetch([
      { url: "/litellm/.well-known/litellm-ui-config", data: uiConfig },
      { url: "/public/model_hub", data: [] },
    ]);

    await Networking.getUiConfig();
    await Networking.modelHubPublicModelsCall();

    expect(mockFetch).toHaveBeenCalledTimes(3);
    const publicEndpointCall = mockFetch.mock.calls.find(
      (call) => (call[0] as string).includes("/public/model_hub") && !(call[0] as string).includes("/info"),
    );
    expect(publicEndpointCall).toBeDefined();
    const calledUrl = publicEndpointCall![0] as string;
    expect(calledUrl).toBe("https://example.com/api/v1/public/model_hub");
  });

  it("should use proxyBaseURL and server_root_path for /public/agent_hub when server_root_path is defined", async () => {
    const uiConfig = {
      server_root_path: "/api/v1",
      proxy_base_url: "https://example.com",
    };

    const mockFetch = setupMockFetch([
      { url: "/litellm/.well-known/litellm-ui-config", data: uiConfig },
      { url: "/public/agent_hub", data: [] },
    ]);

    await Networking.getUiConfig();
    await Networking.agentHubPublicModelsCall();

    expect(mockFetch).toHaveBeenCalledTimes(3);
    const publicEndpointCall = mockFetch.mock.calls.find((call) => (call[0] as string).includes("/public/agent_hub"));
    expect(publicEndpointCall).toBeDefined();
    const calledUrl = publicEndpointCall![0] as string;
    expect(calledUrl).toBe("https://example.com/api/v1/public/agent_hub");
  });

  it("should use proxyBaseURL and server_root_path for /public/mcp_hub when server_root_path is defined", async () => {
    const uiConfig = {
      server_root_path: "/api/v1",
      proxy_base_url: "https://example.com",
    };

    const mockFetch = setupMockFetch([
      { url: "/litellm/.well-known/litellm-ui-config", data: uiConfig },
      { url: "/public/mcp_hub", data: [] },
    ]);

    await Networking.getUiConfig();
    await Networking.mcpHubPublicServersCall();

    expect(mockFetch).toHaveBeenCalledTimes(3);
    const publicEndpointCall = mockFetch.mock.calls.find((call) => (call[0] as string).includes("/public/mcp_hub"));
    expect(publicEndpointCall).toBeDefined();
    const calledUrl = publicEndpointCall![0] as string;
    expect(calledUrl).toBe("https://example.com/api/v1/public/mcp_hub");
  });

  it("should not include server_root_path when it is root path", async () => {
    const uiConfig = {
      server_root_path: "/",
      proxy_base_url: "https://example.com",
    };

    const mockFetch = setupMockFetch([
      { url: "/litellm/.well-known/litellm-ui-config", data: uiConfig },
      { url: "/public/providers/fields", data: [] },
    ]);

    await Networking.getUiConfig();
    await Networking.getProviderCreateMetadata();

    expect(mockFetch).toHaveBeenCalledTimes(3);
    const publicEndpointCall = mockFetch.mock.calls.find((call) =>
      (call[0] as string).includes("/public/providers/fields"),
    );
    expect(publicEndpointCall).toBeDefined();
    const calledUrl = publicEndpointCall![0] as string;
    expect(calledUrl).toBe("https://example.com/public/providers/fields");
  });

  it("should return UI config from getUiConfig", async () => {
    const uiConfig = {
      server_root_path: "/api/v1",
      proxy_base_url: "https://example.com",
    };

    const mockFetch = setupMockFetch([{ url: "/litellm/.well-known/litellm-ui-config", data: uiConfig }]);

    const result = await Networking.getUiConfig();

    expect(mockFetch).toHaveBeenCalledTimes(2);
    expect(result).toEqual(uiConfig);
    const configCall = mockFetch.mock.calls.find((call) =>
      (call[0] as string).includes("/litellm/.well-known/litellm-ui-config"),
    );
    expect(configCall).toBeDefined();
  });

  it("updates serverRootPath so path-based nav links carry the root path", async () => {
    const uiConfig = {
      server_root_path: "/litellm",
      proxy_base_url: "https://example.com",
    };

    setupMockFetch([{ url: "/litellm/.well-known/litellm-ui-config", data: uiConfig }]);

    await Networking.getUiConfig();

    expect(Networking.serverRootPath).toBe("/litellm");
    expect(uiHref("logs")).toBe("/litellm/ui/logs");
  });

  it("sends model group connection probes to the configured gateway", async () => {
    const uiConfig = {
      server_root_path: "",
      proxy_base_url: "https://backend.example.com",
      gateway_base_url: "https://gateway.example.com",
    };
    const mockFetch = setupMockFetch([{ url: "/litellm/.well-known/litellm-ui-config", data: uiConfig }]);

    await Networking.getUiConfig();
    expect(await Networking.testModelGroupConnection("token", "chat-model", "chat")).toEqual({ status: "success" });
    expect(await Networking.testModelGroupConnection("token", "embedding-model", "embedding")).toEqual({
      status: "success",
    });

    const requestedUrls = mockFetch.mock.calls.map(([url]) => String(url));
    expect(requestedUrls).toContain("https://gateway.example.com/v1/chat/completions");
    expect(requestedUrls).toContain("https://gateway.example.com/v1/embeddings");
  });

  it("falls back to the proxy URL for model group probes when the gateway is unset", async () => {
    const uiConfig = {
      server_root_path: "",
      proxy_base_url: "https://backend.example.com",
    };
    const mockFetch = setupMockFetch([{ url: "/litellm/.well-known/litellm-ui-config", data: uiConfig }]);

    await Networking.getUiConfig();
    expect(await Networking.testModelGroupConnection("token", "embedding-model", "embedding")).toEqual({
      status: "success",
    });

    const requestedUrls = mockFetch.mock.calls.map(([url]) => String(url));
    expect(requestedUrls).toContain("https://backend.example.com/v1/embeddings");
  });
});

describe("individualModelHealthCheckCall", () => {
  const originalFetch = global.fetch;

  beforeEach(() => {
    vi.clearAllMocks();
  });

  afterEach(() => {
    global.fetch = originalFetch;
  });

  it("should call /health with model_id query param so health checks run by deployment id", async () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
      json: vi.fn().mockResolvedValue({
        healthy_count: 1,
        unhealthy_count: 0,
        healthy_endpoints: [],
        unhealthy_endpoints: [],
      }),
    } as any);
    global.fetch = mockFetch as any;

    await Networking.individualModelHealthCheckCall("token-123", "deployment-abc-456");

    expect(mockFetch).toHaveBeenCalledOnce();
    const [url] = mockFetch.mock.calls[0];
    const urlStr = typeof url === "string" ? url : (url as Request).url;
    expect(urlStr).toContain("health");
    const parsed = typeof url === "string" ? new URL(url, "http://example.com") : new URL((url as Request).url);
    expect(parsed.searchParams.get("model_id")).toBe("deployment-abc-456");
    expect(parsed.searchParams.has("model")).toBe(false);
  });

  it("should encode model_id in URL", async () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
      json: vi.fn().mockResolvedValue({
        healthy_count: 0,
        unhealthy_count: 0,
        healthy_endpoints: [],
        unhealthy_endpoints: [],
      }),
    } as any);
    global.fetch = mockFetch as any;

    await Networking.individualModelHealthCheckCall("token", "id/with/slashes");

    const [url] = mockFetch.mock.calls[0];
    const parsed = typeof url === "string" ? new URL(url, "http://example.com") : new URL((url as Request).url);
    expect(parsed.searchParams.get("model_id")).toBe("id/with/slashes");
  });
});

describe("teamInfoCall", () => {
  const originalFetch = global.fetch;

  beforeEach(() => {
    vi.clearAllMocks();
  });

  afterEach(() => {
    global.fetch = originalFetch;
  });

  it("should URL-encode team_id query param to handle special characters safely", async () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
      text: vi.fn().mockResolvedValue(JSON.stringify({ team_id: "team with spaces & special?chars" })),
    } as any);
    global.fetch = mockFetch as any;

    const teamID = "team with spaces & special?chars";
    await Networking.teamInfoCall("token", teamID);

    expect(mockFetch).toHaveBeenCalledOnce();
    const [url] = mockFetch.mock.calls[0];
    const urlStr = typeof url === "string" ? url : (url as Request).url;
    const parsed = typeof url === "string" ? new URL(url, "http://example.com") : new URL((url as Request).url);

    expect(urlStr).toContain("/team/info");
    // Special characters are encoded (not present raw) and round-trip back to the original
    expect(urlStr).not.toContain("team with spaces");
    expect(parsed.searchParams.get("team_id")).toBe(teamID);
  });

  it("passes key_limit when requested", async () => {
    const mockFetch = vi.spyOn(global, "fetch").mockResolvedValue(new Response("{}", { status: 200 }));

    try {
      await Networking.teamInfoCall("token", "team-1", { keyLimit: 1 });

      const [url] = mockFetch.mock.calls[0];
      const parsed = url instanceof Request ? new URL(url.url) : new URL(url.toString(), "http://example.com");
      expect(parsed.searchParams.get("key_limit")).toBe("1");
    } finally {
      mockFetch.mockRestore();
    }
  });

  it("asks the proxy to skip the roster only when includeMembers is false", async () => {
    const mockFetch = vi.spyOn(global, "fetch").mockImplementation(async () => new Response("{}", { status: 200 }));

    try {
      await Networking.teamInfoCall("token", "team-1", { includeMembers: false });
      await Networking.teamInfoCall("token", "team-1", { includeMembers: true });
      await Networking.teamInfoCall("token", "team-1");

      const includeMembers = mockFetch.mock.calls.map(([url]) =>
        (url instanceof Request ? new URL(url.url) : new URL(url.toString(), "http://example.com")).searchParams.get(
          "include_members",
        ),
      );
      expect(includeMembers).toEqual(["false", null, null]);
    } finally {
      mockFetch.mockRestore();
    }
  });

  it("should not append team_id when teamID is null", async () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
      text: vi.fn().mockResolvedValue("{}"),
    } as any);
    global.fetch = mockFetch as any;

    await Networking.teamInfoCall("token", null);

    expect(mockFetch).toHaveBeenCalledOnce();
    const [url] = mockFetch.mock.calls[0];
    const parsed = typeof url === "string" ? new URL(url, "http://example.com") : new URL((url as Request).url);
    expect(parsed.searchParams.has("team_id")).toBe(false);
    expect(parsed.searchParams.has("key_limit")).toBe(false);
  });
});

describe("uiSpendLogsCall exclude_internal_health_checks serialization", () => {
  const originalFetch = global.fetch;

  beforeEach(() => {
    vi.clearAllMocks();
  });

  afterEach(() => {
    global.fetch = originalFetch;
  });

  const mockOkFetch = () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
      json: vi.fn().mockResolvedValue({ data: [], total: 0, page: 1, page_size: 50, total_pages: 0 }),
    } as any);
    global.fetch = mockFetch as any;
    return mockFetch;
  };

  const callWith = (params: Parameters<typeof Networking.uiSpendLogsCall>[0]["params"]) =>
    Networking.uiSpendLogsCall({
      accessToken: "token",
      start_date: "2026-01-01 00:00:00",
      end_date: "2026-01-02 00:00:00",
      params,
    });

  const lastUrl = (mockFetch: ReturnType<typeof vi.fn>) => {
    const [url] = mockFetch.mock.calls.at(-1) ?? [];
    return new URL(url as string, "http://example.com");
  };

  it("appends exclude_internal_health_checks=true when the toggle is on", async () => {
    const mockFetch = mockOkFetch();

    await callWith({ exclude_internal_health_checks: true });

    expect(lastUrl(mockFetch).searchParams.get("exclude_internal_health_checks")).toBe("true");
  });

  it("omits exclude_internal_health_checks when the toggle is off", async () => {
    const mockFetch = mockOkFetch();

    await callWith({ exclude_internal_health_checks: false });

    expect(lastUrl(mockFetch).searchParams.has("exclude_internal_health_checks")).toBe(false);
  });

  it("omits exclude_internal_health_checks when the param is absent", async () => {
    const mockFetch = mockOkFetch();

    await callWith({});

    expect(lastUrl(mockFetch).searchParams.has("exclude_internal_health_checks")).toBe(false);
  });

  it("stops waiting on the proxy once the caller aborts the request", async () => {
    const controller = new AbortController();
    global.fetch = vi.fn<typeof fetch>(
      (_url, init) =>
        new Promise((_resolve, reject) => {
          init?.signal?.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")));
        }),
    );
    const consoleError = vi.spyOn(console, "error").mockImplementation(() => {});
    const request = {
      accessToken: "token",
      start_date: "2026-01-01 00:00:00",
      end_date: "2026-01-02 00:00:00",
      signal: controller.signal,
    };

    const pending = Networking.uiSpendLogsCall(request);
    controller.abort();

    await expect(pending).rejects.toMatchObject({ name: "AbortError" });
    consoleError.mockRestore();
  });
});

describe("uiSpendLogDetailsCall", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it.each(["chatcmpl-123#a1", "chatcmpl-123?a=1", "chatcmpl-123%41b", "chatcmpl-123 a&b"])(
    "requests the details of %s with the full request id and start date",
    async (logId) => {
      const mockFetch = vi.fn().mockResolvedValue({ ok: true, json: vi.fn().mockResolvedValue({ id: logId }) });
      vi.stubGlobal("fetch", mockFetch);

      await Networking.uiSpendLogDetailsCall("token", logId, "2026-01-01 00:00:00");

      const url = new URL(String(mockFetch.mock.calls.at(-1)?.[0]), "http://example.com");
      expect(decodeURIComponent(url.pathname.split("/spend/logs/ui/")[1])).toBe(logId);
      expect(url.hash).toBe("");
      expect([...url.searchParams.entries()]).toEqual([["start_date", "2026-01-01 00:00:00"]]);
    },
  );
});

describe("sessionSpendLogsCall", () => {
  const originalFetch = global.fetch;

  beforeEach(() => {
    vi.clearAllMocks();
  });

  afterEach(() => {
    global.fetch = originalFetch;
  });

  it("should request the first page with defaults so the caller can page through the session", async () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
      json: vi.fn().mockResolvedValue({ data: [], total: 0, page: 1, page_size: 100, total_pages: 1 }),
    } as any);
    global.fetch = mockFetch as any;

    await Networking.sessionSpendLogsCall("token", "session-123");

    expect(mockFetch).toHaveBeenCalledOnce();
    const [url] = mockFetch.mock.calls[0];
    const urlStr = typeof url === "string" ? url : (url as Request).url;
    const parsed = typeof url === "string" ? new URL(url, "http://example.com") : new URL((url as Request).url);

    expect(urlStr).toContain("/spend/logs/session/ui");
    expect(parsed.searchParams.get("session_id")).toBe("session-123");
    expect(parsed.searchParams.get("page")).toBe("1");
    expect(parsed.searchParams.get("page_size")).toBe("100");
  });

  it("should pass explicit page and page_size query params for later pages", async () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
      json: vi.fn().mockResolvedValue({ data: [], total: 250, page: 3, page_size: 100, total_pages: 3 }),
    } as any);
    global.fetch = mockFetch as any;

    await Networking.sessionSpendLogsCall("token", "session-123", 3, 100);

    const [url] = mockFetch.mock.calls[0];
    const parsed = typeof url === "string" ? new URL(url, "http://example.com") : new URL((url as Request).url);
    expect(parsed.searchParams.get("page")).toBe("3");
    expect(parsed.searchParams.get("page_size")).toBe("100");
  });
});

describe("buildModelGroupTestRequest", () => {
  it("builds a chat completion request with NO max_tokens (reasoning models 400 on a tiny cap)", () => {
    const { path, body } = Networking.buildModelGroupTestRequest("o3", "chat");
    expect(path).toBe("/v1/chat/completions");
    expect(body).toEqual({ model: "o3", messages: [{ role: "user", content: "test from litellm" }] });
    expect(body).not.toHaveProperty("max_tokens");
    expect(body).not.toHaveProperty("max_completion_tokens");
  });

  it("builds an embeddings request for embedding mode", () => {
    const { path, body } = Networking.buildModelGroupTestRequest("text-embedding-3-small", "embedding");
    expect(path).toBe("/v1/embeddings");
    expect(body).toEqual({ model: "text-embedding-3-small", input: "test from litellm" });
  });

  it("adds classifier request parameters to a chat probe", () => {
    const { body } = Networking.buildModelGroupTestRequest("gpt-5-mini", "chat", { reasoning_effort: "low" });
    expect(body).toEqual({
      model: "gpt-5-mini",
      messages: [{ role: "user", content: "test from litellm" }],
      reasoning_effort: "low",
    });
  });
});

describe("testMCPToolsListRequest auth headers", () => {
  const originalFetch = global.fetch;

  const captureFetch = () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      headers: { get: () => "application/json" },
      json: vi.fn().mockResolvedValue({ tools: [] }),
    } as any);
    global.fetch = mockFetch as any;
    return mockFetch;
  };

  const sentHeaders = (mockFetch: ReturnType<typeof vi.fn>): Record<string, string> =>
    (mockFetch.mock.calls[0][1] as RequestInit).headers as Record<string, string>;

  afterEach(() => {
    Networking.setGlobalLitellmHeaderName("Authorization");
    global.fetch = originalFetch;
  });

  it("sends the litellm key under a custom litellm_key_header_name even when an upstream OAuth token uses Authorization", async () => {
    Networking.setGlobalLitellmHeaderName("x-litellm-key");
    const mockFetch = captureFetch();

    await Networking.testMCPToolsListRequest("sk-key", {}, "upstream-oauth-token");

    const headers = sentHeaders(mockFetch);
    expect(headers["x-litellm-key"]).toBe("Bearer sk-key");
    expect(headers["Authorization"]).toBe("Bearer upstream-oauth-token");
  });

  it("Bearer-prefixes x-litellm-api-key when it is the configured key header (raw values fail _get_bearer_token)", async () => {
    Networking.setGlobalLitellmHeaderName("x-litellm-api-key");
    const mockFetch = captureFetch();

    await Networking.testMCPToolsListRequest("sk-key", {}, "upstream-oauth-token");

    const headers = sentHeaders(mockFetch);
    expect(headers["x-litellm-api-key"]).toBe("Bearer sk-key");
    expect(headers["Authorization"]).toBe("Bearer upstream-oauth-token");
  });

  it("never clobbers the upstream OAuth token on default deployments", async () => {
    const mockFetch = captureFetch();

    await Networking.testMCPToolsListRequest("sk-key", {}, "upstream-oauth-token");

    const headers = sentHeaders(mockFetch);
    expect(headers["Authorization"]).toBe("Bearer upstream-oauth-token");
    expect(headers["x-litellm-api-key"]).toBe("sk-key");
  });

  it("sends the litellm key as the bearer on default deployments without an OAuth token", async () => {
    const mockFetch = captureFetch();

    await Networking.testMCPToolsListRequest("sk-key", {});

    const headers = sentHeaders(mockFetch);
    expect(headers["Authorization"]).toBe("Bearer sk-key");
  });
});

describe("installMCPServers", () => {
  afterEach(() => vi.unstubAllGlobals());

  it.each([400, 401, 403, 422])("keeps every selected server retryable after HTTP %i", async (status) => {
    const send = vi.fn().mockResolvedValue(Response.json({ detail: "Install rejected" }, { status }));
    vi.stubGlobal("fetch", send);
    const payload = { servers: ["notion", "linear"], access_groups: [], allow_all_keys: false };
    await expect(Networking.installMCPServers("token", payload)).resolves.toEqual({
      imported: [],
      skipped: [],
      errors: [
        { name: "notion", error: "Install rejected" },
        { name: "linear", error: "Install rejected" },
      ],
    });
    expect(send).toHaveBeenCalledOnce();
  });

  it.each([408, 503])("keeps an uncertain HTTP %i outcome unconfirmed", async (status) => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(null, { status })));
    const payload = { servers: ["notion"], access_groups: [], allow_all_keys: false };
    await expect(Networking.installMCPServers("token", payload)).resolves.toBeNull();
  });

  it("reports a lost response as unconfirmed without sending another install", async () => {
    const send = vi.fn().mockRejectedValue(new TypeError("offline"));
    vi.stubGlobal("fetch", send);
    const payload = { servers: ["notion"], access_groups: [], allow_all_keys: false };
    await expect(Networking.installMCPServers("token", payload)).resolves.toBeNull();
    expect(send).toHaveBeenCalledOnce();
    expect(send).toHaveBeenCalledWith(
      expect.stringContaining("/v1/mcp/server/install"),
      expect.objectContaining({ method: "POST", body: JSON.stringify(payload) }),
    );
  });
});

describe("fetchMCPServerHealth", () => {
  const originalFetch = global.fetch;

  afterEach(() => {
    global.fetch = originalFetch;
  });

  it.each([{ serverIds: undefined }, { serverIds: [] }, { serverIds: ["server one", "server&two"] }])(
    "opts into reachability while preserving requested servers: $serverIds",
    async ({ serverIds }) => {
      const mockFetch = vi.fn<typeof fetch>().mockResolvedValue(new Response("[]", { status: 200 }));
      global.fetch = mockFetch;

      await Networking.fetchMCPServerHealth("test-token", serverIds);

      expect(mockFetch).toHaveBeenCalledOnce();
      const url = new URL(String(mockFetch.mock.calls[0][0]), "http://localhost");
      expect(url.pathname).toMatch(/\/v1\/mcp\/server\/health$/);
      expect(url.searchParams.get("include_reachability")).toBe("true");
      expect(url.searchParams.getAll("server_ids")).toEqual(serverIds ?? []);
    },
  );
});

describe("getAutoRouterClassifierDefaultPromptCall", () => {
  const originalFetch = global.fetch;

  const captureFetch = () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      headers: { get: () => "application/json" },
      json: vi.fn().mockResolvedValue({ system_prompt: "rubric" }),
      text: vi.fn().mockResolvedValue(JSON.stringify({ system_prompt: "rubric" })),
    } as any);
    global.fetch = mockFetch as any;
    return mockFetch;
  };

  const requestedUrl = (mockFetch: ReturnType<typeof vi.fn>): string => String(mockFetch.mock.calls[0][0]);

  afterEach(() => {
    global.fetch = originalFetch;
  });

  it("sends renamed tiers as a JSON object so the rubric names them", async () => {
    const mockFetch = captureFetch();

    await Networking.getAutoRouterClassifierDefaultPromptCall("sk-key", 5, { SIMPLE: "Cheap" });

    const url = requestedUrl(mockFetch);
    expect(url).toContain("context_window_size=5");
    expect(decodeURIComponent(url)).toContain('tier_labels={"SIMPLE":"Cheap"}');
  });

  it("omits tier_labels entirely when nothing was renamed", async () => {
    const mockFetch = captureFetch();

    await Networking.getAutoRouterClassifierDefaultPromptCall("sk-key", 5);
    await Networking.getAutoRouterClassifierDefaultPromptCall("sk-key", 5, {});

    expect(requestedUrl(mockFetch)).not.toContain("tier_labels");
    expect(String(mockFetch.mock.calls[1][0])).not.toContain("tier_labels");
  });
});

describe("userListCall search serialization", () => {
  const originalFetch = global.fetch;

  afterEach(() => {
    global.fetch = originalFetch;
  });

  const mockOkFetch = () => {
    const emptyPage = { users: [], total: 0, page: 1, page_size: 25, total_pages: 0 };
    const body = JSON.stringify(emptyPage);
    const mockFetch = vi
      .fn()
      .mockResolvedValue(new Response(body, { headers: { "Content-Type": "application/json" } }));
    global.fetch = mockFetch;
    return mockFetch;
  };

  const lastParams = (mockFetch: ReturnType<typeof vi.fn>) => {
    const [url] = mockFetch.mock.calls.at(-1) ?? [];
    return new URL((url as Request).url).searchParams;
  };

  it("sends the combined search term as search, not user_email", async () => {
    const mockFetch = mockOkFetch();

    await Networking.userListCall("token", null, 1, 25, null, null, null, null, null, null, null, "a6f5c02b");

    expect(lastParams(mockFetch).get("search")).toBe("a6f5c02b");
    expect(lastParams(mockFetch).has("user_email")).toBe(false);
  });

  it("omits search when no search term is given and keeps user_email as before", async () => {
    const mockFetch = mockOkFetch();

    await Networking.userListCall("token", null, 1, 25, "ada@example.com");

    expect(lastParams(mockFetch).has("search")).toBe(false);
    expect(lastParams(mockFetch).get("user_email")).toBe("ada@example.com");
  });
});

describe("fetchMemoryList search serialization", () => {
  const originalFetch = global.fetch;

  afterEach(() => {
    global.fetch = originalFetch;
  });

  const mockOkFetch = () => {
    const emptyPage = { memories: [], total: 0 };
    const mockFetch = vi.fn().mockResolvedValue({ ok: true, json: vi.fn().mockResolvedValue(emptyPage) } as any);
    global.fetch = mockFetch as any;
    return mockFetch;
  };

  const lastParams = (mockFetch: ReturnType<typeof vi.fn>) => {
    const [url] = mockFetch.mock.calls.at(-1) ?? [];
    return new URL(url as string, "http://example.com").searchParams;
  };

  it("sends the search box value as search and omits key_prefix and key", async () => {
    const mockFetch = mockOkFetch();

    await Networking.fetchMemoryList("token", { search: "mem-abc123", page: 1, pageSize: 50 });

    const params = lastParams(mockFetch);
    expect(params.get("search")).toBe("mem-abc123");
    expect(params.has("key_prefix")).toBe(false);
    expect(params.has("key")).toBe(false);
    expect(params.get("page")).toBe("1");
    expect(params.get("page_size")).toBe("50");
  });

  it("keeps key_prefix and key working when no search is given", async () => {
    const mockFetch = mockOkFetch();

    await Networking.fetchMemoryList("token", { keyPrefix: "user:" });
    expect(lastParams(mockFetch).get("key_prefix")).toBe("user:");
    expect(lastParams(mockFetch).has("search")).toBe(false);

    await Networking.fetchMemoryList("token", { key: "user:profile" });
    expect(lastParams(mockFetch).get("key")).toBe("user:profile");
    expect(lastParams(mockFetch).has("search")).toBe(false);
  });
});

describe("userFilterUICall", () => {
  let currentFetch: typeof global.fetch;

  beforeEach(() => {
    currentFetch = global.fetch;
  });

  afterEach(() => {
    global.fetch = currentFetch;
  });

  it("forwards the search param to /user/filter/ui", async () => {
    const mockFetch = vi.fn().mockResolvedValue({ ok: true, text: async () => "[]" } as any);
    global.fetch = mockFetch as any;

    await Networking.userFilterUICall("sk-test", new URLSearchParams({ search: "svc" }));

    const parsed = new URL(mockFetch.mock.calls[0][0] as string, "http://localhost");
    expect(parsed.pathname).toContain("/user/filter/ui");
    expect(parsed.searchParams.get("search")).toBe("svc");
  });
});

describe("schema-bound dashboard responses", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("keeps null plugin metadata and source maps from the API", async () => {
    const plugin = {
      id: "plugin-1",
      name: "test-skill",
      enabled: true,
      version: null,
      description: null,
      created_at: null,
      updated_at: null,
      keywords: null,
      author: null,
      source: { source: "github", repo: "org/repo" },
    };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify({ plugins: [plugin], count: 1 }))));
    const result = await Networking.getClaudeCodePluginsList("explicit-token");
    expect(result.plugins[0]).toEqual(plugin);
  });

  it("validates agent metadata at the HTTP boundary", async () => {
    const agent = {
      agent_id: "agent-1",
      agent_name: "agent",
      enabled: true,
      execution_mode: "autonomous",
      identity_managed: false,
      jwt_auth_configured: false,
      agent_card_params: {},
      litellm_params: { model: 42 },
    };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify([agent]))));
    await expect(Networking.getAgentsList("explicit-token")).rejects.toThrow();
  });

  it("keeps nullable user fields without asserting they are strings", async () => {
    const user = { user_id: "user-1", user_email: null, user_role: null, created_at: null };
    const page = { users: [user], total: 1, page: 1, page_size: 25, total_pages: 1 };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify(page))));
    const result = await Networking.userListCall("explicit-token");
    expect(result.users[0]).toEqual(user);
  });
});

describe("modelCostMap", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("requests the catalog-only map when catalogOnly is set and the full map otherwise", async () => {
    const mockFetch = vi.fn().mockImplementation(async () => new Response(JSON.stringify({})));
    vi.stubGlobal("fetch", mockFetch);

    await Networking.modelCostMap(true);
    await Networking.modelCostMap();

    expect(mockFetch.mock.calls[0][0]).toMatch(/\/public\/litellm_model_cost_map\?catalog_only=true$/);
    expect(mockFetch.mock.calls[1][0]).toMatch(/\/public\/litellm_model_cost_map$/);
  });
});

describe("ragIngestCall", () => {
  let currentFetch: typeof global.fetch;

  beforeEach(() => {
    currentFetch = global.fetch;
  });

  afterEach(() => {
    global.fetch = currentFetch;
  });

  it("rejects with the proxy's error text when the detail is an object", async () => {
    const reason = "Error code: 404 - No vector store found with id 'vs_missing'";
    global.fetch = vi.fn().mockResolvedValue({
      ok: false,
      json: async () => ({ detail: { error: reason } }),
    } as any) as any;

    await expect(
      Networking.ragIngestCall("sk-test", new File(["text"], "doc.txt"), "openai", "vs_missing"),
    ).rejects.toThrow(reason);
  });
});

describe("getUiConfig runtime backend discovery", () => {
  const discoveryConfig = () => ({
    server_root_path: "/",
    proxy_base_url: null,
    gateway_base_url: null,
    auto_redirect_to_sso: false,
    admin_ui_disabled: false,
    sso_configured: false,
  });

  afterEach(() => {
    vi.unstubAllEnvs();
    vi.unstubAllGlobals();
    vi.resetModules();
  });

  const loadFreshNetworking = async (
    storage = new Map<string, string>(),
    assign = vi.fn(),
    href = "https://ui.example.com/ui/",
    reload = vi.fn(),
  ) => {
    const { origin, pathname, search } = new URL(href);
    vi.stubGlobal("window", {
      location: { origin, href, pathname, search, assign, reload },
      sessionStorage: {
        getItem: (key: string) => storage.get(key) ?? null,
        setItem: (key: string, value: string) => storage.set(key, value),
        removeItem: (key: string) => storage.delete(key),
        clear: () => storage.clear(),
      },
    });
    vi.stubEnv("NEXT_PUBLIC_BASE_URL", "");
    vi.stubEnv("NEXT_PUBLIC_USE_REWRITES", "true");
    vi.resetModules();
    return import("./networking");
  };

  const oldWorker = "https://old-worker.example.com";
  const newWorker = "https://new-worker.example.com";
  const workerStorage = () =>
    new Map([
      ["litellm_selected_worker_id", "primary"],
      ["litellm_worker_url", oldWorker],
    ]);
  const workerConfig = (url: string, serverRootPath = "/") => {
    const config = {
      ...discoveryConfig(),
      server_root_path: serverRootPath,
      is_control_plane: true,
      workers: [{ worker_id: "primary", url }],
    };
    return Response.json(config);
  };

  it("does not restore a stale worker base after a reload", async () => {
    const storage = workerStorage();
    const assign = vi.fn();
    const fetch = vi
      .fn()
      .mockResolvedValueOnce(new Response(null, { status: 404 }))
      .mockResolvedValueOnce(workerConfig(newWorker));
    vi.stubGlobal("fetch", fetch);
    const networking = await loadFreshNetworking(storage, assign);

    await networking.getUiConfig();

    expect(networking.getProxyBaseUrl()).toBe("https://ui.example.com");
    expect(storage.has("litellm_worker_url")).toBe(false);
    expect(storage.has("litellm_selected_worker_id")).toBe(false);
    expect(assign).toHaveBeenCalledExactlyOnceWith("/ui/login/?worker=primary");
    expect(fetch).toHaveBeenCalledTimes(2);
  });

  it("redirects an invalidated worker route to login under the discovered server root", async () => {
    const assign = vi.fn();
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValueOnce(new Response(null, { status: 404 }))
        .mockResolvedValueOnce(workerConfig(newWorker, "/team-x")),
    );
    const networking = await loadFreshNetworking(workerStorage(), assign, "https://ui.example.com/team-x/ui/");

    await networking.getUiConfig();

    expect(assign).toHaveBeenCalledExactlyOnceWith("/team-x/ui/login/?worker=primary");
  });

  it("reloads the current login URL after invalidating its worker route", async () => {
    const storage = workerStorage();
    const assign = vi.fn();
    const reload = vi.fn();
    const fetch = vi
      .fn()
      .mockResolvedValueOnce(new Response(null, { status: 404 }))
      .mockResolvedValueOnce(workerConfig(newWorker));
    vi.stubGlobal("fetch", fetch);
    const networking = await loadFreshNetworking(
      storage,
      assign,
      "https://ui.example.com/ui/login/?worker=primary",
      reload,
    );

    await networking.getUiConfig();

    expect(storage.has("litellm_worker_url")).toBe(false);
    expect(storage.has("litellm_selected_worker_id")).toBe(false);
    expect(reload).toHaveBeenCalledOnce();
    expect(assign).not.toHaveBeenCalled();
  });

  it.each([
    ["//other.example/ui/models", "/ui/login/?worker=primary"],
    ["/gateway/ui/models", "/gateway/ui/login/?worker=primary"],
  ])("uses a same-origin login after discovery fails on %s", async (pathname, expected) => {
    const assign = vi.fn();
    const networking = await loadFreshNetworking(workerStorage(), assign, `https://ui.example.com${pathname}`);

    networking.fallBackFromUnconfirmedWorker();

    expect(assign).toHaveBeenCalledExactlyOnceWith(expected);
  });

  it("withholds the worker address and credential until discovery confirms the stored binding", async () => {
    const discovery = Promise.withResolvers<Response>();
    const fetch = vi
      .fn()
      .mockResolvedValueOnce(new Response(null, { status: 404 }))
      .mockReturnValueOnce(discovery.promise)
      .mockResolvedValueOnce(Response.json({}))
      .mockResolvedValueOnce(Response.json({ user_id: "user" }));
    vi.stubGlobal("fetch", fetch);
    const storage = workerStorage();
    const key = "worker-key";
    storage.set("litellm_worker_sessions", JSON.stringify({ primary: { url: oldWorker, token: key } }));
    const networking = await loadFreshNetworking(storage);
    const { getActiveWorkerToken } = await import("@/utils/workerSessions");
    const config = networking.getUiConfig();
    await vi.waitFor(() => expect(fetch).toHaveBeenCalledTimes(2));

    const endpoint = "/management/v1/users/me";
    const request = () => networking.apiClient.get(endpoint, { accessToken: getActiveWorkerToken() });
    await request();
    expect(fetch.mock.calls[2][0]).toBe(`https://ui.example.com${endpoint}`);
    expect(new Headers(fetch.mock.calls[2][1].headers).get("Authorization")).toBeNull();

    discovery.resolve(workerConfig(oldWorker));
    await config;
    await expect(request()).resolves.toEqual({ user_id: "user" });
    expect(fetch.mock.calls[3][0]).toBe(`${oldWorker}${endpoint}`);
    expect(new Headers(fetch.mock.calls[3][1].headers).get("Authorization")).toBe(`Bearer ${key}`);
  });

  const loadNetworkingWithGateway = async (gatewayBaseUrl: string | null) => {
    const backendBaseUrl = "https://backend.example.com";
    const mockFetch = vi.fn<typeof fetch>().mockImplementation(async (input) => {
      const url = input instanceof Request ? input.url : String(input);
      if (url === "/ui/litellm-runtime-config.json") {
        return new Response(JSON.stringify({ backend_url: backendBaseUrl }));
      }
      if (url === `${backendBaseUrl}/litellm/.well-known/litellm-ui-config`) {
        return new Response(
          JSON.stringify({
            ...discoveryConfig(),
            proxy_base_url: backendBaseUrl,
            gateway_base_url: gatewayBaseUrl,
          }),
        );
      }
      if (url.endsWith("/v1/indexes")) {
        return new Response(JSON.stringify({ object: "list", data: [] }));
      }
      if (url.endsWith("/v1/a2a/discover")) {
        return new Response(JSON.stringify({ agent_card: {}, url: "https://agent.example.com" }));
      }
      return new Response("{}");
    });
    vi.stubGlobal("fetch", mockFetch);
    const networking = await loadFreshNetworking();
    await networking.getUiConfig();
    return { networking, mockFetch };
  };

  it("uses a normalized runtime backend URL for discovery and the management fallback", async () => {
    const mockFetch = vi
      .fn()
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({ backend_url: "  https://backend.example.com///  " }),
      } as Response)
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          ...discoveryConfig(),
          gateway_base_url: "  https://gateway.example.com/// ",
        }),
      } as Response);
    vi.stubGlobal("fetch", mockFetch);
    const networking = await loadFreshNetworking();

    await networking.getUiConfig();

    expect(mockFetch).toHaveBeenNthCalledWith(1, "/ui/litellm-runtime-config.json", { cache: "no-store" });
    expect(mockFetch.mock.calls[1][0]).toBe("https://backend.example.com/litellm/.well-known/litellm-ui-config");
    expect(networking.getProxyBaseUrl().replace(/\/+$/, "")).toBe("https://backend.example.com");
    expect(networking.getGatewayBaseUrl()).toBe("https://gateway.example.com");

    networking.switchToWorkerUrl("https://worker.example.com");
    expect(networking.getGatewayBaseUrl()).toBe("https://worker.example.com");
    networking.switchToWorkerUrl(null);
    expect(networking.getGatewayBaseUrl()).toBe("https://gateway.example.com");
  });

  it.each([
    ["404", { ok: false }],
    [
      "HTML 200",
      {
        ok: true,
        json: async () => {
          throw new SyntaxError("Unexpected token '<'");
        },
      },
    ],
  ])("keeps discovery behavior when runtime config returns %s", async (_label, runtimeResponse) => {
    const mockFetch = vi
      .fn()
      .mockResolvedValueOnce(runtimeResponse as Response)
      .mockResolvedValueOnce({ ok: true, json: async () => discoveryConfig() } as Response);
    vi.stubGlobal("fetch", mockFetch);
    const networking = await loadFreshNetworking();

    await networking.getUiConfig();

    expect(mockFetch).toHaveBeenNthCalledWith(1, "/ui/litellm-runtime-config.json", { cache: "no-store" });
    expect(mockFetch.mock.calls[1][0]).toBe("/litellm/.well-known/litellm-ui-config");
    expect(networking.getGatewayBaseUrl()).toBe(networking.getProxyBaseUrl());
  });

  it("fetches model availability from the gateway and falls back to the backend when unset", async () => {
    const { networking, mockFetch } = await loadNetworkingWithGateway("https://gateway.example.com");
    await networking.modelAvailableCall("token", "user-1", "Admin");

    const gatewayRequestUrl = new URL(String(mockFetch.mock.calls.at(-1)?.[0]));
    expect(gatewayRequestUrl.origin).toBe("https://gateway.example.com");
    expect(gatewayRequestUrl.pathname).toBe("/models");

    const fallback = await loadNetworkingWithGateway(null);
    await fallback.networking.modelAvailableCall("token", "user-1", "Admin");

    const fallbackRequestUrl = new URL(String(fallback.mockFetch.mock.calls.at(-1)?.[0]));
    expect(fallbackRequestUrl.origin).toBe("https://backend.example.com");
    expect(fallbackRequestUrl.pathname).toBe("/models");
  });

  it("posts decision tests to the gateway", async () => {
    const { networking, mockFetch } = await loadNetworkingWithGateway("https://gateway.example.com");
    await networking.decisionsTestCall("token", {
      model: "test-model",
      input: "test input",
      questions: [{ type: "predicate", name: "valid", instructions: "The input is valid" }],
    });

    const requestUrl = new URL(String(mockFetch.mock.calls.at(-1)?.[0]));
    expect(requestUrl.origin).toBe("https://gateway.example.com");
    expect(requestUrl.pathname).toBe("/v1/decisions");
  });

  it("ingests RAG documents through the gateway", async () => {
    const { networking, mockFetch } = await loadNetworkingWithGateway("https://gateway.example.com");
    await networking.ragIngestCall("token", new File(["document"], "document.txt"), "openai");

    const requestUrl = new URL(String(mockFetch.mock.calls.at(-1)?.[0]));
    expect(requestUrl.origin).toBe("https://gateway.example.com");
    expect(requestUrl.pathname).toBe("/rag/ingest");
  });

  it("lists indexes from the gateway", async () => {
    const { networking, mockFetch } = await loadNetworkingWithGateway("https://gateway.example.com");
    await networking.indexesListCall("token");

    expect(String(mockFetch.mock.calls.at(-1)?.[0])).toBe("https://gateway.example.com/v1/indexes");
  });

  it("discovers agent cards through the gateway with the default discovery mode", async () => {
    const { networking, mockFetch } = await loadNetworkingWithGateway("https://gateway.example.com");
    await networking.discoverAgentCardCall("token", "https://agent.example.com");

    const [requestUrl, requestInit] = mockFetch.mock.calls.at(-1) ?? [];
    expect(requestUrl instanceof Request ? requestUrl.url : String(requestUrl)).toBe(
      "https://gateway.example.com/v1/a2a/discover",
    );
    expect(new Headers(requestInit?.headers).get(networking.getGlobalLitellmHeaderName())).toBe("Bearer token");
    expect(JSON.parse(String(requestInit?.body))).toEqual({
      url: "https://agent.example.com",
      discovery_mode: "well_known_fallback",
    });
  });
});

describe("searchToolQueryCall", () => {
  const originalFetch = global.fetch;

  afterEach(() => {
    global.fetch = originalFetch;
  });

  it("rejects with the backend error message for a denied search", async () => {
    const errorMessage = "User not allowed to access search tool: exa-search-2";
    global.fetch = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          error: {
            message: errorMessage,
            type: "user_search_tool_access_denied",
            code: "403",
          },
        }),
        { status: 403 },
      ),
    );

    await expect(Networking.searchToolQueryCall("token", "exa-search-2", "litellm")).rejects.toThrow(errorMessage);
  });
});

describe("uploadClaudeCodeSkill", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("sends the archive bytes and metadata as one authenticated multipart request", async () => {
    const fetch = vi.fn<typeof globalThis.fetch>().mockResolvedValue(Response.json({ status: "success" }));
    vi.stubGlobal("fetch", fetch);
    const file = new File(["skill archive bytes"], "personal.zip", { type: "application/zip" });
    const metadata = { name: "personal", description: "Personal workflow", keywords: ["workflow"] };

    await Networking.uploadClaudeCodeSkill("upload-token", file, metadata);
    const [url, init] = fetch.mock.calls[0];
    expect(url).toBe(`${Networking.getProxyBaseUrl()}/claude-code/plugins/upload`);
    expect(init?.method).toBe("POST");
    const headers = new Headers(init?.headers);
    expect(headers.get("Authorization")).toBe("Bearer upload-token");
    expect(headers.has("Content-Type")).toBe(false);
    expect(Object.fromEntries(init?.body as FormData)).toEqual({ file, metadata: JSON.stringify(metadata) });
  });
});

describe("applyGuardrail", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("sends the attached image with the text to the guardrail endpoint", async () => {
    const fetch = vi.fn<typeof globalThis.fetch>().mockResolvedValue(Response.json({ response_text: "" }));
    vi.stubGlobal("fetch", fetch);
    const image = "data:image/png;base64,Y2F0";

    await Networking.applyGuardrail("token", "bedrock-image-guardrail", "Is this safe?", null, null, null, [image]);

    const [url, init] = fetch.mock.calls[0];
    expect(String(url)).toMatch(/\/guardrails\/apply_guardrail$/);
    expect(JSON.parse(init?.body as string)).toEqual({
      guardrail_name: "bedrock-image-guardrail",
      text: "Is this safe?",
      images: [image],
    });
  });
});

describe("modelPatchUpdateCall", () => {
  const originalFetch = global.fetch;

  afterEach(() => {
    global.fetch = originalFetch;
  });

  it("surfaces the server's error message", async () => {
    const rejected = {
      ok: false,
      status: 400,
      headers: new Headers(),
      text: async () => JSON.stringify({ detail: { error: "tool Read already has built-in semantics" } }),
    };
    global.fetch = vi.fn().mockResolvedValue(rejected) as unknown as typeof global.fetch;

    await expect(Networking.modelPatchUpdateCall("token", { model_name: "router" }, "model-1")).rejects.toThrow(
      "tool Read already has built-in semantics",
    );
  });
});

describe("team member add error messages", () => {
  const originalFetch = global.fetch;

  afterEach(() => {
    global.fetch = originalFetch;
  });

  const rejectWith = (body: unknown) => {
    const rejected = {
      ok: false,
      status: 400,
      headers: new Headers(),
      text: async () => JSON.stringify(body),
    };
    global.fetch = vi.fn().mockResolvedValue(rejected) as unknown as typeof global.fetch;
  };

  const member: Networking.Member = { role: "user", user_id: "oid-123" };

  it.each([
    ["teamMemberAddCall", () => Networking.teamMemberAddCall("token", "team-f", member), "Failed to add team member"],
    [
      "teamBulkMemberAddCall",
      () => Networking.teamBulkMemberAddCall("token", "team-f", [member]),
      "Failed to bulk add team members",
    ],
  ])("%s surfaces the server's reason from either error body shape", async (_name, addMember, fallback) => {
    rejectWith({
      error: { message: "User already in team. Member: user_id=oid-123", type: "team_member_already_in_team" },
    });
    await expect(addMember()).rejects.toThrow("User already in team. Member: user_id=oid-123");

    rejectWith({ detail: { error: "Team not found" } });
    await expect(addMember()).rejects.toThrow("Team not found");

    rejectWith({});
    await expect(addMember()).rejects.toThrow(fallback);
  });
});

describe("credential calls address a credential by its exact name", () => {
  const originalFetch = global.fetch;

  afterEach(() => {
    global.fetch = originalFetch;
  });

  const requestedPath = async (call: () => Promise<unknown>) => {
    const mockFetch = vi.fn().mockImplementation(async () => new Response(JSON.stringify({}), { status: 200 }));
    global.fetch = mockFetch as unknown as typeof global.fetch;
    await call();
    const sent = mockFetch.mock.calls[0][0] as string | Request;
    return new URL(typeof sent === "string" ? sent : sent.url, "http://example.com").pathname;
  };

  it.each([
    ["credentialDeleteCall", () => Networking.credentialDeleteCall("token", "Openrouter 11/08 "), "/credentials/"],
    [
      "credentialUpdateCall",
      () => Networking.credentialUpdateCall("token", "Openrouter 11/08 ", { credential_info: {} }),
      "/credentials/",
    ],
    [
      "credentialGetCall",
      () => Networking.credentialGetCall("token", "Openrouter 11/08 ", null),
      "/credentials/by_name/",
    ],
  ])("%s keeps the trailing space and the slash of a legacy name", async (_name, call, prefix) => {
    expect(await requestedPath(call)).toBe(`${prefix}Openrouter%2011/08%20`);
  });

  it("escapes characters that would otherwise end the path", async () => {
    expect(await requestedPath(() => Networking.credentialDeleteCall("token", "a?b#c"))).toBe("/credentials/a%3Fb%23c");
  });
});

describe("organizationMemberAddCall", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("rejects with the proxy's status and message when the add is refused", async () => {
    const body = { error: { type: "organization_member_already_in_organization", message: "Already here" } };
    const mockFetch = vi.fn().mockResolvedValue(new Response(JSON.stringify(body), { status: 400 }));
    vi.stubGlobal("fetch", mockFetch);
    const member: Networking.Member = { user_id: "u-1", user_email: null, role: "internal_user" };

    await expect(Networking.organizationMemberAddCall("sk-key", "org-1", member)).rejects.toMatchObject({
      status: 400,
      message: "Already here",
      body,
    });

    expect(String(mockFetch.mock.calls[0][0])).toMatch(/\/organization\/member_add$/);
    expect(JSON.parse(mockFetch.mock.calls[0][1].body)).toEqual({ organization_id: "org-1", member });
  });
});

describe("userGetInfoV2 query encoding", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  const requestUrl = async (userId: string): Promise<string> => {
    const mockFetch = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ user_id: userId }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );
    vi.stubGlobal("fetch", mockFetch);
    await Networking.userGetInfoV2("token", userId);
    return String(mockFetch.mock.calls[0][0]);
  };

  it("encodes a space in user_id as %20 on /v2/user/info", async () => {
    const url = await requestUrl("John Doe");
    expect(url).toContain("/v2/user/info?user_id=John%20Doe");
    expect(url).not.toContain("John+Doe");
  });

  it("leaves a user_id without special characters unchanged", async () => {
    const url = await requestUrl("user-1");
    expect(url).toContain("/v2/user/info?user_id=user-1");
    expect(url).not.toContain("%");
  });

  it("keeps a literal plus in user_id distinct from a space", async () => {
    const url = await requestUrl("alice+ops@example.com");
    expect(url).toContain("/v2/user/info?user_id=alice%2Bops%40example.com");
    expect(url).not.toContain("user_id=alice+");
  });
});
