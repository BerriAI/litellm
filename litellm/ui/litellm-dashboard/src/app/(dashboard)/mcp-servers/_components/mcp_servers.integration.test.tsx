import React from "react";
import { render as renderWithoutNuqs, waitFor, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, it, expect, vi, beforeEach } from "vitest";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { NuqsTestingAdapter, type OnUrlUpdateFunction } from "nuqs/adapters/testing";
import { chooseSelectOption, fireEvent, jsonResponse } from "@/../tests/test-utils";
import MCPServers from "./mcp_servers";
import type { MCPServer } from "@/components/mcp_tools/types";
import * as networking from "@/components/networking";
import { toast } from "@/lib/toast";
import { TOOLS_OAUTH_UI_STATE_KEY } from "@/hooks/mcpOAuthUtils";
import { getSecureItem, setSecureItem } from "@/utils/secureStorage";
import { EDIT_OAUTH_UI_STATE_KEY } from "./mcp_server_edit";

vi.mock("@/components/networking", () => ({
  fetchMCPServers: vi.fn(),
  fetchMCPServerHealth: vi.fn(),
  deleteMCPServer: vi.fn(),
  fetchDiscoverableMCPServers: vi.fn(),
  installMCPServers: vi.fn(),
  updateMCPServer: vi.fn(),
  getProxyBaseUrl: vi.fn().mockReturnValue("http://localhost:4000"),
  getGatewayBaseUrl: vi.fn().mockReturnValue("http://localhost:4000"),
  fetchMCPClientIp: vi.fn().mockResolvedValue(null),
  getProxyUISettings: vi.fn().mockResolvedValue({}),
  getGeneralSettingsCall: vi.fn().mockResolvedValue([]),
  updateConfigFieldSetting: vi.fn().mockResolvedValue(undefined),
  deleteConfigFieldSetting: vi.fn().mockResolvedValue(undefined),
  modelHubCall: vi.fn().mockResolvedValue({ data: [] }),
  getMCPUserEnvVars: vi.fn((_accessToken: string, serverId: string) =>
    Promise.resolve({
      server_id: serverId,
      required: [{ name: "API_KEY", description: "API key", is_set: false }],
      missing_count: 1,
    }),
  ),
  storeMCPUserEnvVars: vi.fn(),
  clearMCPUserEnvVars: vi.fn(),
  listMCPUserEnvVarStatus: vi.fn().mockResolvedValue([]),
  listMCPTools: vi.fn().mockResolvedValue({ tools: [] }),
  callMCPTool: vi.fn(),
  getMCPOAuthUserCredentialStatus: vi.fn().mockResolvedValue(null),
  fetchMCPGatewaySessions: vi.fn(),
  terminateMCPGatewaySessions: vi.fn(),
  getUiConfig: vi.fn().mockResolvedValue({}),
  getUiSettings: vi.fn().mockResolvedValue({}),
  getMCPSemanticFilterSettings: vi.fn().mockResolvedValue({}),
}));

const stubUiConfig = (config: object) =>
  vi.spyOn(globalThis, "fetch").mockImplementation(async () => new Response(JSON.stringify(config), { status: 200 }));

const createQueryClient = () =>
  new QueryClient({
    defaultOptions: {
      queries: {
        retry: false,
        gcTime: 0,
      },
    },
  });

const URL_BASE_SERVER = {
  url: "https://example.com/mcp",
  transport: "http",
  auth_type: "none",
  created_at: "2024-01-01T00:00:00Z",
  created_by: "user-1",
  updated_at: "2024-01-01T00:00:00Z",
  updated_by: "user-1",
  teams: [],
  mcp_access_groups: [],
};

const urlServers: MCPServer[] = [
  {
    ...URL_BASE_SERVER,
    server_id: "alpha",
    alias: "alpha-alias",
    server_name: "Alpha",
    teams: [{ team_id: "team-a", team_alias: "Team A" }],
    mcp_access_groups: ["group-x"],
  },
  {
    ...URL_BASE_SERVER,
    server_id: "bravo",
    alias: "bravo-alias",
    server_name: "Bravo",
    created_at: "2024-01-02T00:00:00Z",
    teams: [{ team_id: "team-b", team_alias: "Team B" }],
  },
  {
    ...URL_BASE_SERVER,
    server_id: "charlie",
    alias: "charlie-alias",
    server_name: "Charlie",
    created_at: "2024-01-03T00:00:00Z",
    teams: [{ team_id: "team-a", team_alias: "Team A" }],
  },
];

const urlProps = { accessToken: "123", userRole: "Admin", userID: "admin-user-id" };

const lastUrl = (onUrlUpdate: ReturnType<typeof vi.fn<OnUrlUpdateFunction>>) => onUrlUpdate.mock.calls.at(-1)?.[0];

const shownServerNames = () =>
  within(screen.getByTestId("mcp-servers-grid"))
    .getAllByText(/^(Alpha|Bravo|Charlie)$/)
    .map((node) => node.textContent);

const cardFor = (name: string): HTMLElement => within(screen.getByTestId("mcp-servers-grid")).getByText(name);

const openedServer = (name: string) => screen.findByRole("heading", { level: 1, name });

const editForm = () => screen.queryByRole("form", { name: "Edit MCP server" });

const renderPage = (
  searchParams: string,
  props: Partial<typeof urlProps> = {},
  { keepMountWrites = false }: { keepMountWrites?: boolean } = {},
) => {
  const onUrlUpdate = vi.fn<OnUrlUpdateFunction>();
  renderWithoutNuqs(
    <NuqsTestingAdapter
      searchParams={searchParams}
      onUrlUpdate={onUrlUpdate}
      hasMemory
      resetUrlUpdateQueueOnMount={!keepMountWrites}
    >
      <QueryClientProvider client={createQueryClient()}>
        <MCPServers {...urlProps} {...props} />
      </QueryClientProvider>
    </NuqsTestingAdapter>,
  );
  return onUrlUpdate;
};

describe("MCPServers URL state", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    stubUiConfig({});
    window.sessionStorage.clear();
    vi.mocked(networking.fetchMCPServers).mockResolvedValue(urlServers);
    vi.mocked(networking.fetchMCPServerHealth).mockResolvedValue([]);
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it.each([
    ["toolsets", "Toolsets"],
    ["connect", "Connect"],
    ["semantic-filter", "Semantic Filter"],
    ["tool-search", "Tool Search"],
    ["network-settings", "Network Settings"],
    ["submitted", "Submitted MCPs"],
    ["connections", "Live Connections"],
  ])("opens the %s tab from the URL for an admin", (value, name) => {
    renderPage(`?tab=${value}`);

    expect(screen.getByRole("tab", { name })).toHaveAttribute("aria-selected", "true");
  });

  it("opens the tab named in the URL and writes the tab the user picks", async () => {
    const onUrlUpdate = renderPage("?tab=toolsets");

    expect(screen.getByRole("tab", { name: "Toolsets" })).toHaveAttribute("aria-selected", "true");

    await userEvent.click(screen.getByRole("tab", { name: "Network Settings" }));

    expect(lastUrl(onUrlUpdate)?.searchParams.get("tab")).toBe("network-settings");
    expect(screen.getByRole("tab", { name: "Network Settings" })).toHaveAttribute("aria-selected", "true");
  });

  it("shows All Servers for an admin-only tab link opened by a non-admin and keeps the link", async () => {
    const onUrlUpdate = renderPage("?tab=submitted", { userRole: "Internal User" }, { keepMountWrites: true });

    expect(await screen.findByText("Alpha")).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "All Servers" })).toHaveAttribute("aria-selected", "true");
    expect(screen.queryByRole("tab", { name: "Submitted MCPs" })).not.toBeInTheDocument();
    expect(onUrlUpdate.mock.calls.some(([update]) => !update.searchParams.has("tab"))).toBe(false);
  });

  it("shows All Servers to an org admin who opens a live connections link and keeps the link", async () => {
    const onUrlUpdate = renderPage("?tab=connections", { userRole: "org_admin" }, { keepMountWrites: true });

    expect(await screen.findByText("Alpha")).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "All Servers" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("tab", { name: "Submitted MCPs" })).toBeInTheDocument();
    expect(screen.queryByRole("tab", { name: "Live Connections" })).not.toBeInTheDocument();
    expect(networking.fetchMCPGatewaySessions).not.toHaveBeenCalled();
    expect(onUrlUpdate.mock.calls.some(([update]) => !update.searchParams.has("tab"))).toBe(false);
  });

  it("orders the cards by the sort in the URL", async () => {
    renderPage("?sort=name_asc");

    await screen.findByText("Alpha");
    expect(shownServerNames()).toEqual(["Alpha", "Bravo", "Charlie"]);
  });

  it("falls back to newest first for an unknown sort", async () => {
    renderPage("?sort=bogus");

    await screen.findByText("Alpha");
    expect(shownServerNames()).toEqual(["Charlie", "Bravo", "Alpha"]);
  });

  it("writes the sort the user picks", async () => {
    const onUrlUpdate = renderPage("");
    await screen.findByText("Alpha");
    expect(shownServerNames()).toEqual(["Charlie", "Bravo", "Alpha"]);

    await chooseSelectOption(userEvent, screen.getByText("Recently created"), "Name (A→Z)");

    expect(lastUrl(onUrlUpdate)?.searchParams.get("sort")).toBe("name_asc");
    expect(shownServerNames()).toEqual(["Alpha", "Bravo", "Charlie"]);
  });

  it("filters by the team and access group in the URL", async () => {
    renderPage("?team=team-a&access_group=group-x");

    await screen.findByText("Alpha");
    expect(shownServerNames()).toEqual(["Alpha"]);
    expect(screen.getByRole("combobox", { name: "Team" })).toHaveTextContent("Team A");
    expect(screen.getByRole("combobox", { name: "Access Group" })).toHaveTextContent("group-x");
  });

  it("writes the team and access group the user picks", async () => {
    const onUrlUpdate = renderPage("");
    await screen.findByText("Alpha");

    await chooseSelectOption(userEvent, screen.getByRole("combobox", { name: "Team" }), "Team A");
    expect(lastUrl(onUrlUpdate)?.searchParams.get("team")).toBe("team-a");
    expect(shownServerNames()).toEqual(["Charlie", "Alpha"]);

    await chooseSelectOption(userEvent, screen.getByRole("combobox", { name: "Access Group" }), "group-x");
    expect(lastUrl(onUrlUpdate)?.searchParams.get("access_group")).toBe("group-x");
    expect(lastUrl(onUrlUpdate)?.searchParams.get("team")).toBe("team-a");
    expect(shownServerNames()).toEqual(["Alpha"]);

    await chooseSelectOption(userEvent, screen.getByRole("combobox", { name: "Team" }), "All Servers");
    expect(lastUrl(onUrlUpdate)?.searchParams.has("team")).toBe(false);
  });

  it("searches by the query in the URL and writes what the user types", async () => {
    const onUrlUpdate = renderPage("?search=brav");

    await screen.findByText("Bravo");
    expect(shownServerNames()).toEqual(["Bravo"]);
    const searchBox = screen.getByPlaceholderText("Search by name, alias, URL, or ID");
    expect(searchBox).toHaveValue("brav");

    fireEvent.change(searchBox, { target: { value: "charlie" } });

    await waitFor(() => expect(lastUrl(onUrlUpdate)?.searchParams.get("search")).toBe("charlie"));
    expect(shownServerNames()).toEqual(["Charlie"]);
  });

  it("opens the server in the URL even when the filters hide it", async () => {
    renderPage("?server=bravo&team=team-a");

    expect(await openedServer("Bravo")).toBeInTheDocument();
  });

  it("shows the list instead of a placeholder detail for an unknown server and keeps the link", async () => {
    const onUrlUpdate = renderPage("?server=missing", {}, { keepMountWrites: true });

    await screen.findByText("Alpha");
    expect(screen.queryByRole("button", { name: /Back to All Servers/ })).not.toBeInTheDocument();
    expect(onUrlUpdate.mock.calls.some(([update]) => !update.searchParams.has("server"))).toBe(false);
  });

  it("ignores a server tab link without a server", async () => {
    renderPage("?server_tab=settings");

    expect(await screen.findByTestId("mcp-servers-grid")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Back to All Servers/ })).not.toBeInTheDocument();
  });

  it("leaves a bare URL untouched until the user opens a server", async () => {
    const onUrlUpdate = renderPage("", {}, { keepMountWrites: true });

    await screen.findByText("Alpha");
    await userEvent.click(cardFor("Alpha"));
    await openedServer("Alpha");
    expect(onUrlUpdate).toHaveBeenCalledTimes(1);
  });

  it("shows markup in the search link as literal text", async () => {
    const payload = "<img src=x onerror=alert(1)>";
    renderPage(`?search=${encodeURIComponent(payload)}`);

    expect(await screen.findByText("No servers match the current filters or search.")).toBeInTheDocument();
    expect(screen.getByPlaceholderText("Search by name, alias, URL, or ID")).toHaveValue(payload);
    expect(screen.queryByRole("img", { name: "" })).not.toBeInTheDocument();
  });

  it("opens an admin tab link once the role finishes loading", async () => {
    const onUrlUpdate = vi.fn<OnUrlUpdateFunction>();
    const page = (userRole: string) => (
      <NuqsTestingAdapter
        searchParams="?tab=semantic-filter"
        onUrlUpdate={onUrlUpdate}
        hasMemory
        resetUrlUpdateQueueOnMount={false}
      >
        <QueryClientProvider client={createQueryClient()}>
          <MCPServers {...urlProps} userRole={userRole} />
        </QueryClientProvider>
      </NuqsTestingAdapter>
    );
    const { rerender } = renderWithoutNuqs(page("Undefined Role"));

    expect(await screen.findByText("Alpha")).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "All Servers" })).toHaveAttribute("aria-selected", "true");
    expect(networking.getMCPSemanticFilterSettings).not.toHaveBeenCalled();

    rerender(page("Admin"));

    expect(await screen.findByRole("tab", { name: "Semantic Filter" })).toHaveAttribute("aria-selected", "true");
    expect(onUrlUpdate.mock.calls.some(([update]) => !update.searchParams.has("tab"))).toBe(false);
  });

  it("never loads admin-only tab data for an internal user who opens an admin tab link", async () => {
    renderPage("?tab=semantic-filter", { userRole: "Internal User" });

    expect(await screen.findByText("Alpha")).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "All Servers" })).toHaveAttribute("aria-selected", "true");
    expect(networking.getMCPSemanticFilterSettings).not.toHaveBeenCalled();
  });

  it("pushes the clicked server and clears it on Back", async () => {
    const onUrlUpdate = renderPage("?team=team-a&tool=stale&tool_search=old");

    await screen.findByText("Charlie");
    await userEvent.click(cardFor("Charlie"));

    expect(await openedServer("Charlie")).toBeInTheDocument();
    const opened = lastUrl(onUrlUpdate);
    expect(opened?.searchParams.get("server")).toBe("charlie");
    expect(opened?.searchParams.has("tool")).toBe(false);
    expect(opened?.searchParams.has("tool_search")).toBe(false);
    expect(opened?.searchParams.get("team")).toBe("team-a");
    expect(opened?.options.history).toBe("push");

    await userEvent.click(screen.getByRole("button", { name: /Back to All Servers/ }));

    expect(await screen.findByTestId("mcp-servers-grid")).toBeInTheDocument();
    const closed = lastUrl(onUrlUpdate);
    expect(closed?.searchParams.has("server")).toBe(false);
    expect(closed?.searchParams.get("team")).toBe("team-a");
    expect(closed?.options.history).toBe("push");
  });

  it("clears the server tab, tool and tool search on Back but keeps the filters", async () => {
    const onUrlUpdate = renderPage("?server=charlie&server_tab=tools&tool=search_docs&tool_search=se&team=team-a");

    await openedServer("Charlie");
    await userEvent.click(screen.getByRole("button", { name: /Back to All Servers/ }));

    expect(await screen.findByTestId("mcp-servers-grid")).toBeInTheDocument();
    const closed = lastUrl(onUrlUpdate);
    for (const key of ["server", "server_tab", "tool", "tool_search"]) {
      expect(closed?.searchParams.has(key)).toBe(false);
    }
    expect(closed?.searchParams.get("team")).toBe("team-a");
  });

  it("opens a clicked server on its overview tab", async () => {
    const onUrlUpdate = renderPage("?server=missing&server_tab=settings");

    await screen.findByText("Alpha");
    await userEvent.click(cardFor("Alpha"));

    expect(await openedServer("Alpha")).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "Overview" })).toHaveAttribute("aria-selected", "true");
    expect(lastUrl(onUrlUpdate)?.searchParams.get("server")).toBe("alpha");
    expect(lastUrl(onUrlUpdate)?.searchParams.has("server_tab")).toBe(false);
  });

  it("returns to the tools tab of the server after a tools OAuth redirect", async () => {
    setSecureItem(TOOLS_OAUTH_UI_STATE_KEY, JSON.stringify({ serverId: "alpha" }));

    const onUrlUpdate = renderPage("", {}, { keepMountWrites: true });

    expect(await openedServer("Alpha")).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "MCP Tools" })).toHaveAttribute("aria-selected", "true");
    expect(lastUrl(onUrlUpdate)?.searchParams.get("server")).toBe("alpha");
    expect(lastUrl(onUrlUpdate)?.searchParams.get("server_tab")).toBe("tools");
    expect(window.sessionStorage.getItem(TOOLS_OAUTH_UI_STATE_KEY)).toBeNull();

    await userEvent.click(screen.getByRole("button", { name: /Back to All Servers/ }));

    expect(await screen.findByTestId("mcp-servers-grid")).toBeInTheDocument();
    expect(lastUrl(onUrlUpdate)?.searchParams.has("server")).toBe(false);
  });

  it("returns to the editable settings of the server after an edit OAuth redirect", async () => {
    setSecureItem(EDIT_OAUTH_UI_STATE_KEY, JSON.stringify({ serverId: "charlie" }));

    const onUrlUpdate = renderPage("", {}, { keepMountWrites: true });

    expect(await openedServer("Charlie")).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "Settings" })).toHaveAttribute("aria-selected", "true");
    expect(editForm()).toBeInTheDocument();
    expect(lastUrl(onUrlUpdate)?.searchParams.get("server")).toBe("charlie");
    expect(lastUrl(onUrlUpdate)?.searchParams.get("server_tab")).toBe("settings");
  });

  it("keeps the server in the URL over a stale edit OAuth state and drops that state", async () => {
    setSecureItem(EDIT_OAUTH_UI_STATE_KEY, JSON.stringify({ serverId: "charlie" }));

    const onUrlUpdate = renderPage("?server=bravo", {}, { keepMountWrites: true });

    expect(await openedServer("Bravo")).toBeInTheDocument();
    expect(onUrlUpdate.mock.calls.some(([update]) => update.searchParams.get("server") === "charlie")).toBe(false);
    expect(window.sessionStorage.getItem(EDIT_OAUTH_UI_STATE_KEY)).toBeNull();
  });

  it("drops an edit OAuth state whose server no longer exists", async () => {
    setSecureItem(EDIT_OAUTH_UI_STATE_KEY, JSON.stringify({ serverId: "deleted" }));

    renderPage("", {}, { keepMountWrites: true });

    await screen.findByText("Alpha");
    await waitFor(() => expect(window.sessionStorage.getItem(EDIT_OAUTH_UI_STATE_KEY)).toBeNull());
    expect(screen.queryByRole("button", { name: /Back to All Servers/ })).not.toBeInTheDocument();
  });

  it.each([["not json"], [JSON.stringify({ serverId: 7 })], [JSON.stringify({})], [JSON.stringify({ serverId: "" })]])(
    "ignores the malformed stored OAuth state %s",
    async (stored) => {
      setSecureItem(TOOLS_OAUTH_UI_STATE_KEY, stored);

      const onUrlUpdate = renderPage("", {}, { keepMountWrites: true });

      await screen.findByText("Alpha");
      expect(screen.queryByRole("button", { name: /Back to All Servers/ })).not.toBeInTheDocument();
      expect(onUrlUpdate.mock.calls.some(([update]) => update.searchParams.has("server"))).toBe(false);
    },
  );
});

describe("MCPServers catalog install and vendor clients", () => {
  const github = { vendor: "github", vendor_name: "GitHub", setup_url: "https://github.com", scopes: [] };
  const needsClient = { ...urlServers[0], auth_type: "oauth2", needs_oauth_client: "github" };
  const notion = {
    name: "notion",
    title: "Notion",
    description: "Notion",
    category: "Productivity",
    transport: "http",
    url: "https://notion.example/mcp",
    one_click: true,
  };

  beforeEach(() => {
    vi.clearAllMocks();
    stubUiConfig({});
    window.sessionStorage.clear();
    vi.mocked(networking.fetchMCPServers).mockResolvedValue([needsClient]);
    vi.mocked(networking.fetchMCPServerHealth).mockResolvedValue([]);
    vi.mocked(networking.fetchDiscoverableMCPServers).mockResolvedValue({
      servers: [notion, { ...notion, name: "github", title: "GitHub", oauth_client: github }],
      categories: [],
    });
  });
  afterEach(() => vi.restoreAllMocks());

  it("opens the vendor's setup from the card", async () => {
    renderPage("");
    await userEvent.click(await screen.findByRole("button", { name: "Add client ID" }));
    expect(await screen.findByRole("dialog", { name: "Add a client ID for GitHub" })).toBeInTheDocument();
    expect(screen.getByText("Used by: Alpha")).toBeInTheDocument();
  });

  it("shows newly added servers without a reload", async () => {
    vi.mocked(networking.installMCPServers).mockResolvedValue({
      imported: [{ name: "notion", alias: "notion", server_id: "1" }],
      skipped: [],
      errors: [],
    });
    renderPage("");
    await screen.findByRole("button", { name: "Add client ID" });
    await userEvent.click(screen.getByRole("button", { name: /Add New MCP Server/ }));
    const install = await screen.findByRole("button", { name: "Install Notion" });
    vi.mocked(networking.fetchMCPServers).mockResolvedValue(urlServers);
    await userEvent.click(install);
    expect(await screen.findByText("Bravo")).toBeInTheDocument();
  });

  it("installs a server from Set up once and asks for its client ID, also after Cancel", async () => {
    const google = { ...github, vendor: "google", vendor_name: "Google" };
    vi.mocked(networking.fetchDiscoverableMCPServers).mockResolvedValue({
      servers: [{ ...notion, name: "gmail", title: "Gmail", oauth_client: google }],
      categories: [],
    });
    vi.mocked(networking.fetchMCPServers).mockResolvedValue([urlServers[1]]);
    const gmail = { ...needsClient, server_id: "gmail-id", server_name: "gmail", alias: "gmail" };
    vi.mocked(networking.installMCPServers).mockImplementation(async () => {
      vi.mocked(networking.fetchMCPServers).mockResolvedValue([
        urlServers[1],
        { ...gmail, needs_oauth_client: "gmail" },
      ]);
      return { imported: [{ name: "gmail", alias: "gmail", server_id: "gmail-id" }], skipped: [], errors: [] };
    });
    const success = vi.spyOn(toast, "success");
    const clientDialog = () => screen.findByRole("dialog", { name: "Add a client ID for Google" });
    const openCatalog = async () => userEvent.click(await screen.findByRole("button", { name: /Add New MCP Server/ }));

    renderPage("");
    await screen.findByText("Bravo");
    await openCatalog();
    await userEvent.click(await screen.findByRole("button", { name: "Set up Gmail" }));
    expect(await clientDialog()).toHaveTextContent("Used by: gmail");
    expect(screen.queryByRole("dialog", { name: "Add MCP Server" })).not.toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Cancel" }));
    await openCatalog();
    await userEvent.click(await screen.findByRole("button", { name: "Set up Gmail" }));
    expect(await clientDialog()).toHaveTextContent("Used by: gmail");
    expect(networking.installMCPServers).toHaveBeenCalledOnce();
    expect(success).not.toHaveBeenCalled();
  });

  const offersNoInstall = async (userRole: string, opener: string, then?: string) => {
    renderPage("", { userRole });
    await userEvent.click(await screen.findByRole("button", { name: new RegExp(opener) }));
    if (then) await userEvent.click(await screen.findByRole("button", { name: then }));
    expect(await screen.findByRole("button", { name: "Notion" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Install Notion" })).not.toBeInTheDocument();
  };

  it.each(["Internal User", "Internal Viewer", "Org Admin"])(
    "shows %s the plain list behind the submit form's back arrow",
    (userRole) => offersNoInstall(userRole, "Submit MCP Server", "←"),
  );

  it.each(["org_admin", "Admin Viewer"])("shows %s the plain list when adding a server", (userRole) =>
    offersNoInstall(userRole, "Add New MCP Server"),
  );

  it("offers one click install to proxy_admin", async () => {
    renderPage("", { userRole: "proxy_admin" });
    await userEvent.click(await screen.findByRole("button", { name: /Add New MCP Server/ }));
    expect(await screen.findByRole("button", { name: "Install Notion" })).toBeInTheDocument();
  });

  it.each(["org_admin", "Admin Viewer"])("offers %s no client ID button", async (userRole) => {
    renderPage("", { userRole });
    await screen.findByText("Alpha");
    expect(networking.fetchDiscoverableMCPServers).not.toHaveBeenCalled();
    expect(screen.queryByRole("button", { name: "Add client ID" })).not.toBeInTheDocument();
  });

  it.each(["org_admin", "Admin Viewer"])("leaves a GitHub app returned to %s alone", async (userRole) => {
    setSecureItem("litellm-github-app-state", "from-this-tab");
    renderPage("code=abc&state=from-this-tab", { userRole });
    await screen.findByText("Alpha");
    expect(getSecureItem("litellm-github-app-state")).toBe("from-this-tab");
  });
});

const PERMISSIONS_PATH = "/management/v1/users/me/permissions";

const stubPermissions = (answer: () => Response) =>
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = input instanceof Request ? input.url : String(input);
    return url.includes(PERMISSIONS_PATH) ? answer() : jsonResponse({});
  });

const permissionRequests = () =>
  vi
    .mocked(globalThis.fetch)
    .mock.calls.filter(([input]) => (input instanceof Request ? input.url : String(input)).includes(PERMISSIONS_PATH));

const UNAVAILABLE = /Your permissions could not be loaded/;

const tabNames = () => screen.getAllByRole("tab").map((tab) => tab.textContent);

const headerButtons = () =>
  ["Import from JSON", "+ Add New MCP Server", "+ Submit MCP Server"].filter((name) =>
    screen.queryByRole("button", { name }),
  );

const cardMenuItems = async () => {
  const trigger = screen.queryAllByRole("button", { name: /actions/i })[0];
  if (!trigger) return [];
  await userEvent.click(trigger);
  return (await screen.findAllByRole("menuitem")).map((item) => item.textContent);
};

const EVERYONE_TABS = ["All Servers", "Toolsets", "Connect"];
const ADMIN_TABS = [...EVERYONE_TABS, "Semantic Filter", "Tool Search", "Network Settings", "Submitted MCPs"];
const ADMIN_BUTTONS = ["Import from JSON", "+ Add New MCP Server"];

describe("MCPServers with roles", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.sessionStorage.clear();
    vi.mocked(networking.fetchMCPServers).mockResolvedValue(urlServers);
    vi.mocked(networking.fetchMCPServerHealth).mockResolvedValue([]);
    vi.mocked(networking.getUiSettings).mockResolvedValue({ enable_custom_roles: true });
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.mocked(networking.getUiSettings).mockResolvedValue({});
  });

  const admin = { isViewOnly: false, buttons: ADMIN_BUTTONS, canDelete: true };
  const member = { tabs: EVERYONE_TABS, buttons: ["+ Submit MCP Server"], canDelete: false };

  it.each([
    { ...admin, userRole: "Admin", tabs: [...ADMIN_TABS, "Live Connections"] },
    { ...admin, userRole: "Admin", tabs: [...ADMIN_TABS, "Live Connections"], isViewOnly: true, canDelete: false },
    { ...admin, userRole: "org_admin", tabs: ADMIN_TABS },
    { ...member, userRole: "Internal User", isViewOnly: false },
    { ...member, userRole: "Internal Viewer", isViewOnly: true },
  ])(
    "with roles off shows $userRole (view only: $isViewOnly) main's controls and asks for no permissions",
    async ({ userRole, isViewOnly, tabs, buttons, canDelete }) => {
      vi.mocked(networking.getUiSettings).mockResolvedValue({});
      stubPermissions(() => jsonResponse({ permissions: ["mcp.server.delete"] }));
      const props = { userRole, isViewOnly };

      renderPage("", props);
      await screen.findByText("Alpha");

      expect(tabNames()).toEqual(tabs);
      expect(headerButtons()).toEqual(buttons);
      expect((await cardMenuItems()).includes("Delete")).toBe(canDelete);
      expect(permissionRequests()).toEqual([]);
      expect(screen.queryByText(UNAVAILABLE)).not.toBeInTheDocument();
    },
  );

  it.each([
    { permissions: ["mcp.server.delete"], transport: "http", offered: true },
    { permissions: ["mcp.server.delete"], transport: "stdio", offered: false },
    { permissions: ["mcp.server.read"], transport: "http", offered: false },
  ])(
    "offers Delete on a $transport server to someone holding $permissions: $offered",
    async ({ permissions, transport, offered }) => {
      vi.mocked(networking.fetchMCPServers).mockResolvedValue([{ ...urlServers[0], transport }]);
      stubPermissions(() => jsonResponse({ permissions }));

      renderPage("", { userRole: "Internal User" });
      await screen.findByText("Alpha");
      await waitFor(() => expect(permissionRequests()).toHaveLength(1));

      expect((await cardMenuItems()).includes("Delete")).toBe(offered);
    },
  );

  it.each([
    { userRole: "Internal User", told: true },
    { userRole: "Admin", told: false },
  ])("tells $userRole why a delete was refused: $told", async ({ userRole, told }) => {
    const refusal = new Error("Only a proxy admin can do this.");
    vi.mocked(networking.deleteMCPServer).mockRejectedValue(refusal);
    const shown = vi.spyOn(toast, "fromError");
    vi.spyOn(console, "error").mockImplementation(() => {});
    stubPermissions(() => jsonResponse({ permissions: ["mcp.server.delete"] }));

    renderPage("", { userRole });
    await screen.findByText("Alpha");
    await waitFor(() => expect(permissionRequests()).toHaveLength(1));
    await userEvent.click(screen.getAllByRole("button", { name: /actions/i })[0]);
    await userEvent.click(await screen.findByRole("menuitem", { name: "Delete" }));
    await userEvent.click(within(await screen.findByRole("alertdialog")).getByRole("button", { name: /delete/i }));

    await waitFor(() => expect(networking.deleteMCPServer).toHaveBeenCalled());
    await waitFor(() => expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument());
    expect(shown.mock.calls.map(([error]) => error)).toEqual(told ? [refusal] : []);
    expect(screen.getByText("Alpha")).toBeInTheDocument();
  });

  it.each([
    { permissions: ["mcp.server.read"], own: false, offered: [] },
    { permissions: ["mcp.server.read", "mcp.server.delete"], own: false, offered: ["Delete"] },
    { permissions: ["mcp.server.read"], own: true, offered: ["Test Connection"] },
    { permissions: ["mcp.server.read", "mcp.server.health.run"], own: false, offered: ["Test Connection"] },
    { permissions: [], own: false, offered: ["Test Connection"] },
  ])(
    "offers someone holding $permissions, with own access to the server: $own, the actions $offered",
    async ({ permissions, own, offered }) => {
      vi.mocked(networking.fetchMCPServerHealth).mockResolvedValue(
        own ? [{ server_id: "alpha", status: "healthy" }] : [],
      );
      vi.mocked(networking.fetchMCPServers).mockResolvedValue([urlServers[0]]);
      stubPermissions(() => jsonResponse({ permissions }));

      renderPage("", { userRole: "Internal User" });
      await screen.findByText("Alpha");
      await waitFor(() => expect(permissionRequests()).toHaveLength(1));

      await waitFor(() =>
        expect(screen.queryAllByRole("button", { name: /actions/i })).toHaveLength(offered.length === 0 ? 0 : 1),
      );
      expect(await cardMenuItems()).toEqual(offered);
    },
  );

  it("shows the settings of a server to someone who may see its configuration", async () => {
    stubPermissions(() => jsonResponse({ permissions: ["mcp.server.read", "mcp.server.config.read"] }));

    renderPage("?server=alpha", { userRole: "Internal User" });

    expect(await screen.findByRole("tab", { name: "Settings" })).toBeInTheDocument();
  });

  it("says once that permissions could not be loaded and keeps the page as it was", async () => {
    stubPermissions(() => jsonResponse({ error: "unavailable" }, 500));

    renderPage("", { userRole: "org_admin" });

    expect(await screen.findByText(UNAVAILABLE)).toBeInTheDocument();
    expect(screen.getAllByText(UNAVAILABLE)).toHaveLength(1);
    expect(tabNames()).toEqual(ADMIN_TABS);
    expect(headerButtons()).toEqual(ADMIN_BUTTONS);
    expect((await cardMenuItems()).includes("Delete")).toBe(true);
  });
});

describe("MCPServers submissions with roles", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.sessionStorage.clear();
    vi.mocked(networking.fetchMCPServers).mockResolvedValue(urlServers);
    vi.mocked(networking.fetchMCPServerHealth).mockResolvedValue([]);
    vi.mocked(networking.getUiSettings).mockResolvedValue({ enable_custom_roles: true });
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.mocked(networking.getUiSettings).mockResolvedValue({});
  });

  it.each([
    { permissions: ["mcp.server.read", "mcp.submission.read"], offered: true },
    { permissions: ["mcp.server.read"], offered: false },
  ])("offers the Submitted tab to someone holding $permissions: $offered", async ({ permissions, offered }) => {
    stubPermissions(() => jsonResponse({ permissions }));

    renderPage("", { userRole: "Internal User" });
    await screen.findByText("Alpha");
    await waitFor(() => expect(permissionRequests()).toHaveLength(1));

    await waitFor(() => expect(screen.queryAllByRole("tab", { name: "Submitted MCPs" })).toHaveLength(Number(offered)));
  });
});

describe("MCPServers activity tab", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.sessionStorage.clear();
    vi.mocked(networking.fetchMCPServers).mockResolvedValue(urlServers);
    vi.mocked(networking.fetchMCPServerHealth).mockResolvedValue([]);
    vi.mocked(networking.getUiSettings).mockResolvedValue({ enable_custom_roles: true });
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.mocked(networking.getUiSettings).mockResolvedValue({});
  });

  const logRequests = () =>
    vi
      .mocked(globalThis.fetch)
      .mock.calls.filter(([input]) => (input instanceof Request ? input.url : String(input)).includes("/v1/mcp/logs"));

  it.each([
    { userRole: "Admin", isViewOnly: false, permissions: [] },
    { userRole: "Admin", isViewOnly: true, permissions: [] },
    { userRole: "Internal User", isViewOnly: false, permissions: ["mcp.logs.read"] },
  ])(
    "offers the tool calls to $userRole (view only: $isViewOnly) holding $permissions, and reads them only when opened",
    async ({ userRole, isViewOnly, permissions }) => {
      stubPermissions(() => jsonResponse({ permissions }));

      renderPage("", { userRole, isViewOnly });
      const tab = await screen.findByRole("tab", { name: "Activity" });
      expect(logRequests()).toEqual([]);

      await userEvent.click(tab);

      await waitFor(() => expect(logRequests()).toHaveLength(1));
    },
  );

  it("opens the tool calls from a link once the permissions have loaded", async () => {
    stubPermissions(() => jsonResponse({ permissions: ["mcp.logs.read"] }));

    renderPage("?tab=activity", { userRole: "Internal User" });

    expect(await screen.findByRole("heading", { name: /^Tool calls.*Beta$/ })).toBeInTheDocument();
  });

  it.each(["org_admin", "Internal User"])("offers no tool calls to %s without the permission", async (userRole) => {
    stubPermissions(() => jsonResponse({ permissions: ["mcp.server.read"] }));

    renderPage("?tab=activity", { userRole });
    await screen.findByText("Alpha");

    await waitFor(() => expect(permissionRequests()).toHaveLength(1));
    expect(screen.queryByRole("tab", { name: "Activity" })).not.toBeInTheDocument();
    expect(logRequests()).toEqual([]);
  });
});

describe("MCPServers settings with roles", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.sessionStorage.clear();
    vi.mocked(networking.fetchMCPServers).mockResolvedValue(urlServers);
    vi.mocked(networking.fetchMCPServerHealth).mockResolvedValue([]);
    vi.mocked(networking.getUiSettings).mockResolvedValue({ enable_custom_roles: true });
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.mocked(networking.getUiSettings).mockResolvedValue({});
  });

  it.each([
    { permissions: ["mcp.server.read", "mcp.server.config.read"], offered: false },
    { permissions: ["mcp.server.read", "mcp.server.limits.update"], offered: true },
  ])("lets someone holding $permissions edit the settings: $offered", async ({ permissions, offered }) => {
    stubPermissions(() => jsonResponse({ permissions }));

    renderPage("?server=alpha&server_tab=settings", { userRole: "Internal User" });
    const edit = await screen.findByRole("button", { name: "Edit Settings" });
    await waitFor(() => expect(permissionRequests()).toHaveLength(1));

    await waitFor(() => (offered ? expect(edit).toBeEnabled() : expect(edit).toBeDisabled()));
  });
});

describe("MCPServers adding a server with roles", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.sessionStorage.clear();
    vi.mocked(networking.fetchMCPServers).mockResolvedValue(urlServers);
    vi.mocked(networking.fetchMCPServerHealth).mockResolvedValue([]);
    vi.mocked(networking.getUiSettings).mockResolvedValue({ enable_custom_roles: true });
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.mocked(networking.getUiSettings).mockResolvedValue({});
  });

  it.each([
    { userRole: "Internal User", permissions: ["mcp.server.create"], buttons: ADMIN_BUTTONS },
    { userRole: "org_admin", permissions: [], buttons: ["+ Submit MCP Server"] },
    { userRole: "Admin", permissions: [], buttons: ADMIN_BUTTONS },
  ])("offers $userRole holding $permissions $buttons", async ({ userRole, permissions, buttons }) => {
    stubPermissions(() => jsonResponse({ permissions }));

    renderPage("", { userRole });
    await screen.findByText("Alpha");

    await waitFor(() => expect(permissionRequests()).toHaveLength(1));
    await waitFor(() => expect(headerButtons()).toEqual(buttons));
  });
});
