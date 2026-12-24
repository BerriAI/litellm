import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { QueryClient, QueryClientProvider, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import userEvent from "@testing-library/user-event";
import { debounce } from "nuqs";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { PathnameContext, SearchParamsContext } from "next/dist/shared/lib/hooks-client-context.shared-runtime";
import { AppRouterContext, type AppRouterInstance } from "next/dist/shared/lib/app-router-context.shared-runtime";
import { useControlPlane } from "@/contexts/ControlPlaneContext";
import { ThemeProvider } from "@/contexts/ThemeContext";
import { ControlPlanePage } from "./ControlPlanePage";
import BulkCreateUsersButton from "./bulk_create_users_button";
import BulkAddMembersDialog from "./team/BulkAddMembersDialog";
import { TeamKeysBulkActions } from "./team/TeamKeysBulkActions";
import { ErrorNotice, ResultsTable } from "./ControlPlaneShared";
import MCPServerSelector from "./mcp_server_management/MCPServerSelector";
import MCPToolPermissions from "./mcp_server_management/MCPToolPermissions";
import {
  getGuardrailsList,
  keyListCall,
  modelAvailableCall,
  modelPatchUpdateCall,
  organizationDeleteCall,
  userListCall,
} from "./networking";
import { fetchClient } from "@/lib/http/api";
import { proxyFetch } from "@/lib/http/controlPlaneProxy";
import { afterEach, describe, expect, it, vi } from "vitest";
import DashboardMode from "./DashboardMode";
import { ControlPlaneModeSelector } from "./DashboardHeader";
import AppSidebar from "@/app/(dashboard)/components/AppSidebar";
import DashboardLayout from "@/app/(dashboard)/layout";
import { SidebarProvider } from "./ui/sidebar";
import { controlPlaneSessionKey } from "@/lib/http/controlPlane";
import ModelsAndEndpointsPage from "@/app/(dashboard)/models-and-endpoints/page";
import UsagePage from "@/app/(dashboard)/usage/_components/components/UsagePageView";
import AddAgentForm from "@/app/(dashboard)/agents/_components/add_agent_form";
import { AccessGroupCreateDialog } from "@/app/(dashboard)/access-groups/_components/access-group-create/AccessGroupCreateDialog";
import CreateKey from "./organisms/create_key_button";
import { handleAddModelSubmit } from "./add_model/handle_add_model_submit";
import AddAutoRouterTab from "./add_model/add_auto_router_tab";
import { Providers } from "./provider_info_helpers";
import SearchToolSelector from "./search_tools/SearchToolSelector";
import { Toaster } from "./ui/sonner";

vi.unmock("@/lib/toast");
vi.unmock("@/app/(dashboard)/hooks/useAuthorized");

const configPath = "/litellm/.well-known/litellm-ui-config";
const prefix = "/équipe–ops+qa/v1";
const plane = (id: string, name: string) => ({
  id,
  name,
  source: "config",
  credentials: ["service_token"],
  url: `http://${id}.invalid`,
});

function mockApi({
  scopes,
  bindings,
  rootPath = "",
  disabled = false,
  conflictingRoleSave = () => Response.json({ detail: "Role is managed by configuration." }, { status: 409 }),
}: {
  scopes: string[];
  bindings: string[] | null;
  rootPath?: string;
  disabled?: boolean;
  conflictingRoleSave?: () => Response | Promise<Response>;
}) {
  const responses = new Map<string, unknown>([
    [
      configPath,
      {
        mode: "control_plane_api",
        control_plane_api_prefix: prefix,
        server_root_path: rootPath,
        admin_ui_disabled: disabled,
      },
    ],
    [`${prefix}/auth/login`, { access_token: "control-session", token_type: "bearer", expires_in: 900 }],
    [
      `${prefix}/auth/me`,
      { subject: "operator", email: null, roles: ["test"], scopes, dataplanes: bindings, token_kind: "ui" },
    ],
    [`${prefix}/dataplanes`, { items: [plane("east", "East"), plane("west", "West")] }],
    [`${prefix}/dataplanes/east/health`, { status: "ok" }],
    [`${prefix}/dataplanes/west/health`, { status: "unreachable" }],
    [`${prefix}/dataplanes/east/proxy/key/list`, { keys: [{ key_alias: "East only", token: "east-key-id" }] }],
    [`${prefix}/dataplanes/west/proxy/key/list`, { keys: [{ key_alias: "West only", token: "west-key-id" }] }],
    [
      `${prefix}/dataplanes/east/proxy/organization/list`,
      [{ organization_id: "org-1", organization_alias: "East organization" }],
    ],
    [
      `${prefix}/dataplanes/east/proxy/v1/model/info`,
      {
        data: [
          {
            model_name: "East model",
            model_info: { id: "model-1", db_model: true },
            litellm_params: { model: "openai/existing", headers: { Authorization: "REDACTED" }, rpm: 20 },
          },
        ],
      },
    ],
    [`${prefix}/dataplanes/east/proxy/model/model-1/update`, {}],
    [
      `${prefix}/dataplanes/east/proxy/guardrails/list`,
      { guardrails: [{ guardrail_id: "config-1", guardrail_name: "Configured guardrail" }] },
    ],
    [
      `${prefix}/dataplanes/east/proxy/v2/guardrails/list`,
      {
        guardrails: [
          { guardrail_id: "config-1", guardrail_name: "Configured guardrail", guardrail_definition_location: "config" },
          { guardrail_id: "db-1", guardrail_name: "Saved guardrail", guardrail_definition_location: "db" },
        ],
      },
    ],
    [`${prefix}/roles`, { items: [] }],
    [`${prefix}/fleet/models/managed`, []],
    [`${prefix}/fleet/keys`, []],
    [
      `${prefix}/fleet/models`,
      {
        partial: true,
        unreachable: [{ id: "west", reason: "connection refused" }],
        items: [{ model_name: "east-model", dataplane_id: "east", provider: "openai", mode: "chat" }],
      },
    ],
  ]);
  const fetcher = vi.fn(async (input: string, options?: RequestInit) => {
    if (input !== configPath && !input.startsWith(`${rootPath}/`)) throw new Error(`Unexpected request ${input}`);
    const pathname = input === configPath ? input : input.split("?")[0].slice(rootPath.length);
    if (pathname === `${prefix}/dataplanes/east/proxy/user/list`) {
      const page = Number(new URL(input, "http://localhost").searchParams.get("page") ?? 1);
      const users = {
        users: [{ user_id: `east-user-${page}` }],
        page,
        page_size: 25,
        total_pages: 2,
      };
      return Response.json(users);
    }
    if (pathname === `${prefix}/dataplanes/east/proxy/model/info`) {
      return Response.json({
        data: [
          { model_name: "east-model", model_info: { access_groups: ["east-group"] } },
          { model_name: "east-model" },
          { model_name: "openai/*" },
        ],
      });
    }
    if (pathname === `${prefix}/dataplanes/east/proxy/organization/update`)
      return options?.method === "PATCH" ? Response.json({}) : new Response(null, { status: 405 });
    if (pathname === `${prefix}/dataplanes/east/proxy/organization/delete`)
      return options?.method === "DELETE" ? Response.json([]) : new Response(null, { status: 405 });
    if (pathname === `${prefix}/dataplanes/east/proxy/key/generate`) {
      return Response.json({ detail: "Dataplane is unavailable." }, { status: 503 });
    }
    if (options?.method === "PUT" && pathname === `${prefix}/roles/conflict`) {
      return conflictingRoleSave();
    }
    if (pathname === `${prefix}/audit`) {
      return Response.json({ detail: "Scope no longer granted." }, { status: 403 });
    }
    if (!responses.has(pathname)) throw new Error(`Unexpected request ${pathname}`);
    return Response.json(responses.get(pathname));
  });
  vi.stubGlobal("fetch", fetcher);
  return fetcher;
}

function FixtureMode({ initialSection = "" }: { initialSection?: string }) {
  const [section, setSection] = useState(initialSection);
  return (
    <DashboardMode>
      <Toaster />
      <WorkspaceFixture section={section} setSection={setSection} />
    </DashboardMode>
  );
}

function FormFixture({ section, token }: { section: string; token: string }) {
  if (section === "add-auto-router")
    return <AddAutoRouterTab accessToken={token} userRole="Admin" handleOk={() => {}} />;
  if (section === "bulk-members") {
    return <BulkAddMembersDialog teamId="team-1" members={[]} open onClose={() => {}} onMembersAdded={() => {}} />;
  }
  if (section === "search-tool-grants") {
    return <SearchToolSelector accessToken={token} value={["existing-search-tool"]} onChange={noop} />;
  }
  return null;
}

const noop = () => {};
const testRouter: AppRouterInstance = {
  back: noop,
  forward: noop,
  refresh: noop,
  push: noop,
  replace: noop,
  prefetch: noop,
  bfcacheId: "test",
};

function WorkspaceFixture({ section, setSection }: { section: string; setSection: (value: string) => void }) {
  const session = useControlPlane();
  const [createAccessGroupOpen, setCreateAccessGroupOpen] = useState(false);
  const [createAgentOpen, setCreateAgentOpen] = useState(false);
  const [mcpSelection, setMcpSelection] = useState<{
    servers: string[];
    accessGroups: string[];
    toolsets: string[];
  }>({ servers: ["server-1"], accessGroups: [], toolsets: [] });
  const [toolPermissions, setToolPermissions] = useState<Record<string, string[]>>({ "server-1": ["read"] });
  const keys = useQuery({
    queryKey: ["keys", session?.selected],
    queryFn: () => keyListCall(session!.token, null, null, null, null, null, 1, 25),
    enabled: Boolean(session?.selected && section === "keys"),
  });
  if (!session) return <p>Legacy dashboard</p>;
  return (
    <>
      <h1>Global Control Plane</h1>
      <ControlPlaneModeSelector />
      {section === "mode-sidebar" && (
        <PathnameContext.Provider value="/ui/">
          <AppRouterContext.Provider value={testRouter}>
            <ThemeProvider>
              <SidebarProvider>
                <AppSidebar />
              </SidebarProvider>
            </ThemeProvider>
          </AppRouterContext.Provider>
        </PathnameContext.Provider>
      )}
      <button onClick={() => setSection("keys")}>Virtual Keys</button>
      <button onClick={() => setSection("fleet-models")}>Fleet Models</button>
      <button onClick={() => setSection("dataplanes")}>Dataplanes</button>
      <button onClick={() => setSection("roles")}>Roles</button>
      <button onClick={() => setSection("audit")}>Audit Log</button>
      <button onClick={session.logout}>Sign out</button>
      {section === "create-key" && <CreateKey team={null} teams={[]} data={[]} addKey={() => {}} />}
      {section === "model-settings" && <ModelsAndEndpointsPage />}
      <FormFixture section={section} token={session.token} />
      {section === "usage" && <UsagePage teams={[]} organizations={[]} />}
      {section === "team-key-bulk" && (
        <TeamKeysBulkActions
          teamId="team-1"
          accessToken={session.token}
          selected={[
            { token: "key-1", key_alias: "First" },
            { token: "key-2", key_alias: "Second" },
          ]}
          disabled={false}
          selectionMode
          onSelectionModeChange={() => {}}
          onKeysChanged={() => {}}
        />
      )}
      {section === "create-agent" && (
        <>
          <button onClick={() => setCreateAgentOpen(true)}>Open agent form</button>
          <AddAgentForm
            visible={createAgentOpen}
            accessToken={session.token}
            onClose={() => setCreateAgentOpen(false)}
            onSuccess={() => {}}
          />
        </>
      )}
      {section === "access-group-create" && (
        <>
          <button onClick={() => setCreateAccessGroupOpen(true)}>Create Access Group</button>
          {createAccessGroupOpen && <AccessGroupCreateDialog open onOpenChange={setCreateAccessGroupOpen} />}
        </>
      )}
      {section === "multi-model" && (
        <button
          onClick={() => {
            const draft = {
              custom_llm_provider: Providers.OpenAI,
              model_mappings: [
                { public_name: "first", litellm_model: "gpt-4" },
                { public_name: "second", litellm_model: "gpt-4o" },
              ],
            };
            void handleAddModelSubmit(draft, session.token, { resetFields: () => {} });
          }}
        >
          Save models
        </button>
      )}
      {section === "bulk-users" && (
        <BulkCreateUsersButton accessToken={session.token} teams={[]} possibleUIRoles={null} />
      )}
      {section === "mcp-grants" && (
        <fieldset>
          <legend>MCP grants</legend>
          <MCPServerSelector accessToken={session.token} value={mcpSelection} onChange={setMcpSelection} />
          <MCPToolPermissions
            accessToken={session.token}
            selectedServers={mcpSelection.servers}
            toolPermissions={toolPermissions}
            onChange={setToolPermissions}
          />
        </fieldset>
      )}
      {section === "keys" && (
        <>
          <ErrorNotice error={keys.error} />
          <ResultsTable
            columns={["Alias"]}
            rows={keys.data?.keys.map((key: { key_alias: string }) => [key.key_alias]) ?? []}
          />
        </>
      )}
      {![
        "keys",
        "create-key",
        "model-settings",
        "multi-model",
        "add-auto-router",
        "access-group-create",
        "usage",
        "create-agent",
        "team-key-bulk",
      ].includes(section) && <ControlPlanePage section={section} />}
    </>
  );
}

async function submitLoginForm() {
  fireEvent.change(await screen.findByLabelText("Username"), { target: { value: "operator" } });
  fireEvent.change(screen.getByLabelText("Password"), { target: { value: "test-password" } });
  fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
}

async function submitLogin() {
  await submitLoginForm();
  await screen.findByRole("heading", { name: "Global Control Plane" });
}

function renderWorkspace(initialSection = "", searchParams?: string) {
  return render(
    <NuqsTestingAdapter hasMemory searchParams={searchParams}>
      <QueryClientProvider client={new QueryClient()}>
        <FixtureMode initialSection={initialSection} />
      </QueryClientProvider>
    </NuqsTestingAdapter>,
  );
}

async function signIn(initialSection = "", searchParams?: string) {
  const workspace = renderWorkspace(initialSection, searchParams);
  await submitLogin();
  return workspace;
}

function overrideResponse(
  fetcher: ReturnType<typeof mockApi>,
  path: string,
  respond: () => Response | Promise<Response>,
) {
  const originalFetch = fetcher.getMockImplementation();
  if (!originalFetch) throw new Error("Expected an API fixture before overriding its response.");
  fetcher.mockImplementation(async (input, options) =>
    input.split("?")[0] === `${prefix}${path}` ? respond() : originalFetch(input, options),
  );
}

afterEach(() => {
  sessionStorage.clear();
  localStorage.clear();
  vi.unstubAllGlobals();
});

describe("control plane dashboard mode", () => {
  it("shows existing team search-tool grants without listing unsupported tools", async () => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "proxy:read", "proxy:write"], bindings: null });
    overrideResponse(fetcher, "/dataplanes/east/proxy/search_tools/list", () =>
      Response.json({ detail: "Only management routes are proxied." }, { status: 403 }),
    );
    await signIn("search-tool-grants", "?dataplane=east");
    const selector = await screen.findByRole("combobox", { name: "Select search tools (optional)" });
    expect(fetcher.mock.calls.some(([url]) => url.endsWith("/search_tools/list"))).toBe(false);
    expect(selector).toBeDisabled();
    expect(selector).toHaveAccessibleDescription("This action isn't available through the control plane yet.");
    expect(screen.getByText("existing-search-tool")).toBeVisible();
  });
  it.each([
    ["Fleet", ""],
    ["East", "?dataplane=east"],
  ])("omits Lens privacy from the %s account menu", async (_, search) => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "proxy:read", "fleet:read"], bindings: null });
    overrideResponse(fetcher, "/dataplanes/east/proxy/lens/privacy/me", () => new Response(null, { status: 403 }));
    await signIn("mode-sidebar", search);
    await userEvent.click(await screen.findByRole("button", { name: /Account menu/ }));
    const account = await screen.findByRole("dialog");
    expect(within(account).queryByText("Could not load your Lens preference.")).not.toBeInTheDocument();
    expect(fetcher.mock.calls.some(([url]) => url.includes("/lens/privacy/me"))).toBe(false);
  });
  it.each([
    ["fleet-models", "models-and-endpoints"],
    ["fleet-keys", "api-keys"],
  ])("commits the dataplane query before leaving %s", async (section, dataplaneRoute) => {
    mockApi({ scopes: ["dataplanes:read", "proxy:read", "fleet:read"], bindings: null });
    const urlUpdates: string[] = [];
    const router = { ...testRouter, replace: (href: string) => urlUpdates.push(href) };
    render(
      <NuqsTestingAdapter
        defaultOptions={{ limitUrlUpdates: debounce(150) }}
        onUrlUpdate={({ queryString }) => urlUpdates.push(queryString)}
        hasMemory
      >
        <AppRouterContext.Provider value={router}>
          <PathnameContext.Provider value={`/ui/control-plane/${section}/`}>
            <SearchParamsContext.Provider value={new URLSearchParams()}>
              <DashboardMode>
                <DashboardLayout>
                  <ControlPlanePage section={section} />
                </DashboardLayout>
              </DashboardMode>
            </SearchParamsContext.Provider>
          </PathnameContext.Provider>
        </AppRouterContext.Provider>
      </NuqsTestingAdapter>,
    );
    await submitLoginForm();
    fireEvent.click(await screen.findByRole("button", { name: "Search or jump to…" }));
    const palette = await screen.findByRole("dialog", { name: "Command palette" });
    expect(within(palette).getByRole("option", { name: /^Models/ })).not.toHaveAttribute("aria-disabled", "true");
    expect(within(palette).getByRole("option", { name: /^Virtual Keys/ })).toBeVisible();
    await userEvent.keyboard("{Escape}");
    fireEvent.change(await screen.findByRole("combobox", { name: "Dashboard mode" }), { target: { value: "east" } });
    await waitFor(() => expect(urlUpdates).toEqual(["?dataplane=east", `/ui/${dataplaneRoute}/?dataplane=east`]));
    fireEvent.click(screen.getByRole("button", { name: "Search or jump to…" }));
    const eastPalette = await screen.findByRole("dialog", { name: "Command palette" });
    expect(within(eastPalette).getByRole("option", { name: /^Virtual Keys/ })).toBeVisible();
    expect(within(eastPalette).queryByRole("option", { name: /^(Dataplanes|Vector Stores)/ })).not.toBeInTheDocument();
  });

  it("keeps gateway navigation across modes and restores the dataplane after reload", async () => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "proxy:read", "fleet:read"], bindings: null });
    const { unmount } = await signIn("mode-sidebar");
    const picker = () => screen.getByRole("combobox", { name: "Dashboard mode" });
    const sidebar = () => within(screen.getByRole("complementary"));
    expect(picker()).toHaveValue("");
    expect(picker()).toHaveAttribute("title", "Fleet");
    expect(screen.getByRole("option", { name: "Fleet", selected: true })).toBeInTheDocument();
    expect(sidebar().getByRole("link", { name: "Models" })).toHaveAttribute("href", "/ui/control-plane/fleet-models");
    expect(sidebar().getByRole("link", { name: "Teams" })).toHaveAttribute("href", "/ui/control-plane/fleet-teams");
    expect(sidebar().getByRole("link", { name: "Dataplanes" })).toBeInTheDocument();
    expect(sidebar().queryByText("Usage", { exact: true })).not.toBeInTheDocument();
    expect(sidebar().queryByText("DEVELOPER TOOLS", { exact: true })).not.toBeInTheDocument();
    expect(sidebar().getByRole("link", { name: "Virtual Keys" })).toHaveAttribute(
      "href",
      "/ui/control-plane/fleet-keys",
    );
    expect(sidebar().queryByRole("link", { name: /^Fleet (Models|Keys|Teams)$/ })).not.toBeInTheDocument();
    expect(fetcher.mock.calls.some(([url]) => url.includes("/proxy/"))).toBe(false);

    fireEvent.change(picker(), { target: { value: "west" } });
    expect(await screen.findByRole("link", { name: "Virtual Keys" })).toBeInTheDocument();
    expect(picker()).toHaveAttribute("title", "West");
    expect(sidebar().getByRole("link", { name: "Models" })).toHaveAttribute(
      "href",
      "/ui/models-and-endpoints?dataplane=west",
    );
    expect(sidebar().getByRole("link", { name: "Teams" })).toHaveAttribute("href", "/ui/teams?dataplane=west");
    expect(sidebar().getByRole("link", { name: "Virtual Keys" })).toHaveAttribute(
      "href",
      "/ui/api-keys?dataplane=west",
    );
    expect(sidebar().queryByRole("link", { name: "Dataplanes" })).not.toBeInTheDocument();
    expect(sidebar().queryByText("Tools", { exact: true })).not.toBeInTheDocument();
    expect(sidebar().queryByText("DEVELOPER TOOLS", { exact: true })).not.toBeInTheDocument();
    unmount();

    sessionStorage.removeItem(`${controlPlaneSessionKey(prefix)}:dataplane`);
    renderWorkspace("mode-sidebar", "?dataplane=west");
    expect(await screen.findByRole("option", { name: /^West/, selected: true })).toBeInTheDocument();
    fireEvent.change(picker(), { target: { value: "" } });
    await waitFor(() =>
      expect(sidebar().getByRole("link", { name: "Models" })).toHaveAttribute("href", "/ui/control-plane/fleet-models"),
    );
    expect(sidebar().getByRole("link", { name: "Virtual Keys" })).toHaveAttribute(
      "href",
      "/ui/control-plane/fleet-keys",
    );
  });

  it("offers only bound dataplanes when the session lacks Fleet scopes", async () => {
    mockApi({ scopes: ["dataplanes:read", "proxy:read"], bindings: ["west"] });
    await signIn("mode-sidebar");
    expect(screen.queryByRole("option", { name: "Fleet" })).not.toBeInTheDocument();
    expect(screen.queryByRole("option", { name: /^East/ })).not.toBeInTheDocument();
    expect(await screen.findByRole("option", { name: /^West/, selected: true })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Virtual Keys" })).toBeInTheDocument();
  });

  it("keeps the dataplane from a deep link when the next page omits the query", async () => {
    mockApi({ scopes: ["dataplanes:read", "proxy:read", "fleet:read"], bindings: null });
    const { unmount } = await signIn("mode-sidebar");
    fireEvent.change(screen.getByRole("combobox", { name: "Dashboard mode" }), { target: { value: "east" } });
    await screen.findByRole("option", { name: "East", selected: true });
    unmount();

    const linked = renderWorkspace("mode-sidebar", "?dataplane=west");
    await screen.findByRole("option", { name: "West", selected: true });
    linked.unmount();

    renderWorkspace("mode-sidebar");
    expect(await screen.findByRole("combobox", { name: "Dashboard mode" })).toHaveValue("west");
  });

  it("opens provider cost reconciliation for control-plane admins while Errors stays unavailable", async () => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "proxy:read"], bindings: null });
    overrideResponse(fetcher, "/dataplanes/east/proxy/spend/capture_rate", () =>
      Response.json({ detail: "Provider billing is not configured" }, { status: 503 }),
    );
    await signIn("usage");

    await userEvent.click(screen.getByRole("button", { name: "More" }));
    expect(await screen.findByRole("menuitem", { name: "Errors" })).toHaveAttribute("aria-disabled", "true");
    await userEvent.click(screen.getByRole("menuitem", { name: "Provider Cost Reconciliation Beta" }));

    expect(await screen.findByLabelText("First UTC day")).toBeVisible();
    expect(screen.getByRole("button", { name: "Provider Cost Reconciliation Beta" })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: /^Prompt Caching.*Beta$/ })).toBeVisible();
    await waitFor(() =>
      expect(fetcher.mock.calls.some(([url]) => url.includes("/dataplanes/east/proxy/spend/capture_rate?"))).toBe(true),
    );
  });

  it("disables Access Group skill selection without requesting plugins through the control plane", async () => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "proxy:read", "proxy:write"], bindings: null });
    await signIn("access-group-create");

    await userEvent.click(screen.getByRole("button", { name: "Create Access Group" }));
    await userEvent.click(screen.getByRole("tab", { name: "Skills" }));

    expect(screen.getByRole("combobox", { name: "Select skills (optional)" })).toBeDisabled();
    expect(screen.getByText("This action isn't available through the control plane yet.")).toBeVisible();
    expect(fetcher.mock.calls.some(([url]) => url.includes("/claude-code/plugins"))).toBe(false);
  });

  it("does not write an agent key after the selected dataplane changes", async () => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "proxy:read", "proxy:write"], bindings: null });
    const firstWrite = Promise.withResolvers<Response>();
    overrideResponse(fetcher, "/dataplanes/east/proxy/v1/agents", () => firstWrite.promise);
    overrideResponse(fetcher, "/dataplanes/east/proxy/public/agents/fields", () => Response.json([]));
    overrideResponse(fetcher, "/dataplanes/west/proxy/public/agents/fields", () => Response.json([]));
    overrideResponse(fetcher, "/dataplanes/west/proxy/key/generate", () => Response.json({}));
    await signIn("create-agent");

    const picker = screen.getByRole("combobox", { name: "Dashboard mode" });
    fireEvent.click(screen.getByRole("button", { name: "Open agent form" }));
    fireEvent.change(await screen.findByLabelText("Agent Name"), { target: { value: "test-agent" } });
    fireEvent.change(screen.getByLabelText("Display Name"), { target: { value: "Test Agent" } });
    fireEvent.change(screen.getByPlaceholderText("Describe what this agent does..."), { target: { value: "Test" } });
    for (let step = 0; step < 3; step++) {
      await userEvent.click(await screen.findByRole("button", { name: /^Next/ }));
    }
    await userEvent.click(screen.getByRole("button", { name: /^Create Agent/ }));
    await waitFor(() =>
      expect(
        fetcher.mock.calls.some(([url, init]) => url.endsWith("/east/proxy/v1/agents") && init?.method === "POST"),
      ).toBe(true),
    );
    fireEvent.change(picker, { target: { value: "west" } });
    expect(picker).toHaveValue("west");
    await act(async () => firstWrite.resolve(Response.json({ agent_id: "east-agent" })));

    expect(fetcher.mock.calls.filter(([url]) => url.endsWith("/proxy/key/generate"))).toEqual([]);
    expect(await screen.findByText(/dataplane changed/i)).toBeVisible();
  });

  it("does not block remaining team keys after the selected dataplane changes", async () => {
    const user = userEvent.setup();
    const fetcher = mockApi({ scopes: ["dataplanes:read", "proxy:read", "proxy:write"], bindings: null });
    const firstWrite = Promise.withResolvers<Response>();
    overrideResponse(fetcher, "/dataplanes/east/proxy/key/block", () => firstWrite.promise);
    overrideResponse(fetcher, "/dataplanes/west/proxy/key/block", () => Response.json({ blocked: true }));
    await signIn("team-key-bulk");

    const picker = screen.getByRole("combobox", { name: "Dashboard mode" });
    await user.click(screen.getByRole("button", { name: "Actions" }));
    await user.click(await screen.findByRole("menuitem", { name: "Block" }));
    await user.click(screen.getByRole("button", { name: "Apply to 2 keys" }));
    const writes = () => fetcher.mock.calls.filter(([url]) => url.endsWith("/proxy/key/block"));
    await waitFor(() => expect(writes()).toHaveLength(1));
    fireEvent.change(picker, { target: { value: "west" } });
    expect(picker).toHaveValue("west");
    await act(async () => firstWrite.resolve(Response.json({ blocked: true })));

    expect(writes().map(([url]) => url)).toEqual([`${prefix}/dataplanes/east/proxy/key/block`]);
  });

  it.each([200, 403])(
    "does not create an auto router after validation returns %i on a previous dataplane",
    async (status) => {
      const fetcher = mockApi({ scopes: ["dataplanes:read", "proxy:read", "proxy:write"], bindings: null });
      const validation = Promise.withResolvers<Response>();
      const validationPath = "/auto_router/validate_complexity_router_config";
      const names = ["claude-haiku-4-5", "claude-sonnet-4-6"];
      for (const plane of ["east", "west"]) {
        const proxy = `/dataplanes/${plane}/proxy`;
        overrideResponse(fetcher, `${proxy}/model/info`, () => Response.json({ data: [] }));
        overrideResponse(fetcher, `${proxy}/model_group/info`, () =>
          Response.json({
            data: names.map((model_group) => ({ model_group, mode: "chat", providers: ["anthropic"] })),
          }),
        );
        overrideResponse(fetcher, `${proxy}/v2/model/info`, () =>
          Response.json({
            data: names.map((model_name) => ({ model_name, litellm_params: { model: `anthropic/${model_name}` } })),
          }),
        );
        overrideResponse(fetcher, `${proxy}/router/settings`, () => Response.json({}));
        overrideResponse(fetcher, `${proxy}/public/autorouter_presets`, () => Response.json({}));
        overrideResponse(fetcher, `${proxy}/auto_router/availability`, () => Response.json({ allowances: [] }));
        overrideResponse(fetcher, `${proxy}/model/new`, () => Response.json({ model_id: "new-router" }));
      }
      overrideResponse(fetcher, `/dataplanes/east/proxy${validationPath}`, () => validation.promise);
      await signIn("add-auto-router");

      await waitFor(() => expect(screen.getByRole("button", { name: "Add Auto Router" })).toBeEnabled());
      expect(
        fetcher.mock.calls.some(
          ([url, init]) => url.endsWith("/east/proxy/auto_router/availability") && init?.method === "POST",
        ),
      ).toBe(true);
      fireEvent.click(screen.getByRole("button", { name: "Add Auto Router" }));
      await waitFor(() =>
        expect(fetcher.mock.calls.some(([url]) => url.endsWith(`/east/proxy${validationPath}`))).toBe(true),
      );
      fireEvent.change(screen.getByRole("combobox", { name: "Dashboard mode" }), { target: { value: "west" } });
      await screen.findByRole("option", { name: "West", selected: true });
      await act(async () =>
        validation.resolve(
          Response.json(status === 200 ? { valid: true } : { detail: "Unavailable through control plane" }, { status }),
        ),
      );

      expect(fetcher.mock.calls.filter(([url]) => url.endsWith("/proxy/model/new"))).toEqual([]);
      await waitFor(() =>
        expect(screen.getByText("The dataplane changed. Remaining changes were not submitted.")).toBeVisible(),
      );
    },
  );

  it("stops a multi-model submission after the selected dataplane changes", async () => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "proxy:read", "proxy:write"], bindings: null });
    const firstWrite = Promise.withResolvers<Response>();
    const east = `${prefix}/dataplanes/east/proxy/model/new`;
    const west = `${prefix}/dataplanes/west/proxy/model/new`;
    overrideResponse(fetcher, "/dataplanes/east/proxy/model/new", () => firstWrite.promise);
    overrideResponse(fetcher, "/dataplanes/west/proxy/model/new", () => Response.json({}));
    await signIn("multi-model");

    fireEvent.click(screen.getByRole("button", { name: "Save models" }));
    const writes = () => fetcher.mock.calls.filter(([url]) => url === east || url === west);
    await waitFor(() => expect(writes()).toHaveLength(1));
    expect(writes()[0][0]).toBe(east);
    expect(writes()[0][1]).toMatchObject({ method: "POST" });
    const firstRequest = new Response(writes()[0][1]?.body);
    expect(await firstRequest.json()).toMatchObject({ model_name: "first" });

    fireEvent.change(screen.getByRole("combobox", { name: "Dashboard mode" }), { target: { value: "west" } });
    await screen.findByRole("option", { name: "West", selected: true });
    await act(async () => firstWrite.resolve(Response.json({})));

    expect(await screen.findByText(/dataplane changed/i)).toBeInTheDocument();
    expect(writes().map(([url]) => url)).toEqual([east]);
  });

  it("disables unproxied model settings and falls back to deployed models on a direct link", async () => {
    mockApi({ scopes: ["dataplanes:read", "proxy:read", "proxy:write"], bindings: null });
    const user = userEvent.setup({ delay: null });
    await signIn("model-settings", "?tab=pass-through");

    expect(screen.getByRole("tab", { name: "Pass-Through Endpoints" })).toHaveAttribute("aria-disabled", "true");
    expect(screen.getByRole("tab", { name: "Deployed Models" })).toHaveAttribute("aria-selected", "true");
    await user.click(screen.getByRole("button", { name: "Settings" }));
    expect(screen.getByRole("menuitemradio", { name: "Model Retry Settings" })).toHaveAttribute(
      "aria-disabled",
      "true",
    );
  });

  it("disables service account creation and does not fetch Lens status through the control plane", async () => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "proxy:read", "proxy:write"], bindings: null });
    await signIn("create-key");
    fireEvent.click(screen.getByTestId("create-key-button"));

    expect(await screen.findByRole("radio", { name: "Service Account" })).toHaveAttribute("aria-disabled", "true");
    expect(screen.getByRole("button", { name: /^create key$/i })).toBeEnabled();
    expect(screen.queryByRole("switch", { name: "Lens" })).not.toBeInTheDocument();
    expect(fetcher.mock.calls.some(([url]) => url.includes("/lens/service"))).toBe(false);
  });

  it.each([
    { switchDataplanes: false, expectedWrites: ["east", "east"] },
    { switchDataplanes: true, expectedWrites: ["east"] },
  ])(
    "keeps bulk user creation on its starting dataplane (switch=$switchDataplanes)",
    async ({ switchDataplanes, expectedWrites }) => {
      const fetcher = mockApi({ scopes: ["dataplanes:read", "proxy:write"], bindings: null });
      const firstWrite = Promise.withResolvers<Response>();
      const writes: string[] = [];
      overrideResponse(fetcher, "/dataplanes/east/proxy/user/new", () => {
        writes.push("east");
        return writes.length === 1 ? firstWrite.promise : Response.json({ user_id: "second" });
      });
      overrideResponse(fetcher, "/dataplanes/west/proxy/user/new", () => {
        writes.push("west");
        return Response.json({ user_id: "second" });
      });
      await signIn("bulk-users");
      fireEvent.click(screen.getByRole("button", { name: /Bulk Invite Users/ }));
      const csv = new File(
        ["user_email,user_role\nfirst@example.com,internal_user\nsecond@example.com,internal_user"],
        "users.csv",
        { type: "text/csv" },
      );
      fireEvent.change(screen.getByLabelText(/Drag and drop your CSV file here/), { target: { files: [csv] } });
      const [create] = await screen.findAllByRole("button", { name: "Create 2 Users" });
      fireEvent.click(create);
      await waitFor(() => expect(writes).toEqual(["east"]));

      if (switchDataplanes) {
        fireEvent.click(screen.getByRole("button", { name: "Close" }));
        fireEvent.change(await screen.findByRole("combobox", { name: "Dashboard mode" }), {
          target: { value: "west" },
        });
        await waitFor(() => expect(screen.getByRole("combobox", { name: "Dashboard mode" })).toHaveValue("west"));
      }

      await act(async () => firstWrite.resolve(Response.json({ user_id: "first" })));
      expect(writes).toEqual(expectedWrites);
    },
  );

  it("does not add another batch of team members after switching dataplanes", async () => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "proxy:read", "proxy:write"], bindings: null });
    const firstBatch = Promise.withResolvers<Response>();
    const path = "/proxy/team/member_add";
    overrideResponse(fetcher, "/dataplanes/east" + path, () => firstBatch.promise);
    overrideResponse(fetcher, "/dataplanes/west" + path, () => Response.json({ updated_users: [] }));
    await signIn("bulk-members");
    const emails = Array.from({ length: 120 }, (_, index) => `member${index}@example.com`);
    fireEvent.change(screen.getByLabelText("Email addresses"), { target: { value: emails.join("\n") } });
    fireEvent.click(screen.getByRole("button", { name: "Add 120 members" }));
    const requests = () => fetcher.mock.calls.filter(([url]) => url.endsWith(path)).map(([url]) => url);
    await waitFor(() => expect(requests()).toEqual([prefix + "/dataplanes/east" + path]));
    fireEvent.change(screen.getByLabelText("Dashboard mode"), { target: { value: "west" } });
    await waitFor(() => expect(screen.getByLabelText("Dashboard mode")).toHaveValue("west"));
    await act(async () => firstBatch.resolve(Response.json({ updated_users: [] })));
    expect(requests()).toEqual([prefix + "/dataplanes/east" + path]);
  });

  it("returns to sign-in when the control plane rejects the session during a workspace request", async () => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "proxy:read"], bindings: null });
    await signIn();
    await screen.findByRole("option", { name: "East" });
    overrideResponse(fetcher, "/dataplanes/east/proxy/key/list", () =>
      Response.json({ detail: "Session token expired." }, { status: 401 }),
    );
    fireEvent.click(screen.getByRole("button", { name: "Virtual Keys" }));
    expect(await screen.findByRole("heading", { name: "Control Plane Login" })).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent("Your control plane session expired. Sign in again.");
    await waitFor(() => expect(sessionStorage.getItem(controlPlaneSessionKey(prefix))).toBeNull());
    await submitLogin();
  });

  it("keeps the control-plane session when a dataplane rejects its credentials", async () => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "proxy:read"], bindings: null });
    await signIn();
    await screen.findByRole("option", { name: "East" });
    overrideResponse(fetcher, "/dataplanes/east/proxy/key/list", () =>
      Response.json(
        { detail: "Dataplane rejected the credential." },
        {
          status: 401,
          headers: { "X-LiteLLM-Dataplane": "east" },
        },
      ),
    );
    fireEvent.click(screen.getByRole("button", { name: "Virtual Keys" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Dataplane rejected the credential.");
    expect(screen.getByRole("heading", { name: "Global Control Plane" })).toBeInTheDocument();
    expect(sessionStorage.getItem(controlPlaneSessionKey(prefix))).toBe("control-session");
  });

  it("lists saved and configured guardrails on the selected dataplane", async () => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "proxy:read"], bindings: null });
    await signIn();
    await screen.findByRole("option", { name: "East" });
    const result = await getGuardrailsList("control-session");
    expect(result.guardrails.map((guardrail: { guardrail_name: string }) => guardrail.guardrail_name)).toEqual([
      "Configured guardrail",
      "Saved guardrail",
    ]);
    expect(fetcher).toHaveBeenCalledWith(
      `${prefix}/dataplanes/east/proxy/v2/guardrails/list`,
      expect.objectContaining({ method: "GET" }),
    );
  });

  it.each([
    { field: "model_name", value: "Renamed model", body: { model_name: "Renamed model" } },
    { field: "Provider model", value: "openai/replacement", body: { litellm_params: { model: "openai/replacement" } } },
  ])("edits a stored model's $field without resending listed parameters", async ({ body }) => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "proxy:read", "proxy:write"], bindings: null });
    await signIn();
    await screen.findByRole("option", { name: "East" });
    await modelPatchUpdateCall("control-session", body, "model-1");
    expect(fetcher).toHaveBeenCalledWith(
      `${prefix}/dataplanes/east/proxy/model/model-1/update`,
      expect.objectContaining({ method: "PATCH" }),
    );
    const request = fetcher.mock.calls.find(([url]) => url.endsWith("/model/model-1/update"));
    expect(JSON.parse(new TextDecoder().decode(request?.[1]?.body as ArrayBuffer))).toEqual(body);
  });

  it("sends control plane authentication under the discovered server root", async () => {
    const fetcher = mockApi({ scopes: [], bindings: null, rootPath: "/gateway" });
    const otherPlaneKey = controlPlaneSessionKey(`/other${prefix}`);
    sessionStorage.setItem(otherPlaneKey, "other-session");
    await signIn();
    expect(fetcher).toHaveBeenCalledWith(`/gateway${prefix}/auth/login`, expect.objectContaining({ method: "POST" }));
    expect(fetcher).toHaveBeenCalledWith(
      `/gateway${prefix}/auth/me`,
      expect.objectContaining({
        method: "GET",
        headers: { Accept: "application/json", Authorization: ["Bearer", "control-session"].join(" ") },
      }),
    );
    expect(sessionStorage.getItem(otherPlaneKey)).toBe("other-session");
  });

  it("keeps both dashboards and authentication disabled when discovery disables the UI", async () => {
    const fetcher = mockApi({ scopes: [], bindings: null, disabled: true });
    render(
      <QueryClientProvider client={new QueryClient()}>
        <FixtureMode />
      </QueryClientProvider>,
    );
    expect(await screen.findByText("The Admin UI is disabled.")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Sign in" })).not.toBeInTheDocument();
    expect(screen.queryByText("Legacy dashboard")).not.toBeInTheDocument();
    expect(fetcher.mock.calls.map(([url]) => url)).toEqual([configPath]);
  });

  it.each([
    {
      action: "Edit organizations",
      confirm: "Save",
      route: "update",
      method: "PATCH",
      body: { organization_alias: "Renamed", organization_id: "org-1" },
    },
    {
      action: "Delete organizations",
      confirm: "Confirm delete",
      route: "delete",
      method: "DELETE",
      body: { organization_ids: ["org-1"] },
    },
  ])("uses the dataplane HTTP method for $action", async ({ route, method, body }) => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "proxy:read", "proxy:write"], bindings: null });
    await signIn();
    await screen.findByRole("option", { name: "East" });
    if (route === "update") {
      await fetchClient.PATCH("/organization/update", {
        body: { organization_id: "org-1", organization_alias: "Renamed" },
      });
    } else {
      await organizationDeleteCall("control-session", "org-1");
    }
    expect(fetcher).toHaveBeenCalledWith(
      `${prefix}/dataplanes/east/proxy/organization/${route}`,
      expect.objectContaining({ method }),
    );
    const request = fetcher.mock.calls.find(([url]) => url.endsWith(`/organization/${route}`));
    expect(JSON.parse(new TextDecoder().decode(request?.[1]?.body as ArrayBuffer))).toEqual(body);
  });

  it("loads later users with the dataplane's page and page_size parameters", async () => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "proxy:read"], bindings: null });
    await signIn();
    await screen.findByRole("option", { name: "East" });
    const first = await userListCall("control-session", null, 1, 25);
    const next = await userListCall("control-session", null, 2, 25);
    expect(first.users[0]?.user_id).toBe("east-user-1");
    expect(next.users[0]?.user_id).toBe("east-user-2");
    expect(fetcher).toHaveBeenCalledWith(
      expect.stringContaining("/user/list?page=2&page_size=25"),
      expect.objectContaining({ method: "GET" }),
    );
  });

  it("loads model choices through the selected dataplane's model catalog", async () => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "proxy:read"], bindings: null });
    await signIn();
    await screen.findByRole("option", { name: "East" });
    const models = await modelAvailableCall("control-session", "", "", false, "east-team");
    expect(models.data.map(({ id }: { id: string }) => id)).toEqual(["east-model", "east-group"]);
    expect(fetcher).toHaveBeenCalledWith(
      expect.stringContaining("/proxy/model/info?teamId=east-team"),
      expect.objectContaining({ method: "GET" }),
    );
  });

  it("authenticates once and switches dataplanes without contacting either directly", async () => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "proxy:read", "fleet:read"], bindings: null });
    await signIn();
    expect(fetcher).toHaveBeenCalledWith(
      `${prefix}/auth/login`,
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({ username: "operator", password: "test-password" }),
        credentials: "omit",
      }),
    );
    expect(fetcher).toHaveBeenCalledWith(
      `${prefix}/auth/me`,
      expect.objectContaining({
        headers: { Accept: "application/json", Authorization: ["Bearer", "control-session"].join(" ") },
      }),
    );
    expect(sessionStorage.getItem(controlPlaneSessionKey(prefix))).toBe("control-session");
    expect(localStorage.length).toBe(0);
    expect(await screen.findByRole("option", { name: "East" })).toBeInTheDocument();
    expect(await screen.findByRole("option", { name: "West" })).toBeInTheDocument();

    fireEvent.change(screen.getByRole("combobox", { name: "Dashboard mode" }), { target: { value: "east" } });
    fireEvent.click(await screen.findByRole("button", { name: "Virtual Keys" }));
    expect(await screen.findByRole("cell", { name: "East only" })).toBeInTheDocument();
    fireEvent.change(screen.getByRole("combobox", { name: "Dashboard mode" }), { target: { value: "west" } });
    expect(await screen.findByRole("cell", { name: "West only" })).toBeInTheDocument();
    expect(screen.queryByRole("cell", { name: "East only" })).not.toBeInTheDocument();
    expect(fetcher).toHaveBeenCalledWith(
      expect.stringContaining(`${prefix}/dataplanes/west/proxy/key/list?`),
      expect.objectContaining({
        headers: expect.any(Headers),
        credentials: "omit",
        redirect: "error",
      }),
    );
    const west = fetcher.mock.calls.find(([url]) => url.includes("/west/proxy/key/list"));
    expect(new Headers(west?.[1]?.headers).get("Authorization")).toBe(["Bearer", "control-session"].join(" "));
    expect(fetcher.mock.calls.filter(([url]) => url === `${prefix}/auth/login`)).toHaveLength(1);
    expect(fetcher.mock.calls.map(([url]) => url).every((url) => url === configPath || url.startsWith(prefix))).toBe(
      true,
    );

    fireEvent.click(screen.getByRole("button", { name: "Fleet Models" }));
    expect(await screen.findByText("Partial results. Totals do not cover every dataplane.")).toBeInTheDocument();
    expect(screen.getByText("Unreachable: west (connection refused)")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Sign out" }));
    expect(await screen.findByRole("heading", { name: "Control Plane Login" })).toBeInTheDocument();
    expect(sessionStorage.getItem(controlPlaneSessionKey(prefix))).toBeNull();
  });

  it("enforces the binding, leaves scoped admin actions visible, and propagates upstream failures", async () => {
    const fetcher = mockApi({
      scopes: ["dataplanes:read", "dataplanes:write", "proxy:read", "proxy:write"],
      bindings: ["east"],
    });
    await signIn();
    expect(await screen.findByRole("option", { name: "East" })).toBeInTheDocument();
    expect(screen.queryByRole("option", { name: /West/ })).not.toBeInTheDocument();
    fireEvent.change(screen.getByRole("combobox", { name: "Dashboard mode" }), { target: { value: "east" } });
    await screen.findByRole("option", { name: "East", selected: true });
    fireEvent.click(screen.getByRole("button", { name: "Dataplanes" }));
    expect(screen.getByRole("button", { name: "Create dataplane" })).toHaveAttribute("aria-disabled", "true");
    expect(await screen.findByRole("button", { name: "Edit" })).toHaveAttribute("aria-disabled", "true");
    await expect(proxyFetch("/key/generate", { method: "POST" })).resolves.toMatchObject({ status: 503 });
    expect(fetcher).toHaveBeenCalledWith(
      `${prefix}/dataplanes/east/proxy/key/generate`,
      expect.objectContaining({ method: "POST" }),
    );
    expect(fetcher.mock.calls.some(([url]) => url.includes("/west/"))).toBe(false);
  });

  it("closes the registry delete editor on cancel without sending a write", async () => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "dataplanes:write", "proxy:read"], bindings: null });
    const north = { ...plane("north", "North"), source: "runtime" };
    overrideResponse(fetcher, "/dataplanes", () => Response.json({ items: [north] }));
    overrideResponse(fetcher, "/dataplanes/north/health", () => Response.json({ status: "ok" }));

    await signIn("dataplanes");
    const row = await screen.findByRole("row", { name: /north North/ });
    fireEvent.click(within(row).getByRole("button", { name: "Delete" }));
    const cancel = screen.getByRole("button", { name: "Cancel" });
    expect(cancel).toHaveAttribute("type", "button");
    const callsBeforeCancel = fetcher.mock.calls.length;
    fireEvent.click(cancel);

    expect(screen.queryByRole("button", { name: "Confirm delete" })).not.toBeInTheDocument();
    expect(fetcher.mock.calls.slice(callsBeforeCancel)).not.toContainEqual([
      `${prefix}/dataplanes/north`,
      expect.objectContaining({ method: "DELETE" }),
    ]);
  });

  it("updates the picker after creating and deleting a runtime dataplane", async () => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "dataplanes:write", "proxy:read"], bindings: null });
    const north = { ...plane("north", "North"), source: "runtime" };
    let items = [plane("east", "East"), plane("west", "West")];
    overrideResponse(fetcher, "/dataplanes", () => Response.json({ items }));
    overrideResponse(fetcher, "/dataplanes/north/health", () => Response.json({ status: "ok" }));
    const apiFetch = fetcher.getMockImplementation()!;
    fetcher.mockImplementation(async (input, options) => {
      if (input === `${prefix}/dataplanes/north` && options?.method === "PUT") {
        items = [...items, north];
        return Response.json(north);
      }
      if (input === `${prefix}/dataplanes/north` && options?.method === "DELETE") {
        items = items.filter(({ id }) => id !== "north");
        return new Response(null, { status: 204 });
      }
      return apiFetch(input, options);
    });

    await signIn("dataplanes");
    expect(await screen.findByRole("option", { name: "East" })).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: "ID" })).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: "URL" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Create dataplane" }));
    const oidc = screen.getByRole("checkbox", { name: "OIDC token exchange" });
    fireEvent.click(oidc);
    expect(screen.getByRole("option", { name: "RFC 8693" })).toHaveValue("rfc8693");
    expect(screen.getByRole("option", { name: "JWT bearer on-behalf-of" })).toHaveValue("jwt_bearer_obo");
    fireEvent.click(oidc);
    fireEvent.change(screen.getByLabelText("Dataplane ID"), { target: { value: "north" } });
    fireEvent.change(screen.getByLabelText("URL"), { target: { value: north.url } });
    fireEvent.change(screen.getByLabelText("Service token value"), { target: { value: "north-test-token" } });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));

    expect(await screen.findByRole("row", { name: /north North/ })).toBeInTheDocument();
    expect(await screen.findByRole("option", { name: "North" })).toBeInTheDocument();
    fireEvent.change(screen.getByRole("combobox", { name: "Dashboard mode" }), { target: { value: "north" } });
    expect(await screen.findByRole("combobox", { name: "Dashboard mode" })).toHaveValue("north");

    const selectedRow = await screen.findByRole("row", { name: /north North/ });
    fireEvent.click(within(selectedRow).getByRole("button", { name: "Delete" }));
    fireEvent.click(screen.getByRole("button", { name: "Confirm delete" }));

    await waitFor(() => expect(screen.queryByRole("option", { name: /North/ })).not.toBeInTheDocument());
    expect(await screen.findByRole("combobox", { name: "Dashboard mode" })).toHaveValue("");
  });

  it("disables MCP grant changes without requesting unsupported tool discovery", async () => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "proxy:read", "proxy:write"], bindings: null });
    const proxy = "/dataplanes/east/proxy";
    overrideResponse(fetcher, `${proxy}/v1/mcp/server`, () =>
      Response.json([{ server_id: "server-1", server_name: "Test MCP Server" }]),
    );
    overrideResponse(fetcher, `${proxy}/v1/mcp/access_groups`, () => Response.json({ access_groups: [] }));
    overrideResponse(fetcher, `${proxy}/v1/mcp/toolset`, () => Response.json([]));
    overrideResponse(fetcher, `${proxy}/mcp-rest/tools/list`, () => Response.json({}, { status: 403 }));
    await signIn("mcp-grants");

    expect(await screen.findByText("Test MCP Server (server-1)")).toBeInTheDocument();
    const selector = within(screen.getByRole("group", { name: "MCP grants" })).getByRole("combobox");
    expect(selector).toBeDisabled();
    expect(selector).toHaveAccessibleDescription("This action isn't available through the control plane yet.");
    expect(fetcher.mock.calls.some(([url]) => url.includes("/mcp-rest/tools/list"))).toBe(false);
  });

  it("searches deployed fleet models and refreshes the fleet inventory", async () => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "proxy:read", "fleet:read"], bindings: null });
    await signIn();
    fireEvent.click(screen.getByRole("button", { name: "Fleet Models" }));
    expect(await screen.findByRole("cell", { name: "east-model" })).toBeInTheDocument();
    expect(screen.getByText("View deployed models across the dataplanes you can access.")).toBeInTheDocument();
    const search = screen.getByPlaceholderText("Search");
    fireEvent.change(search, { target: { value: "not-a-model" } });
    expect(screen.queryByRole("cell", { name: "east-model" })).not.toBeInTheDocument();
    fireEvent.change(search, { target: { value: "openai" } });
    expect(screen.getByRole("cell", { name: "east-model" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    await waitFor(() => expect(fetcher.mock.calls.filter(([url]) => url.endsWith("/fleet/models"))).toHaveLength(2));
  });

  it("defines a fleet model and shows synchronization failures per dataplane", async () => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "fleet:read", "fleet:write"], bindings: ["east"] });
    const model = { fleet_model_id: "fleet-chat", model_name: "Fleet chat", revision: "r2" };
    overrideResponse(fetcher, "/fleet/models/fleet-chat", () => Response.json(model));
    overrideResponse(fetcher, "/fleet/models/fleet-chat/status", () =>
      Response.json({
        ...model,
        dataplanes: [
          {
            dataplane_id: "east",
            model_id: "deployment",
            state: "unreachable",
            desired_revision: "r2",
            attempted_revision: "r2",
            applied_revision: "r1",
            last_error: "Connection refused",
          },
        ],
      }),
    );
    await signIn("fleet-models");
    fireEvent.click(screen.getByRole("button", { name: "Define model" }));
    const dialog = within(screen.getByRole("dialog", { name: "Define model" }));
    fireEvent.change(dialog.getByRole("textbox", { name: "Fleet model ID" }), { target: { value: "fleet-chat" } });
    fireEvent.change(dialog.getByRole("textbox", { name: "Model name" }), { target: { value: "Fleet chat" } });
    const params = { model: "openai/mock", api_key: "os.environ/MOCK_API_KEY" };
    fireEvent.change(dialog.getByRole("textbox", { name: /LiteLLM parameters/ }), {
      target: { value: JSON.stringify(params) },
    });
    fireEvent.change(dialog.getByRole("textbox", { name: "TPM" }), { target: { value: "0" } });
    expect(dialog.queryByRole("checkbox", { name: "west" })).not.toBeInTheDocument();
    fireEvent.click(dialog.getByRole("checkbox", { name: "east" }));
    fireEvent.click(dialog.getByRole("button", { name: "Save" }));
    const row = within(await screen.findByRole("row", { name: /east unreachable/i }));
    expect(row.getByRole("cell", { name: "r1" })).toBeInTheDocument();
    expect(row.getAllByRole("cell", { name: "r2" })).toHaveLength(2);
    expect(row.getByRole("cell", { name: "Connection refused" })).toBeInTheDocument();
    const expectedModel = { model_name: "Fleet chat", litellm_params: params, tpm: 0, dataplanes: ["east"] };
    expect(fetcher).toHaveBeenCalledWith(
      `${prefix}/fleet/models/fleet-chat?create_only=true`,
      expect.objectContaining({
        method: "PUT",
        body: JSON.stringify(expectedModel),
      }),
    );
  });

  it("shows dataplane reasons when defining a fleet model fails", async () => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "fleet:read", "fleet:write"], bindings: null });
    const problem = {
      type: "urn:litellm:error:fleet-model-conflict",
      title: "Conflict",
      status: 409,
      detail: "Fleet model target selection failed.",
      conflicts: [{ dataplane_id: "east", reason: "Deployment is already managed." }],
    };
    overrideResponse(fetcher, "/fleet/models/fleet-chat", () => Response.json(problem, { status: 409 }));
    await signIn("fleet-models");
    fireEvent.click(await screen.findByRole("button", { name: "Define model" }));
    const dialog = within(await screen.findByRole("dialog", { name: "Define model" }));
    fireEvent.change(dialog.getByRole("textbox", { name: "Fleet model ID" }), { target: { value: "fleet-chat" } });
    fireEvent.change(dialog.getByRole("textbox", { name: "Model name" }), { target: { value: "Fleet chat" } });
    fireEvent.change(dialog.getByRole("textbox", { name: /LiteLLM parameters/ }), {
      target: { value: '{"model":"openai/mock"}' },
    });
    fireEvent.click(dialog.getByRole("checkbox", { name: "east" }));
    fireEvent.click(dialog.getByRole("button", { name: "Save" }));
    const alert = await dialog.findByRole("alert");
    expect(alert).toHaveTextContent("Save failed on the following dataplanes.");
    expect(alert).toHaveTextContent("east: Deployment is already managed.");
  });

  it("rejects a duplicate model ID without falling back to an overwrite", async () => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "fleet:read", "fleet:write"], bindings: null });
    const path = "/fleet/models/fleet-chat";
    const write = vi.fn((url: string) =>
      url.endsWith("?create_only=true")
        ? Response.json({ type: "urn:litellm:error:fleet-model-id-exists" }, { status: 409 })
        : Response.json({ fleet_model_id: "fleet-chat", model_name: "Replacement" }),
    );
    const originalFetch = fetcher.getMockImplementation()!;
    fetcher.mockImplementation(async (url, options) =>
      url.split("?")[0] === `${prefix}${path}` && options?.method === "PUT" ? write(url) : originalFetch(url, options),
    );
    await signIn("fleet-models");
    fireEvent.click(screen.getByRole("button", { name: "Define model" }));
    const dialog = within(screen.getByRole("dialog", { name: "Define model" }));
    fireEvent.change(dialog.getByRole("textbox", { name: "Fleet model ID" }), { target: { value: "fleet-chat" } });
    fireEvent.change(dialog.getByRole("textbox", { name: "Model name" }), { target: { value: "Replacement" } });
    fireEvent.change(dialog.getByRole("textbox", { name: /LiteLLM parameters/ }), {
      target: { value: '{"model":"openai/mock"}' },
    });
    fireEvent.click(dialog.getByRole("checkbox", { name: "east" }));
    fireEvent.click(dialog.getByRole("button", { name: "Save" }));
    expect(await dialog.findByRole("alert")).toHaveTextContent(
      "This fleet model ID already exists. Choose another ID.",
    );
    expect(dialog.getByRole("textbox", { name: "Fleet model ID" })).toHaveValue("fleet-chat");
    expect(write.mock.calls).toEqual([[`${prefix}${path}?create_only=true`]]);
  });

  it.each([
    {
      resources: "models",
      kind: "model",
      field: "Model name",
      missing: "Exactly one deployment must match the exact model name.",
      managed: "Deployment is already managed.",
    },
    {
      resources: "keys",
      kind: "key",
      field: "Key alias",
      missing: "No matching regional key.",
      managed: "Key is already managed.",
    },
  ])("shows adoption failure reasons for fleet $resources", async ({ resources, kind, field, missing, managed }) => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "fleet:read", "fleet:write"], bindings: null });
    const problem = {
      type: `urn:litellm:error:fleet-${kind}-conflict`,
      title: "Conflict",
      status: 409,
      detail: `Fleet ${kind} target selection failed.`,
      conflicts: [
        { dataplane_id: "west", reason: missing },
        { dataplane_id: "east", reason: managed },
      ],
    };
    overrideResponse(fetcher, `/fleet/${resources}/adopt`, () =>
      Response.json(problem, { status: 409, headers: { "Content-Type": "application/problem+json" } }),
    );
    await signIn(`fleet-${resources}`);
    fireEvent.click(screen.getByRole("button", { name: `Adopt ${kind}` }));
    const dialog = within(screen.getByRole("dialog", { name: `Adopt ${kind}` }));
    fireEvent.change(dialog.getByRole("textbox", { name: field }), { target: { value: "Retail" } });
    fireEvent.click(dialog.getByRole("checkbox", { name: "east" }));
    fireEvent.click(dialog.getByRole("checkbox", { name: "west" }));
    fireEvent.click(dialog.getByRole("button", { name: "Save" }));
    const alert = await dialog.findByRole("alert");
    expect(alert).toHaveTextContent(`west: ${missing}`);
    expect(alert).toHaveTextContent(`east: ${managed}`);
  });

  it("adopts a key by alias and loads desired limits for edits", async () => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "fleet:read", "fleet:write"], bindings: null });
    const key = { fleet_key_id: "abc", key_alias: "Retail key", revision: "r1", dataplanes: ["east"] };
    let adopted = false;
    overrideResponse(fetcher, "/fleet/keys", () => Response.json(adopted ? [key] : []));
    overrideResponse(fetcher, "/fleet/keys/adopt", () => {
      adopted = true;
      return Response.json(key);
    });
    overrideResponse(fetcher, "/fleet/keys/abc/desired", () =>
      Response.json({ ...key, adopted_dataplanes: ["east"], desired: { tpm_limit: 100, models: [] } }),
    );
    overrideResponse(fetcher, "/fleet/keys/abc/status", () =>
      Response.json({
        ...key,
        dataplanes: [
          {
            dataplane_id: "west",
            state: "deleted",
            desired_revision: null,
            attempted_revision: null,
            applied_revision: null,
            last_error: null,
          },
        ],
      }),
    );
    overrideResponse(fetcher, "/fleet/keys/abc", () => Response.json(key));
    await signIn("fleet-keys");
    fireEvent.click(screen.getByRole("button", { name: "Adopt key" }));
    const adoption = within(screen.getByRole("dialog", { name: "Adopt key" }));
    fireEvent.change(adoption.getByRole("textbox", { name: "Key alias" }), { target: { value: "Retail key" } });
    fireEvent.click(adoption.getByRole("checkbox", { name: "east" }));
    fireEvent.click(adoption.getByRole("button", { name: "Save" }));
    const row = within(await screen.findByRole("row", { name: /Retail key/ }));
    expect(fetcher).toHaveBeenCalledWith(
      `${prefix}/fleet/keys/adopt`,
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({ key_alias: "Retail key", dataplanes: ["east"] }),
      }),
    );
    fireEvent.click(row.getByRole("button", { name: "Edit key limits" }));
    const editor = within(await screen.findByRole("dialog", { name: "Edit key limits" }));
    expect(editor.getByRole("textbox", { name: "TPM" })).toHaveValue("100");
    expect(editor.queryByRole("checkbox", { name: "west" })).not.toBeInTheDocument();
    fireEvent.change(editor.getByRole("textbox", { name: "TPM" }), { target: { value: "null" } });
    fireEvent.click(editor.getByRole("button", { name: "Save" }));
    expect(await screen.findByRole("row", { name: /west deleted/i })).toBeInTheDocument();
    const update = { models: [], tpm_limit: null, dataplanes: ["east"], expected_revision: "r1" };
    await waitFor(() =>
      expect(fetcher).toHaveBeenCalledWith(
        `${prefix}/fleet/keys/abc`,
        expect.objectContaining({
          method: "PUT",
          body: JSON.stringify(update),
        }),
      ),
    );
  });

  it.each([
    {
      section: "fleet-models",
      list: "/fleet/models/managed",
      resource: "/fleet/models/abc",
      item: { fleet_model_id: "abc", model_name: "Fleet model", desired: { litellm_params: { model: "openai/mock" } } },
      edit: "Edit model",
      warning: "This will delete the model from these dataplanes:",
      payload: { model_name: "Fleet model", litellm_params: { model: "openai/mock" }, dataplanes: ["east"] },
    },
    {
      section: "fleet-keys",
      list: "/fleet/keys",
      resource: "/fleet/keys/abc",
      item: {
        fleet_key_id: "abc",
        key_alias: "Fleet key",
        adopted_dataplanes: ["east", "west"],
        desired: { tpm_limit: 100 },
      },
      edit: "Edit key limits",
      warning: "This will delete the virtual key from these dataplanes:",
      payload: { tpm_limit: 100, dataplanes: ["east"] },
    },
  ])(
    "confirms regional deletion before updating $section",
    async ({ section, list, resource, item, edit, warning, payload }) => {
      const fetcher = mockApi({ scopes: ["dataplanes:read", "fleet:read", "fleet:write"], bindings: null });
      const detail = { ...item, revision: "r1", dataplanes: ["east", "west"] };
      overrideResponse(fetcher, list, () => Response.json([detail]));
      overrideResponse(fetcher, `${resource}/desired`, () => Response.json(detail));
      overrideResponse(fetcher, resource, () => Response.json(detail));
      overrideResponse(fetcher, `${resource}/status`, () => Response.json({ dataplanes: [] }));
      await signIn(section);
      fireEvent.click(await screen.findByRole("button", { name: edit }));
      const editor = within(await screen.findByRole("dialog", { name: edit }));
      fireEvent.click(editor.getByRole("checkbox", { name: "west" }));
      fireEvent.click(editor.getByRole("button", { name: "Save" }));
      const confirmation = within(await screen.findByRole("dialog", { name: "Remove target dataplanes?" }));
      expect(confirmation.getByText(warning)).toBeVisible();
      expect(confirmation.getByRole("list")).toHaveTextContent(/^west$/);
      const puts = () =>
        fetcher.mock.calls.filter(([url, init]) => url === `${prefix}${resource}` && init?.method === "PUT");
      expect(puts()).toHaveLength(0);
      fireEvent.click(confirmation.getByRole("button", { name: "Back" }));
      const reopened = within(screen.getByRole("dialog", { name: edit }));
      expect(reopened.getByRole("checkbox", { name: "west" })).not.toBeChecked();
      expect(puts()).toHaveLength(0);
      fireEvent.click(reopened.getByRole("button", { name: "Save" }));
      fireEvent.click(screen.getByRole("button", { name: "Remove and save" }));
      await waitFor(() => expect(puts()).toHaveLength(1));
      expect(puts()[0][1]?.body).toBe(JSON.stringify({ ...payload, expected_revision: "r1" }));
    },
  );

  it("shows dataplane reasons when saving fleet key limits fails", async () => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "fleet:read", "fleet:write"], bindings: null });
    const key = { fleet_key_id: "abc", key_alias: "Retail key", revision: "r1", dataplanes: ["east"] };
    const reason = "The regional key was deleted. Release this dataplane and adopt it again.";
    const problem = {
      type: "urn:litellm:error:fleet-key-conflict",
      title: "Conflict",
      status: 409,
      detail: "Fleet key target selection failed.",
      conflicts: [{ dataplane_id: "east", reason }],
    };
    overrideResponse(fetcher, "/fleet/keys", () => Response.json([key]));
    overrideResponse(fetcher, "/fleet/keys/abc/desired", () =>
      Response.json({ ...key, adopted_dataplanes: ["east"], desired: { tpm_limit: 100 } }),
    );
    overrideResponse(fetcher, "/fleet/keys/abc", () => Response.json(problem, { status: 409 }));
    await signIn("fleet-keys");
    fireEvent.click(await screen.findByRole("button", { name: "Edit key limits" }));
    const dialog = within(await screen.findByRole("dialog", { name: "Edit key limits" }));
    fireEvent.change(dialog.getByRole("textbox", { name: "TPM" }), { target: { value: "200" } });
    fireEvent.click(dialog.getByRole("button", { name: "Save" }));
    const alert = await dialog.findByRole("alert");
    expect(alert).toHaveTextContent("Save failed on the following dataplanes.");
    expect(alert).toHaveTextContent(`east: ${reason}`);
  });

  it("tells the operator to reload when saving stale fleet key limits", async () => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "fleet:read", "fleet:write"], bindings: null });
    const key = { fleet_key_id: "abc", key_alias: "Retail key", revision: "r1", dataplanes: ["east"] };
    const problem = {
      type: "urn:litellm:error:fleet-revision-conflict",
      title: "Conflict",
      status: 409,
      detail: "The fleet resource changed. Reload and try again.",
    };
    overrideResponse(fetcher, "/fleet/keys", () => Response.json([key]));
    overrideResponse(fetcher, "/fleet/keys/abc/desired", () =>
      Response.json({ ...key, adopted_dataplanes: ["east"], desired: { tpm_limit: 100 } }),
    );
    overrideResponse(
      fetcher,
      "/fleet/keys/abc",
      () =>
        new Response(JSON.stringify(problem), { status: 409, headers: { "Content-Type": "application/problem+json" } }),
    );
    await signIn("fleet-keys");
    fireEvent.click(await screen.findByRole("button", { name: "Edit key limits" }));
    const dialog = within(await screen.findByRole("dialog", { name: "Edit key limits" }));
    fireEvent.change(dialog.getByRole("textbox", { name: "TPM" }), { target: { value: "200" } });
    fireEvent.click(dialog.getByRole("button", { name: "Save" }));

    expect(await dialog.findByRole("alert")).toHaveTextContent(
      "This resource changed since you opened it. Close and reopen the editor to reload it.",
    );
  });

  it.each([
    { removeTarget: false, dialogName: "Edit model" },
    { removeTarget: true, dialogName: "Remove target dataplanes?" },
  ])("shows model save conflicts in the $dialogName dialog", async ({ removeTarget, dialogName }) => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "fleet:read", "fleet:write"], bindings: null });
    const resource = "/fleet/models/abc";
    const detail = {
      fleet_model_id: "abc",
      model_name: "Fleet model",
      revision: "r1",
      dataplanes: ["east", "west"],
      desired: { litellm_params: { model: "openai/mock" } },
    };
    overrideResponse(fetcher, "/fleet/models/managed", () => Response.json([detail]));
    overrideResponse(fetcher, `${resource}/desired`, () => Response.json(detail));
    overrideResponse(fetcher, resource, () =>
      Response.json(
        {
          type: "urn:litellm:error:fleet-model-conflict",
          detail: "Fleet model target selection failed.",
          conflicts: [{ dataplane_id: "east", reason: "Deployment is already managed." }],
        },
        { status: 409 },
      ),
    );
    await signIn("fleet-models");
    fireEvent.click(await screen.findByRole("button", { name: "Edit model" }));
    const editor = within(await screen.findByRole("dialog", { name: "Edit model" }));
    if (removeTarget) fireEvent.click(editor.getByRole("checkbox", { name: "west" }));
    fireEvent.click(editor.getByRole("button", { name: "Save" }));
    const dialog = within(await screen.findByRole("dialog", { name: dialogName }));
    if (removeTarget) fireEvent.click(dialog.getByRole("button", { name: "Remove and save" }));

    const alert = await dialog.findByRole("alert");
    expect(alert).toHaveTextContent("Save failed on the following dataplanes.");
    expect(alert).toHaveTextContent("east: Deployment is already managed.");
  });

  it("tells the operator to reload when saving a stale fleet model", async () => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "fleet:read", "fleet:write"], bindings: null });
    const resource = "/fleet/models/abc";
    const detail = {
      fleet_model_id: "abc",
      model_name: "Fleet model",
      revision: "r1",
      dataplanes: ["east"],
      desired: { litellm_params: { model: "openai/mock" } },
    };
    overrideResponse(fetcher, "/fleet/models/managed", () => Response.json([detail]));
    overrideResponse(fetcher, `${resource}/desired`, () => Response.json(detail));
    overrideResponse(fetcher, resource, () =>
      Response.json({ type: "urn:litellm:error:fleet-revision-conflict" }, { status: 409 }),
    );
    await signIn("fleet-models");
    fireEvent.click(await screen.findByRole("button", { name: "Edit model" }));
    const editor = within(await screen.findByRole("dialog", { name: "Edit model" }));
    fireEvent.click(editor.getByRole("button", { name: "Save" }));

    expect(await editor.findByRole("alert")).toHaveTextContent(
      "This resource changed since you opened it. Close and reopen the editor to reload it.",
    );
  });

  it("deletes a fleet model on every target and shows each target as deleted", async () => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "fleet:read", "fleet:write"], bindings: null });
    const model = { fleet_model_id: "fleet-chat", model_name: "Fleet chat", revision: "r1", tpm: null, rpm: 43 };
    let deleted = false;
    const target = (dataplane_id: string) => ({
      dataplane_id,
      model_id: `${dataplane_id}-deployment`,
      state: deleted ? "deleted" : "applied",
      desired_revision: deleted ? "r2" : "r1",
      attempted_revision: deleted ? "r2" : "r1",
      applied_revision: deleted ? "r2" : "r1",
      last_error: null,
    });
    const status = () => ({ ...model, deleted, dataplanes: [target("east"), target("west")] });
    let managedListGate = Promise.resolve();
    let openManagedList = () => {};
    overrideResponse(fetcher, "/fleet/models/managed", async () => {
      await managedListGate;
      return Response.json([{ ...model, deleted, dataplanes: ["east", "west"] }]);
    });
    overrideResponse(fetcher, "/fleet/models/fleet-chat/status", () => Response.json(status()));
    overrideResponse(fetcher, "/fleet/models/fleet-chat", () => {
      deleted = true;
      managedListGate = new Promise((resolve) => (openManagedList = resolve));
      return Response.json(status(), { status: 202 });
    });
    await signIn("fleet-models");
    const row = within(await screen.findByRole("row", { name: /Fleet chat/ }));
    const inventoryReads = () => fetcher.mock.calls.filter(([url]) => url.endsWith("/fleet/models")).length;
    const readsBeforeDelete = inventoryReads();
    fireEvent.click(row.getByRole("button", { name: "Delete" }));
    const dialog = within(screen.getByRole("dialog", { name: "Delete Fleet chat" }));
    expect(dialog.getByText(/deletes this deployment on every target dataplane/)).toBeInTheDocument();
    fireEvent.click(dialog.getByRole("button", { name: "Delete everywhere" }));
    expect(await row.findByText("Deletion requested")).toBeInTheDocument();
    fireEvent.click(row.getByRole("button", { name: "Release" }));
    const releaseDialog = within(screen.getByRole("dialog", { name: "Release Fleet chat" }));
    expect(releaseDialog.getByText(/cancels any regional deletion still pending/)).toBeInTheDocument();
    fireEvent.click(releaseDialog.getByRole("button", { name: "Cancel" }));
    openManagedList();
    expect(await screen.findByRole("row", { name: /east deleted r2 r2 r2/i })).toBeInTheDocument();
    expect(screen.getByRole("row", { name: /west deleted r2 r2 r2/i })).toBeInTheDocument();
    expect(fetcher).toHaveBeenCalledWith(
      `${prefix}/fleet/models/fleet-chat`,
      expect.objectContaining({ method: "DELETE" }),
    );
    await waitFor(() => expect(inventoryReads()).toBeGreaterThan(readsBeforeDelete));
    expect(row.getByText("Deletion requested")).toBeInTheDocument();
    expect(row.getByRole("button", { name: "Delete" })).toBeDisabled();
    expect(row.getByRole("button", { name: "Edit model" })).toBeDisabled();
    expect(row.getByRole("button", { name: "Release" })).toBeEnabled();
    const [inventorySearch] = screen.getAllByPlaceholderText("Search");
    fireEvent.change(inventorySearch, { target: { value: "fleet chat" } });
    expect(screen.getByRole("row", { name: /^Fleet chat/ })).toBeInTheDocument();
  });

  it("releases a fleet key without deleting it and keeps the dialog open when the release fails", async () => {
    const fetcher = mockApi({ scopes: ["dataplanes:read", "fleet:read", "fleet:write"], bindings: null });
    const key = { fleet_key_id: "abc", key_alias: "Retail key", revision: "r1", deleted: false, dataplanes: ["east"] };
    let attempts = 0;
    overrideResponse(fetcher, "/fleet/keys", () => Response.json(attempts > 1 ? [] : [key]));
    overrideResponse(fetcher, "/fleet/keys/abc/release", () => {
      attempts += 1;
      return attempts === 1
        ? Response.json({ detail: "Fleet key is being reconciled." }, { status: 409 })
        : Response.json({ remaining: [] });
    });
    await signIn("fleet-keys");
    const row = within(await screen.findByRole("row", { name: /Retail key/ }));
    fireEvent.click(row.getByRole("button", { name: "Release" }));
    const dialog = within(screen.getByRole("dialog", { name: "Release Retail key" }));
    expect(dialog.getByText(/keeps working on each dataplane/)).toBeInTheDocument();
    fireEvent.click(dialog.getByRole("button", { name: "Release" }));
    expect(await dialog.findByRole("alert")).toHaveTextContent("409: Fleet key is being reconciled.");
    fireEvent.click(dialog.getByRole("button", { name: "Release" }));
    expect(await screen.findByText("No adopted fleet keys.")).toBeInTheDocument();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    const releases = fetcher.mock.calls.filter(([url]) => url === `${prefix}/fleet/keys/abc/release`);
    expect(releases).toHaveLength(2);
    expect(releases[1][1]).toEqual(
      expect.objectContaining({ method: "POST", body: JSON.stringify({ dataplanes: [] }) }),
    );
    expect(fetcher.mock.calls.some(([, options]) => options?.method === "DELETE")).toBe(false);
  });

  it("leaves legacy worker mode on the existing dashboard", async () => {
    const fetcher = vi.fn(async () => Response.json({ is_control_plane: true, workers: [{ id: "west" }] }));
    vi.stubGlobal("fetch", fetcher);
    render(
      <DashboardMode>
        Legacy dashboard
        <ControlPlaneModeSelector />
      </DashboardMode>,
    );
    expect(await screen.findByText("Legacy dashboard")).toBeInTheDocument();
    expect(screen.queryByRole("combobox", { name: "Dashboard mode" })).not.toBeInTheDocument();
    expect(fetcher.mock.calls.filter(([url]) => typeof url === "string" && url.includes("/auth/"))).toHaveLength(0);
  });

  it("locks a role editor during save and preserves its inputs when the API rejects it", async () => {
    const save = Promise.withResolvers<Response>();
    mockApi({ scopes: ["roles:write", "audit:read"], bindings: null, conflictingRoleSave: () => save.promise });
    await signIn();
    fireEvent.click(screen.getByRole("button", { name: "Roles" }));
    expect(await screen.findByText("No rows match your search or filters.")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Create role" }));
    const name = screen.getByLabelText("Role name");
    fireEvent.change(name, { target: { value: "conflict" } });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    expect(name).toBeDisabled();
    save.resolve(Response.json({ detail: "Role is managed by configuration." }, { status: 409 }));
    expect(await screen.findByRole("alert")).toHaveTextContent("409: Role is managed by configuration.");
    expect(name).toBeEnabled();
    expect(name).toHaveValue("conflict");

    fireEvent.click(screen.getByRole("button", { name: "Audit Log" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("403: Scope no longer granted.");
  });
});
