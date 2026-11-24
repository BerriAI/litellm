import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders, testQueryClient } from "../../../tests/test-utils";
import type { KeyResponse } from "../key_team_helpers/key_list";
import { fetchMCPServers, fetchMCPToolsets, keyUpdateCall, teamInfoCall } from "../networking";
import KeyInfoView from "./key_info_view";

const session = vi.hoisted(() => ({ userId: "proxy-admin-user", userRole: "proxy_admin" }));

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({
    token: "test-token",
    accessToken: "test-token",
    userId: session.userId,
    userEmail: null,
    userRole: session.userRole,
    premiumUser: true,
    disabledPersonalKeyCreation: null,
    showSSOBanner: false,
  }),
}));

vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }), usePathname: () => "/ui/alerts" }));

const noTools = vi.hoisted(() => ({ tools: [], error: null, message: null, stack_trace: null }));

vi.mock("../networking", async () => {
  const actual = await vi.importActual<typeof import("../networking")>("../networking");
  return {
    ...actual,
    keyUpdateCall: vi.fn(),
    teamInfoCall: vi.fn(),
    fetchMCPServers: vi.fn(),
    fetchMCPToolsets: vi.fn(),
    getUiConfig: vi.fn().mockResolvedValue({ admin_ui_disabled: false }),
    fetchMCPAccessGroups: vi.fn().mockResolvedValue([]),
    getUiSettings: vi.fn().mockResolvedValue({ values: {} }),
    getPolicyInfoWithGuardrails: vi.fn().mockResolvedValue({ resolved_guardrails: [] }),
    getPromptsList: vi.fn().mockResolvedValue({ prompts: [] }),
    modelAvailableCall: vi.fn().mockResolvedValue({ data: [{ id: "gpt-4" }] }),
    tagListCall: vi.fn().mockResolvedValue({}),
    getGuardrailsList: vi.fn().mockResolvedValue({ guardrails: [] }),
    getPoliciesList: vi.fn().mockResolvedValue({ policies: [] }),
    getPassThroughEndpointsCall: vi.fn().mockResolvedValue({ endpoints: [] }),
    vectorStoreListCall: vi.fn().mockResolvedValue({ data: [] }),
    agentListCall: vi.fn().mockResolvedValue({ data: [] }),
    getAgentsList: vi.fn().mockResolvedValue({ agents: [] }),
    getAgentAccessGroups: vi.fn().mockResolvedValue([]),
    getClaudeCodePluginsList: vi.fn().mockResolvedValue({ plugins: [], count: 0 }),
    listMCPTools: vi.fn().mockResolvedValue(noTools),
  };
});

const serverAnswers: Record<string, unknown> = {
  "/project/list": [],
  "/organization/list": [],
  "/team/list": [],
  "/v1/access_group": [],
  "/router/settings": { fields: [], current_values: {} },
};

const answerFor = (path: string): unknown =>
  path === "/management/v1/users/me"
    ? { user_id: session.userId, user_role: session.userRole, user_email: null }
    : serverAnswers[path] ?? {};

const answerFromServer = async (input: RequestInfo | URL): Promise<Response> => {
  const url = input instanceof Request ? input.url : String(input);
  return Response.json(answerFor(new URL(url).pathname));
};

const deployServer = {
  server_id: "srv-1",
  server_name: "deploy",
  additional_auth: [{ id: "deploy-bots", auth_type: "api_key" }],
};

const KEY: KeyResponse = {
  token: "test-token-123",
  token_id: "test-token-123",
  key_name: "sk-...TUuw",
  key_alias: "asdasdas",
  spend: 0,
  total_spend: 0,
  max_budget: 0,
  expires: "null",
  models: [],
  aliases: {},
  config: {},
  user_id: "default_user_id",
  team_id: null,
  project_id: null,
  key_type: null,
  last_active: null,
  max_parallel_requests: 10,
  metadata: {
    logging: [],
    tags: ["test-tag"],
  },
  tpm_limit: 10,
  rpm_limit: 10,
  tpd_limit: 250000,
  duration: "30d",
  budget_duration: "30d",
  budget_reset_at: "never",
  allowed_cache_controls: [],
  allowed_routes: [],
  permissions: {},
  model_spend: {},
  model_max_budget: {},
  soft_budget_cooldown: false,
  blocked: false,
  litellm_budget_table: {},
  organization_id: null,
  created_at: "2025-10-29T01:26:41.613000Z",
  updated_at: "2025-10-29T01:47:33.980000Z",
  team_spend: 100,
  team_alias: "",
  team_tpm_limit: 100,
  team_rpm_limit: 100,
  team_max_budget: 100,
  team_models: [],
  team_blocked: false,
  soft_budget: 200,
  team_model_aliases: {},
  team_member_spend: 0,
  team_metadata: {},
  end_user_id: "default_user_id",
  end_user_tpm_limit: 10,
  end_user_rpm_limit: 10,
  end_user_max_budget: 0,
  last_refreshed_at: Date.now(),
  api_key: "sk-...TUuw",
  user_role: "user",
  rpm_limit_per_model: {},
  tpm_limit_per_model: {},
  user_tpm_limit: 10,
  user_rpm_limit: 10,
  user_email: "test@example.com",
  object_permission: {
    object_permission_id: "067002ed-3b01-4bb3-b942-cefa400f0049",
    mcp_servers: [],
    mcp_access_groups: [],
    mcp_tool_permissions: {},
    vector_stores: [],
  },
  auto_rotate: false,
  rotation_interval: undefined,
  last_rotation_at: undefined,
  key_rotation_at: undefined,
};

const teams = [
  { team_id: "team-a", team_alias: "Alpha" },
  { team_id: "team-b", team_alias: "Beta" },
];

const keyWithGrants = {
  ...KEY,
  user_id: "proxy-admin-user",
  team_id: "team-a",
  object_permission: { mcp_servers: ["srv-1"], mcp_auth_profiles: { "srv-1": "deploy-bots" } },
} as KeyResponse;

const editKey = async (keyData: KeyResponse, role = "proxy_admin") => {
  session.userRole = role;
  renderWithProviders(
    <KeyInfoView keyData={keyData} onClose={() => {}} keyId="test-key-id" onKeyDataUpdate={() => {}} teams={teams} />,
  );
  await userEvent.click(screen.getByRole("tab", { name: /settings/i }));
  await userEvent.click(await screen.findByRole("button", { name: /edit settings/i }));
};

const clearMcpServers = async () => {
  await userEvent.click(await screen.findByRole("combobox", { name: /MCP Servers/i }));
  await userEvent.click(await screen.findByRole("option", { name: /deploy/ }));
  await userEvent.keyboard("{Escape}");
};

const renameKey = async (alias: string) => {
  const input = screen.getByDisplayValue("asdasdas");
  await userEvent.clear(input);
  await userEvent.type(input, alias);
};

const saveAndRead = async () => {
  await userEvent.click(await screen.findByRole("button", { name: /save changes/i }));
  await waitFor(() => expect(keyUpdateCall).toHaveBeenCalled());
  return vi.mocked(keyUpdateCall).mock.calls[0][1] as Record<string, unknown>;
};

describe("KeyInfoView saving a key", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.stubGlobal("fetch", vi.fn(answerFromServer));
    testQueryClient.clear();
    vi.mocked(keyUpdateCall).mockResolvedValue({});
    vi.mocked(fetchMCPServers).mockResolvedValue([deployServer] as never);
    vi.mocked(fetchMCPToolsets).mockResolvedValue([]);
    vi.mocked(teamInfoCall).mockResolvedValue({ team_info: { team_id: "team-a", object_permission: {} } });
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("G7-stored-grants-are-left-out-of-an-unrelated-save", async () => {
    await editKey(keyWithGrants);
    await renameKey("renamed");

    const payload = await saveAndRead();

    expect(payload.object_permission).not.toHaveProperty("mcp_auth_profiles");
  });

  it.each([
    ["a team that reaches the server keeps the grant, so none is sent", { mcp_servers: ["srv-1"] }, undefined],
    ["a team that does not reach the server clears the grant the key can no longer use", {}, {}],
  ])("moving the key to %s", async (_name, teamPermission, expectedGrants) => {
    vi.mocked(teamInfoCall).mockImplementation(async (_token: string, teamId: string) => ({
      team_info: { team_id: teamId, object_permission: teamId === "team-b" ? teamPermission : {} },
    }));
    await editKey(keyWithGrants);
    await userEvent.click(screen.getByRole("combobox", { name: "Team" }));
    await userEvent.click(await screen.findByRole("option", { name: /Beta/ }));

    const payload = await saveAndRead();

    expect(payload.team_id).toBe("team-b");
    expect((payload.object_permission as Record<string, unknown>).mcp_auth_profiles).toEqual(expectedGrants);
  });

  it("moving a key that inherits its team's servers to a team that lists none clears the grant it can no longer use", async () => {
    vi.mocked(teamInfoCall).mockImplementation(async (_token: string, teamId: string) => ({
      team_info: {
        team_id: teamId,
        object_permission: teamId === "team-a" ? { mcp_servers: ["srv-1"] } : {},
      },
    }));
    const inheriting = { ...keyWithGrants, object_permission: { mcp_auth_profiles: { "srv-1": "deploy-bots" } } };
    await editKey(inheriting as KeyResponse);
    expect(await screen.findByLabelText("deploy")).toHaveTextContent("deploy-bots");
    await userEvent.click(screen.getByRole("combobox", { name: "Team" }));
    await userEvent.click(await screen.findByRole("option", { name: /Beta/ }));

    const payload = await saveAndRead();

    expect((payload.object_permission as Record<string, unknown>).mcp_auth_profiles).toEqual({});
  });

  it("keeps a stored default on a reachable server without profiles through an unrelated save", async () => {
    const plainServer = { server_id: "srv-plain", server_name: "plain", allow_all_keys: true };
    vi.mocked(fetchMCPServers).mockResolvedValue([deployServer, plainServer] as never);
    const stored = { "srv-1": "deploy-bots", "srv-plain": "default" };
    await editKey({ ...keyWithGrants, object_permission: { mcp_servers: ["srv-1"], mcp_auth_profiles: stored } });
    await renameKey("renamed");

    const payload = await saveAndRead();

    expect(payload.object_permission).not.toHaveProperty("mcp_auth_profiles");
  });

  it("keeps that default when another choice changes", async () => {
    const plainServer = { server_id: "srv-plain", server_name: "plain", allow_all_keys: true };
    vi.mocked(fetchMCPServers).mockResolvedValue([deployServer, plainServer] as never);
    const stored = { "srv-1": "deploy-bots", "srv-plain": "default" };
    await editKey({ ...keyWithGrants, object_permission: { mcp_servers: ["srv-1"], mcp_auth_profiles: stored } });
    await userEvent.click(await screen.findByLabelText("deploy"));
    await userEvent.click(await screen.findByRole("option", { name: "Default profile" }));

    const payload = await saveAndRead();

    expect((payload.object_permission as Record<string, unknown>).mcp_auth_profiles).toEqual({
      "srv-1": "default",
      "srv-plain": "default",
    });
  });

  describe("a server the team reaches only through a unified access group", () => {
    const viaGroup = { ...keyWithGrants, object_permission: { mcp_auth_profiles: { "srv-1": "deploy-bots" } } };

    beforeEach(() => {
      serverAnswers["/v1/access_group"] = [
        { access_group_id: "ag-1", access_group_name: "ops", access_mcp_server_ids: ["srv-1"] },
      ];
      vi.mocked(teamInfoCall).mockResolvedValue({
        team_info: { team_id: "team-a", object_permission: {}, access_group_ids: ["ag-1"] },
      });
    });

    afterEach(() => {
      serverAnswers["/v1/access_group"] = [];
    });

    it("gets a picker row showing the stored profile", async () => {
      await editKey(viaGroup as KeyResponse);

      expect(await screen.findByLabelText("deploy")).toHaveTextContent("deploy-bots");
    });

    it("keeps its stored grant through an unrelated save", async () => {
      await editKey(viaGroup as KeyResponse);
      await screen.findByLabelText("deploy");
      await renameKey("renamed");

      const payload = await saveAndRead();

      expect(payload.object_permission ?? {}).not.toHaveProperty("mcp_auth_profiles");
    });
  });

  describe("a server only the key's own unified access group grants, under a team that lists another", () => {
    const otherServer = { server_id: "srv-other", server_name: "other" };
    const viaOwnGroup = {
      ...keyWithGrants,
      access_group_ids: ["ag-1"],
      object_permission: { mcp_auth_profiles: { "srv-1": "deploy-bots" } },
    } as KeyResponse;

    beforeEach(() => {
      serverAnswers["/v1/access_group"] = [
        { access_group_id: "ag-1", access_group_name: "ops", access_mcp_server_ids: ["srv-1"] },
      ];
      vi.mocked(fetchMCPServers).mockResolvedValue([deployServer, otherServer] as never);
      vi.mocked(teamInfoCall).mockResolvedValue({
        team_info: { team_id: "team-a", object_permission: { mcp_servers: ["srv-other"] } },
      });
    });

    afterEach(() => {
      serverAnswers["/v1/access_group"] = [];
    });

    it("keeps its grant when the MCP selection changes, since the proxy still admits the group's server", async () => {
      await editKey(viaOwnGroup);
      expect(await screen.findByLabelText("deploy")).toHaveTextContent("deploy-bots");
      await userEvent.click(await screen.findByRole("combobox", { name: /MCP Servers/i }));
      await userEvent.click(await screen.findByRole("option", { name: /other/ }));
      await userEvent.keyboard("{Escape}");

      const payload = await saveAndRead();

      expect(payload.object_permission).not.toHaveProperty("mcp_auth_profiles");
    });
  });

  describe("a stored grant whose profile the server no longer lists", () => {
    const retired = {
      ...keyWithGrants,
      object_permission: { mcp_servers: ["srv-1"], mcp_auth_profiles: { "srv-1": "retired" } },
    } as KeyResponse;
    const message = "This server's saved profile no longer exists. Choose another one before saving.";

    it("blocks the save and says so on its row, even for an unrelated change", async () => {
      await editKey(retired);
      await renameKey("renamed");
      await userEvent.click(await screen.findByRole("button", { name: /save changes/i }));

      expect(await screen.findByText(message)).toBeInTheDocument();
      expect(keyUpdateCall).not.toHaveBeenCalled();
    });

    it("saves once the admin picks one of the server's profiles", async () => {
      await editKey(retired);
      await userEvent.click(await screen.findByLabelText("deploy"));
      await userEvent.click(await screen.findByRole("option", { name: "deploy-bots" }));

      const payload = await saveAndRead();

      expect((payload.object_permission as Record<string, unknown>).mcp_auth_profiles).toEqual({
        "srv-1": "deploy-bots",
      });
    });

    it("saves once the admin falls back to the team or default", async () => {
      await editKey(retired);
      await userEvent.click(await screen.findByLabelText("deploy"));
      await userEvent.click(await screen.findByRole("option", { name: "None (team or default)" }));

      const payload = await saveAndRead();

      expect((payload.object_permission as Record<string, unknown>).mcp_auth_profiles).toEqual({});
    });

    it("does not stop an admin viewer, who sees no picker", async () => {
      await editKey(retired, "proxy_admin_viewer");
      await renameKey("renamed");

      const payload = await saveAndRead();

      expect(payload.object_permission ?? {}).not.toHaveProperty("mcp_auth_profiles");
    });
  });

  it("never sends back grants the proxy could not read, and says so", async () => {
    await editKey({ ...keyWithGrants, object_permission: { mcp_servers: ["srv-1"], mcp_auth_profiles: "unreadable" } });
    expect(await screen.findByText(/could not be read/)).toBeInTheDocument();
    await renameKey("renamed");

    const payload = await saveAndRead();

    expect(payload.object_permission).not.toHaveProperty("mcp_auth_profiles");
  });

  it("keeps a stored grant for a server missing from the loaded list when another grant is cleared", async () => {
    const stored = { "srv-1": "deploy-bots", "srv-elsewhere": "ops" };
    await editKey({ ...keyWithGrants, object_permission: { mcp_servers: ["srv-1"], mcp_auth_profiles: stored } });
    await clearMcpServers();

    const payload = await saveAndRead();

    expect((payload.object_permission as Record<string, unknown>).mcp_auth_profiles).toEqual({
      "srv-elsewhere": "ops",
    });
  });

  it("U2-deselected-server-drops-its-grant-from-the-payload", async () => {
    await editKey(keyWithGrants);
    await clearMcpServers();

    const payload = await saveAndRead();

    expect((payload.object_permission as Record<string, unknown>).mcp_auth_profiles).toEqual({});
  });

  it("G7-a-key-owner-who-is-not-a-proxy-admin-sends-no-grant-key-after-removing-a-server", async () => {
    await editKey(keyWithGrants, "internal_user");
    await clearMcpServers();

    const payload = await saveAndRead();

    expect(payload.object_permission).not.toHaveProperty("mcp_auth_profiles");
  });
});
