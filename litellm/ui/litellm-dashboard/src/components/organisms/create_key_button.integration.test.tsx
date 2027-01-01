import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  act,
  fireEvent,
  renderWithProviders,
  screen,
  testQueryClient,
  waitFor,
  within,
} from "../../../tests/test-utils";
import type { Team } from "../key_team_helpers/key_list";
import { keyCreateCall, keyCreateServiceAccountCall, modelAvailableCall, userFilterUICall } from "../networking";
import { toast } from "@/lib/toast";
import CreateKey from "./create_key_button";

const state = vi.hoisted(() => ({
  authorized: {
    accessToken: "test-token",
    userId: "test-user-id",
    userRole: "Admin",
    premiumUser: false,
  },
  roleOnServer: null as string | null,
  can: {} as Record<string, boolean>,
  uiSettings: {} as Record<string, unknown>,
  tags: {} as Record<string, { name: string }>,
  teams: [] as {
    team_id: string;
    team_alias: string;
    models: string[];
    organization_id?: string;
    members_with_roles?: { user_id: string; user_email?: string | null; role: string }[];
    team_member_permissions?: string[];
  }[],
  organizations: [] as { organization_id: string; organization_alias: string }[],
  accessGroups: [] as { access_group_id: string; access_group_name: string }[],
  projects: [] as { project_id: string; project_alias: string; team_id?: string | null; models?: string[] }[],
  lensServiceError: false,
  includeAdvancedJsonFields: false,
  requiredAdvancedFields: [] as string[],
}));

vi.mock("@/lib/toast", () => ({
  toast: {
    success: vi.fn(),
    info: vi.fn(),
    warning: vi.fn(),
    error: vi.fn(),
    fromError: vi.fn(),
    dismiss: vi.fn(),
  },
}));
vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({ default: () => state.authorized }));
vi.mock("@/app/(dashboard)/hooks/currentUser/useCurrentUser", async () => {
  const { useCallback, useState } = await import("react");
  return {
    useRefreshCurrentUser: () => {
      const [, rerender] = useState(0);
      return useCallback(async () => {
        if (state.roleOnServer) state.authorized = { ...state.authorized, userRole: state.roleOnServer };
        rerender((count) => count + 1);
      }, []);
    },
  };
});
vi.mock("@/app/(dashboard)/hooks/budgets/useBudgetOptions", () => ({
  useBudgetOptions: () => ({
    data: [{ budget_id: "svc-a-budget", max_budget: 0.5, created_at: "", updated_at: "" }],
  }),
}));
vi.mock("@/app/(dashboard)/hooks/useCan", () => ({
  default: (capability: string) => state.can[capability] ?? true,
}));
vi.mock("@/app/(dashboard)/hooks/organizations/useOrganizations", () => ({
  useOrganizations: () => ({ data: state.organizations, isLoading: false }),
}));
vi.mock("@/app/(dashboard)/hooks/projects/useProjects", () => ({
  useProjects: () => ({ data: state.projects, isLoading: false }),
}));
vi.mock("@/app/(dashboard)/hooks/uiSettings/useUISettings", () => ({
  useUISettings: () => ({ data: { values: state.uiSettings } }),
}));
vi.mock("@/app/(dashboard)/hooks/tags/useTags", () => ({
  useTags: () => ({ data: state.tags, isLoading: false }),
}));
vi.mock("@/app/(dashboard)/hooks/teams/useTeams", () => ({
  useInfiniteTeams: () => ({
    data: { pages: [{ teams: state.teams, total: state.teams.length, page: 1, page_size: 50, total_pages: 1 }] },
    fetchNextPage: vi.fn(),
    hasNextPage: false,
    isFetchingNextPage: false,
    isLoading: false,
  }),
}));
vi.mock("@/app/(dashboard)/hooks/accessGroups/useAccessGroups", () => ({
  useAccessGroups: () => ({ data: state.accessGroups, isLoading: false, isError: false }),
}));
vi.mock("@/app/(dashboard)/hooks/mcpServers/useMCPServers", () => ({
  useMCPServers: () => ({ data: [], isLoading: false }),
}));
vi.mock("@/app/(dashboard)/hooks/mcpServers/useMCPAccessGroups", () => ({
  useMCPAccessGroups: () => ({ data: [], isLoading: false }),
}));
vi.mock("@/app/(dashboard)/hooks/mcpServers/useMCPToolsets", () => ({
  useMCPToolsets: () => ({ data: [], isLoading: false }),
}));

vi.mock("../networking", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../networking")>();
  const emptyMcpTools = { tools: [], error: null, message: null, stack_trace: null };
  return {
    ...actual,
    keyCreateCall: vi.fn().mockResolvedValue({ key: "sk-created", soft_budget: null }),
    keyCreateServiceAccountCall: vi.fn().mockResolvedValue({ key: "sk-service-account", soft_budget: null }),
    modelAvailableCall: vi.fn().mockResolvedValue({ data: [{ id: "gpt-4" }] }),
    getGuardrailsList: vi.fn().mockResolvedValue({ guardrails: [] }),
    getPoliciesList: vi.fn().mockResolvedValue({ policies: [] }),
    getPromptsList: vi.fn().mockResolvedValue({ prompts: [] }),
    getPossibleUserRoles: vi.fn().mockResolvedValue({}),
    userFilterUICall: vi.fn().mockResolvedValue([]),
    getAgentsList: vi.fn().mockResolvedValue({ agents: [] }),
    getClaudeCodePluginsList: vi.fn().mockResolvedValue({
      plugins: [
        { name: "public-skill", enabled: true },
        { name: "private-skill", enabled: false },
      ],
      count: 2,
    }),
    getPassThroughEndpointsCall: vi.fn().mockResolvedValue({ endpoints: [] }),
    vectorStoreListCall: vi.fn().mockResolvedValue({ data: [] }),
    listMCPTools: vi.fn().mockResolvedValue(emptyMcpTools),
    getRouterSettingsCall: vi.fn().mockResolvedValue({ router_settings: {} }),
  };
});

const OPENAPI_SCHEMA = {
  components: {
    schemas: {
      GenerateKeyRequest: {
        properties: {
          key: { type: "string", title: "Key" },
          soft_budget: { type: "number", title: "Soft Budget" },
          blocked: { type: "boolean", title: "Blocked" },
          model_max_budget: {
            anyOf: [
              { type: "object", additionalProperties: { $ref: "#/components/schemas/BudgetConfig" } },
              { type: "null" },
            ],
            title: "Model Max Budget",
          },
          max_budget: { type: "number", title: "Max Budget" },
          allowed_routes: { anyOf: [{ type: "array", items: {} }, { type: "null" }], title: "Allowed Routes" },
          send_invite_email: { anyOf: [{ type: "boolean" }, { type: "null" }], title: "Send Invite Email" },
        },
      },
    },
  },
};

const ADVANCED_JSON_FIELDS = {
  enforced_params: { type: "object", title: "Enforced Params" },
  schema_json: { type: "string", format: "json", title: "Schema JSON" },
};

const SECTIONS = {
  mcp: /MCP Settings/i,
  agent: /Agent Settings/i,
  skill: /Skill Settings/i,
  logging: /Logging Settings/i,
  router: /Router Settings/i,
  aliases: /Model Aliases/i,
  lifecycle: /Key Lifecycle/i,
  advanced: /Advanced Settings/i,
} as const;

const ALL_CLOSED_PAYLOAD = {
  organization_id: undefined,
  project_id: undefined,
  team_id: null,
  key_alias: "contract-key",
  models: [],
  key_type: "llm_api",
  user_id: "test-user-id",
  send_invite_email: undefined,
  duration: null,
  metadata: "{}",
};

const OPTIONAL_OPEN_PAYLOAD = {
  ...ALL_CLOSED_PAYLOAD,
  max_budget: undefined,
  budget_duration: undefined,
  tpm_limit: undefined,
  tpm_limit_type: null,
  rpm_limit: undefined,
  rpm_limit_type: null,
  tpd_limit: undefined,
  throttle_on_budget_exceeded: undefined,
  enable_prompt_caching: undefined,
  guardrails: undefined,
  policies: undefined,
  prompts: undefined,
  access_group_ids: undefined,
  allowed_passthrough_routes: undefined,
  allowed_vector_store_ids: undefined,
  tags: undefined,
};

const ROUTER_SETTINGS_DEFAULT = {
  routing_strategy: null,
  allowed_fails: null,
  cooldown_time: null,
  num_retries: null,
  timeout: null,
  retry_after: null,
  fallbacks: null,
  context_window_fallbacks: null,
  retry_policy: null,
  model_group_alias: null,
  enable_tag_filtering: false,
  routing_strategy_args: null,
  weights: null,
};

const SECTION_PAYLOAD_ADDITIONS: Record<keyof typeof SECTIONS, Record<string, unknown>> = {
  mcp: { allowed_mcp_servers_and_groups: { servers: [], accessGroups: [] } },
  agent: { allowed_agents_and_groups: undefined },
  skill: {},
  logging: {},
  router: { router_settings: ROUTER_SETTINGS_DEFAULT },
  aliases: {},
  lifecycle: {},
  advanced: { allowed_ips: undefined, key: undefined, soft_budget: undefined, blocked: undefined },
};

const ALL_OPEN_PAYLOAD = {
  ...OPTIONAL_OPEN_PAYLOAD,
  ...SECTION_PAYLOAD_ADDITIONS.mcp,
  ...SECTION_PAYLOAD_ADDITIONS.agent,
  ...SECTION_PAYLOAD_ADDITIONS.router,
  ...SECTION_PAYLOAD_ADDITIONS.advanced,
};

const renderCreateKey = (props: Partial<React.ComponentProps<typeof CreateKey>> = {}) =>
  renderWithProviders(<CreateKey team={null} teams={[]} data={[]} addKey={vi.fn()} {...props} />);

const openModal = async (props: Partial<React.ComponentProps<typeof CreateKey>> = {}) => {
  const view = renderCreateKey(props);
  await userEvent.click(screen.getByTestId("create-key-button"));
  await screen.findByRole("button", { name: /^create key$/i });
  return view;
};

const userSearchInput = (): Promise<HTMLElement> =>
  screen.findByPlaceholderText("Type email or user ID to search for users");

const pickAlice = async () => {
  vi.mocked(userFilterUICall).mockResolvedValue([{ user_id: "alice", user_email: "alice@example.com" }] as never);
  await userEvent.type(await userSearchInput(), "alice");
  await userEvent.click(await screen.findByRole("option", { name: "alice@example.com (alice)" }));
};

const BUDGET_AND_RATE_LIMIT_SECTIONS = ["Budget Settings", "Advanced Budget Settings", "Rate Limit Settings"];

const openSection = async (name: RegExp) => {
  const trigger = await screen.findByRole("button", { name });
  await userEvent.click(trigger);
  if (!name.test("Optional Settings") || trigger.getAttribute("aria-expanded") !== "true") return;
  for (const nested of BUDGET_AND_RATE_LIMIT_SECTIONS) {
    const nestedTrigger = await screen.findByRole("button", { name: nested });
    if (nestedTrigger.getAttribute("aria-expanded") !== "true") await userEvent.click(nestedTrigger);
  }
};

const nameTheKey = async (alias = "contract-key") => {
  await userEvent.type(await screen.findByLabelText(/Key Name/), alias);
};

const submit = async () => {
  await userEvent.click(screen.getByRole("button", { name: /^create key$/i }));
};

const createdPayload = async () => {
  await waitFor(() => {
    expect(vi.mocked(keyCreateCall)).toHaveBeenCalled();
  });
  return vi.mocked(keyCreateCall).mock.calls[0][2] as Record<string, unknown>;
};

describe("CreateKey", () => {
  beforeEach(() => {
    testQueryClient.clear();
    state.authorized = { accessToken: "test-token", userId: "test-user-id", userRole: "Admin", premiumUser: false };
    state.roleOnServer = null;
    state.can = {};
    state.uiSettings = {};
    state.tags = {};
    state.teams = [];
    state.organizations = [];
    state.projects = [];
    state.accessGroups = [];
    state.lensServiceError = false;
    state.includeAdvancedJsonFields = false;
    state.requiredAdvancedFields = [];
    vi.mocked(keyCreateCall).mockClear().mockResolvedValue({ key: "sk-created", soft_budget: null });
    vi.mocked(keyCreateServiceAccountCall)
      .mockClear()
      .mockResolvedValue({ key: "sk-service-account", soft_budget: null });
    vi.mocked(userFilterUICall).mockClear().mockResolvedValue([]);
    vi.mocked(toast.fromError).mockClear();
    vi.mocked(modelAvailableCall)
      .mockClear()
      .mockResolvedValue({ data: [{ id: "gpt-4" }] });
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = input instanceof Request ? input.url : String(input);
        if (url.includes("/lens/service")) {
          if (state.lensServiceError) return Response.json({ error: "Unavailable" }, { status: 503 });
          return Response.json({ configured: true });
        }
        if (url.includes("openapi.json")) {
          if (!state.includeAdvancedJsonFields && state.requiredAdvancedFields.length === 0) {
            return { ok: true, status: 200, json: async () => OPENAPI_SCHEMA } as unknown as Response;
          }
          const GenerateKeyRequest = {
            properties: {
              ...OPENAPI_SCHEMA.components.schemas.GenerateKeyRequest.properties,
              ...(state.includeAdvancedJsonFields ? ADVANCED_JSON_FIELDS : {}),
            },
            required: state.requiredAdvancedFields,
          };
          return Response.json({ components: { schemas: { GenerateKeyRequest } } });
        }
        return { ok: true, status: 200, json: async () => ({}) } as unknown as Response;
      }),
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  describe("Lens tracing", () => {
    it("keeps creation available without an override when Lens status cannot be loaded", async () => {
      state.lensServiceError = true;
      await openModal();
      expect(await screen.findByText("Unknown")).toBeInTheDocument();
      expect(screen.getByText("Lens connection status is unavailable")).toBeInTheDocument();
      expect(screen.queryByText("Off", { exact: true })).not.toBeInTheDocument();
      expect(screen.getByRole("switch", { name: "Lens" })).toHaveAttribute("aria-disabled", "true");
      await nameTheKey();
      expect(screen.getByRole("button", { name: /^create key$/i })).toBeEnabled();
      await submit();
      const payload = await createdPayload();
      expect(JSON.parse(String(payload.metadata))).not.toHaveProperty("lens_enabled");
    });

    it("starts on for a configured gateway without sending a key override", async () => {
      await openModal();
      const toggle = screen.getByRole("switch", { name: "Lens" });
      await waitFor(() => expect(toggle).not.toHaveAttribute("aria-disabled", "true"));
      expect(toggle).toBeChecked();
      expect(screen.getByText("Tracing")).toBeInTheDocument();
      await nameTheKey();
      await submit();
      const payload = await createdPayload();
      expect(JSON.parse(String(payload.metadata))).not.toHaveProperty("lens_enabled");
    });

    it("stores an explicit opt-out in a new key's metadata", async () => {
      await openModal();
      const toggle = screen.getByRole("switch", { name: "Lens" });
      await waitFor(() => expect(toggle).not.toHaveAttribute("aria-disabled", "true"));
      await userEvent.click(toggle);
      await nameTheKey();
      await submit();
      const payload = await createdPayload();
      expect(JSON.parse(String(payload.metadata))).toHaveProperty("lens_enabled", false);
    });

    it("follows a disabled team without creating an accidental true override", async () => {
      const team: Team = {
        team_id: "lens-disabled-team",
        team_alias: "Disabled team",
        metadata: { lens_enabled: false },
        models: [],
        max_budget: null,
        budget_duration: null,
        tpm_limit: null,
        rpm_limit: null,
        organization_id: "",
        created_at: "",
        keys: [],
        members_with_roles: [],
        spend: 0,
      };
      await openModal({ team, teams: [team] });
      const toggle = screen.getByRole("switch", { name: "Lens" });
      await waitFor(() => expect(toggle).not.toHaveAttribute("aria-disabled", "true"));
      expect(toggle).not.toBeChecked();
      await nameTheKey();
      await submit();
      const payload = await createdPayload();
      expect(JSON.parse(String(payload.metadata))).not.toHaveProperty("lens_enabled");
    });
  });

  describe("submit payload contract", () => {
    it("sends only the always-mounted fields when every collapsible section is closed", async () => {
      await openModal();
      await nameTheKey();
      await submit();

      expect(await createdPayload()).toStrictEqual(ALL_CLOSED_PAYLOAD);
    });

    it("registers the Optional Settings fields as undefined-valued keys once that section is open", async () => {
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      await submit();

      expect(await createdPayload()).toStrictEqual(OPTIONAL_OPEN_PAYLOAD);
    });

    it("opens the budget and rate limit sections by default, keeps advanced budget minimized, and minimizes each on its own", async () => {
      await openModal();
      await userEvent.click(await screen.findByRole("button", { name: /Optional Settings/i }));

      const budgetTrigger = await screen.findByRole("button", { name: "Budget Settings" });
      expect(screen.getByLabelText(/Max Budget \(USD\)/)).toBeVisible();
      expect(screen.getByLabelText(/Reset Budget/)).toBeVisible();
      expect(screen.getByLabelText(/Tokens per minute Limit/)).toBeVisible();
      expect(screen.getByLabelText(/Requests per minute Limit/)).toBeVisible();
      expect(screen.getByText("Budget Fallbacks")).not.toBeVisible();

      await userEvent.click(screen.getByRole("button", { name: "Advanced Budget Settings" }));
      expect(screen.getByText("Budget Fallbacks")).toBeVisible();

      await userEvent.click(budgetTrigger);
      expect(screen.getByLabelText(/Max Budget \(USD\)/)).not.toBeVisible();
      expect(screen.getByText("Budget Fallbacks")).not.toBeVisible();
      expect(screen.getByLabelText(/Tokens per minute Limit/)).toBeVisible();

      await userEvent.click(screen.getByRole("button", { name: "Rate Limit Settings" }));
      expect(screen.getByLabelText(/Tokens per minute Limit/)).not.toBeVisible();
    });

    it("still sends a budget and a rate limit typed into sections the user minimized again", async () => {
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      fireEvent.change(screen.getByLabelText(/Max Budget \(USD\)/), { target: { value: "150.75" } });
      fireEvent.change(screen.getByLabelText(/Tokens per minute Limit/), { target: { value: "1000" } });
      await userEvent.click(screen.getByRole("button", { name: "Budget Settings" }));
      await userEvent.click(screen.getByRole("button", { name: "Rate Limit Settings" }));
      await submit();

      expect(await createdPayload()).toMatchObject({ max_budget: "150.75", tpm_limit: "1000" });
    });

    it("sends the full mounted field set when every section is open", async () => {
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      for (const trigger of Object.values(SECTIONS)) {
        await openSection(trigger);
      }
      await screen.findByLabelText("Soft Budget");
      await submit();

      expect(await createdPayload()).toStrictEqual(ALL_OPEN_PAYLOAD);
    });

    it.each(Object.keys(SECTIONS) as (keyof typeof SECTIONS)[])(
      "adds exactly the %s section's own keys when it is the only nested section open",
      async (section) => {
        await openModal();
        await nameTheKey();
        await openSection(/Optional Settings/i);
        await openSection(SECTIONS[section]);
        if (section === "advanced") {
          await screen.findByLabelText("Soft Budget");
        }
        await submit();

        expect(await createdPayload()).toStrictEqual({
          ...OPTIONAL_OPEN_PAYLOAD,
          ...SECTION_PAYLOAD_ADDITIONS[section],
        });
      },
    );

    it.each([
      [
        "every section closed",
        false,
        ["team_id", "key_alias", "models", "key_type", "user_id", "duration", "metadata"],
      ],
      [
        "Optional Settings open",
        true,
        [
          "team_id",
          "key_alias",
          "models",
          "key_type",
          "tpm_limit_type",
          "rpm_limit_type",
          "user_id",
          "duration",
          "metadata",
        ],
      ],
    ])("serialises to exactly the wire keys with %s", async (_label, openOptional, wireKeys) => {
      await openModal();
      await nameTheKey();
      if (openOptional) {
        await openSection(/Optional Settings/i);
      }
      await submit();

      const serialised = JSON.parse(JSON.stringify(await createdPayload())) as Record<string, unknown>;
      expect(Object.keys(serialised).sort()).toStrictEqual([...wireKeys].sort());
    });

    it("sends the IP addresses and networks entered in Advanced Settings", async () => {
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      await openSection(SECTIONS.advanced);
      fireEvent.change(await screen.findByLabelText("Allowed IPs"), {
        target: { value: "192.0.2.0/24, 2001:db8::7" },
      });
      await submit();

      expect(await createdPayload()).toMatchObject({ allowed_ips: ["192.0.2.0/24", "2001:db8::7"] });
    });

    it("submits selected and custom allowed routes even if Optional Settings is closed", async () => {
      await openModal();
      await nameTheKey();
      await userEvent.click(screen.getByRole("combobox", { name: /Key Type/i }));
      await userEvent.click(await screen.findByRole("option", { name: /Full Access/ }));
      await openSection(/Optional Settings/i);
      await openSection(SECTIONS.advanced);
      const routes = await screen.findByRole("combobox", { name: "Allowed Routes" });
      await userEvent.click(routes);
      await userEvent.click(await screen.findByRole("option", { name: "/mcp", exact: true }));
      await userEvent.type(routes, "/custom/*");
      await userEvent.click(await screen.findByRole("option", { name: /\/custom\/\*/ }));
      await userEvent.tab();
      await userEvent.click(screen.getByRole("button", { name: "Optional Settings" }));
      await submit();

      expect(await createdPayload()).toMatchObject({ key_type: "default", allowed_routes: ["/mcp", "/custom/*"] });
    });

    it("blocks creation until typed route text is selected or cleared", async () => {
      await openModal();
      await nameTheKey();
      await userEvent.click(screen.getByRole("combobox", { name: /Key Type/i }));
      await userEvent.click(await screen.findByRole("option", { name: /Full Access/ }));
      const routes = await screen.findByRole("combobox", { name: "Allowed Routes" });
      await userEvent.type(routes, "/custom/*");
      await userEvent.tab();
      await submit();

      expect(await screen.findByText("Select a route or clear the search text.")).toBeVisible();
      expect(keyCreateCall).not.toHaveBeenCalled();

      await userEvent.clear(routes);
      await submit();
      expect(JSON.parse(JSON.stringify(await createdPayload()))).not.toHaveProperty("allowed_routes");
    });

    it("keeps unselected text pending when the admin removes the last route", async () => {
      await openModal();
      await nameTheKey();
      await userEvent.click(screen.getByRole("combobox", { name: /Key Type/i }));
      await userEvent.click(await screen.findByRole("option", { name: /Full Access/ }));
      const routes = await screen.findByRole("combobox", { name: "Allowed Routes" });
      await userEvent.click(routes);
      await userEvent.click(await screen.findByRole("option", { name: "/mcp", exact: true }));
      await userEvent.type(routes, "/custom/*");
      await userEvent.tab();
      await userEvent.click(within(screen.getByLabelText("/mcp")).getByRole("button"));
      await submit();

      expect(await screen.findByText("Select a route or clear the search text.")).toBeVisible();
      expect(keyCreateCall).not.toHaveBeenCalled();
    });

    it("shows an already selected custom route instead of offering to create it again", async () => {
      await openModal();
      await nameTheKey();
      await userEvent.click(screen.getByRole("combobox", { name: /Key Type/i }));
      await userEvent.click(await screen.findByRole("option", { name: /Full Access/ }));
      const routes = await screen.findByRole("combobox", { name: "Allowed Routes" });
      await userEvent.type(routes, "/custom/*");
      await userEvent.click(await screen.findByRole("option", { name: 'Create "/custom/*"' }));
      await userEvent.type(routes, "/custom/*");

      expect(await screen.findByRole("option", { name: "/custom/*", exact: true })).toHaveAttribute(
        "aria-selected",
        "true",
      );
      expect(screen.queryByRole("option", { name: 'Create "/custom/*"' })).not.toBeInTheDocument();
    });

    it.each([
      [/^AI APIs/, "llm_api"],
      [/^Management/, "management"],
    ])("omits custom routes when switching to %s", async (option, keyType) => {
      await openModal();
      await nameTheKey();
      await userEvent.click(screen.getByRole("combobox", { name: /Key Type/i }));
      await userEvent.click(await screen.findByRole("option", { name: /Full Access/ }));
      await userEvent.click(await screen.findByRole("combobox", { name: "Allowed Routes" }));
      await userEvent.click(await screen.findByRole("option", { name: "/mcp", exact: true }));
      await userEvent.tab();
      await userEvent.click(screen.getByRole("combobox", { name: /Key Type/i }));
      await userEvent.click(await screen.findByRole("option", { name: option }));
      await submit();

      const payload = await createdPayload();
      expect(payload.key_type).toBe(keyType);
      expect(payload).not.toHaveProperty("allowed_routes");
    });

    it("does not offer route restrictions to a non-admin creating a Full Access key", async () => {
      state.authorized = { ...state.authorized, userRole: "Internal User" };
      await openModal();
      await nameTheKey();
      await userEvent.click(screen.getByRole("combobox", { name: /Key Type/i }));
      await userEvent.click(await screen.findByRole("option", { name: /Full Access/ }));
      await openSection(/Optional Settings/i);
      await openSection(SECTIONS.advanced);
      await screen.findByLabelText("Soft Budget");
      expect(screen.queryByLabelText("Allowed Routes")).not.toBeInTheDocument();
      await submit();

      expect(await createdPayload()).not.toHaveProperty("allowed_routes");
    });

    it("moves a picked private skill under object_permission.skills and off the top level", async () => {
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      await openSection(SECTIONS.skill);
      await userEvent.click(await screen.findByRole("combobox", { name: "Select skills (optional)" }));
      await userEvent.click(await screen.findByRole("option", { name: "private-skill (private)" }));
      await userEvent.keyboard("{Escape}");
      await submit();

      const payload = await createdPayload();
      expect(payload.object_permission).toStrictEqual({ skills: ["private-skill"] });
      expect(payload).not.toHaveProperty("allowed_skills");
    });

    it("omits a budget typed into a section the user closed again, rather than sending it as null", async () => {
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      await userEvent.type(await screen.findByLabelText(/Max Budget \(USD\)/), "150.75");
      await openSection(/Optional Settings/i);
      await submit();

      const payload = await createdPayload();
      expect(payload).not.toHaveProperty("max_budget");
      expect(payload).toStrictEqual(ALL_CLOSED_PAYLOAD);
    });

    it("restores the typed budget when the closed section is expanded again before submit", async () => {
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      await userEvent.type(await screen.findByLabelText(/Max Budget \(USD\)/), "150.75");
      await openSection(/Optional Settings/i);
      await openSection(/Optional Settings/i);

      expect(await screen.findByLabelText(/Max Budget \(USD\)/)).toHaveValue(150.75);

      await submit();

      expect(await createdPayload()).toStrictEqual({ ...OPTIONAL_OPEN_PAYLOAD, max_budget: "150.75" });
    });

    it("sends a typed max budget as a string, not a number", async () => {
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      await userEvent.type(await screen.findByLabelText(/Max Budget \(USD\)/), "150.75");
      await submit();

      const payload = await createdPayload();
      expect(payload.max_budget).toBe("150.75");
    });

    it.each([
      ["Tokens per minute Limit (TPM)", "tpm_limit"],
      ["Requests per minute Limit (RPM)", "rpm_limit"],
      ["Tokens per day Limit (TPD)", "tpd_limit"],
    ])("routes a typed %s into the %s payload key", async (label, key) => {
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      await userEvent.type(await screen.findByLabelText(label), "42");
      await submit();

      expect((await createdPayload())[key]).toBe("42");
    });

    it("routes the shared rate-limit-type control into its own payload key", async () => {
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      await userEvent.click(await screen.findByLabelText(/TPM Rate Limit Type/));
      await userEvent.click(await screen.findByRole("option", { name: /Guaranteed throughput/ }));
      await submit();

      const payload = await createdPayload();
      expect(payload.tpm_limit_type).toBe("guaranteed_throughput");
      expect(payload.rpm_limit_type).toBeNull();
    });

    it("routes a typed expiry into duration, which is otherwise coalesced to null", async () => {
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      await openSection(SECTIONS.lifecycle);
      await userEvent.type(await screen.findByLabelText("Expire Key"), "45d");
      await submit();

      expect((await createdPayload()).duration).toBe("45d");
    });

    it("drops a typed expiry back to null when its section is collapsed before submit", async () => {
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      await openSection(SECTIONS.lifecycle);
      await userEvent.type(await screen.findByLabelText("Expire Key"), "45d");
      await openSection(SECTIONS.lifecycle);
      await submit();

      expect((await createdPayload()).duration).toBeNull();
    });

    it("routes a selected budget reset window into budget_duration", async () => {
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      await userEvent.click(await screen.findByLabelText("Reset Budget"));
      await userEvent.click(await screen.findByRole("option", { name: "daily" }));
      await submit();

      expect((await createdPayload()).budget_duration).toBe("24h");
    });

    it("sends an explicit null budget_duration when the never-resets window is chosen", async () => {
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      await userEvent.click(await screen.findByLabelText("Reset Budget"));
      await userEvent.click(await screen.findByRole("option", { name: /never resets/i }));
      await submit();

      const payload = await createdPayload();
      expect("budget_duration" in payload).toBe(true);
      expect(payload.budget_duration).toBeNull();
    });

    it("routes typed tags into the tags key", async () => {
      state.tags = { production: { name: "production" } };
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      await userEvent.type(await screen.findByLabelText("Tags"), "production{Enter}");
      await submit();

      expect((await createdPayload()).tags).toStrictEqual(["production"]);
    });

    it("routes a chosen access group into access_group_ids", async () => {
      state.accessGroups = [{ access_group_id: "ag-1", access_group_name: "Group One" }];
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);

      await userEvent.click(await screen.findByLabelText("Select access groups (optional)"));
      await userEvent.click(await screen.findByRole("option", { name: /Group One/ }));
      await userEvent.keyboard("{Escape}");
      await submit();

      expect((await createdPayload()).access_group_ids).toStrictEqual(["ag-1"]);
    });

    it("uses the per-model editor as the only budget input and submits both rows", async () => {
      state.authorized.premiumUser = true;
      vi.mocked(modelAvailableCall).mockResolvedValue({ data: [{ id: "model-a" }, { id: "model-b" }] });
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      await openSection(SECTIONS.advanced);
      expect(await screen.findByLabelText("Soft Budget")).toBeInTheDocument();
      expect(screen.queryByRole("textbox", { name: /^Model Max Budget/i })).not.toBeInTheDocument();

      for (const [index, [model, limit]] of [
        ["model-a", "0.2"],
        ["model-b", "0.8"],
      ].entries()) {
        await userEvent.click(screen.getByRole("button", { name: /Add Model Budget/i }));
        await userEvent.click(screen.getAllByPlaceholderText("Select model")[index]);
        await userEvent.click(await screen.findByRole("option", { name: model }));
        fireEvent.change(screen.getAllByPlaceholderText("Max Budget")[index], { target: { value: limit } });
        await userEvent.click(screen.getByText("Monthly", { selector: "[data-slot=select-value]" }));
        await userEvent.click(await screen.findByRole("option", { name: /Calendar month/i }));
      }
      await submit();
      expect((await createdPayload()).model_max_budget).toStrictEqual({
        "model-a": { budget_limit: 0.2, time_period: "1mo" },
        "model-b": { budget_limit: 0.8, time_period: "1mo" },
      });
    });

    it("moves the schema-driven Advanced Settings fields onto the payload under their own keys", async () => {
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      await openSection(SECTIONS.advanced);
      await userEvent.type(await screen.findByLabelText("Soft Budget"), "12");
      await submit();

      const payload = await createdPayload();
      expect(payload.soft_budget).toBe(12);
      expect(payload).toHaveProperty("key");
    });

    it("drops the schema-driven custom key field when the proxy disables custom API keys", async () => {
      state.uiSettings = { disable_custom_api_keys: true };
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      await openSection(SECTIONS.advanced);
      await screen.findByLabelText("Soft Budget");
      await submit();

      const payload = await createdPayload();
      expect(payload).not.toHaveProperty("key");
      expect(payload).toHaveProperty("soft_budget");
    });

    it.each(["Enforced Params", "Schema JSON"])("blocks submission while %s contains malformed JSON", async (label) => {
      state.includeAdvancedJsonFields = true;
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      await openSection(SECTIONS.advanced);
      const field = await screen.findByRole("textbox", { name: label });

      fireEvent.change(field, { target: { value: "{" } });
      await waitFor(() => expect(field).toHaveAttribute("aria-invalid", "true"));
      await submit();
      expect(keyCreateCall).not.toHaveBeenCalled();
      expect(toast.fromError).not.toHaveBeenCalled();

      fireEvent.change(field, { target: { value: "{}" } });
      await waitFor(() => expect(field).not.toHaveAttribute("aria-invalid"));
      await submit();
      await createdPayload();
    });

    it("blocks submission until a required advanced field is filled", async () => {
      state.requiredAdvancedFields = ["soft_budget"];
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      await openSection(SECTIONS.advanced);
      const field = await screen.findByRole("spinbutton", { name: "Soft Budget" });

      await submit();
      await waitFor(() => expect(field).toHaveAttribute("aria-invalid", "true"));
      expect(keyCreateCall).not.toHaveBeenCalled();

      fireEvent.change(field, { target: { value: "12" } });
      await waitFor(() => expect(field).not.toHaveAttribute("aria-invalid"));
      await submit();
      expect((await createdPayload()).soft_budget).toBe(12);
    });

    it("drops the policy and prompt keys entirely for a role that cannot see those fields", async () => {
      state.can = { viewPolicies: false, viewPrompts: false };
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      await submit();

      const payload = await createdPayload();
      expect(payload).not.toHaveProperty("policies");
      expect(payload).not.toHaveProperty("prompts");
      expect(payload).toHaveProperty("guardrails");
    });

    it("keeps disable_global_guardrails out of the payload while the switch is off", async () => {
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      await submit();

      expect(await createdPayload()).not.toHaveProperty("disable_global_guardrails");
    });

    it("sends disable_global_guardrails once the switch is on", async () => {
      state.authorized = { ...state.authorized, premiumUser: true };
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      await userEvent.click(await screen.findByRole("switch", { name: /Disable Global Guardrails/ }));
      await submit();

      expect((await createdPayload()).disable_global_guardrails).toBe(true);
    });

    it("hides the disable_global_guardrails switch from a non-admin", async () => {
      state.authorized = { ...state.authorized, userRole: "Internal User" };
      await openModal();
      await openSection(/Optional Settings/i);

      expect(screen.queryByRole("switch", { name: /Disable Global Guardrails/i })).not.toBeInTheDocument();
    });

    it("shows the disable_global_guardrails switch to a proxy admin", async () => {
      await openModal();
      await openSection(/Optional Settings/i);

      expect(await screen.findByRole("switch", { name: /Disable Global Guardrails/i })).toBeInTheDocument();
    });

    it("folds a metadata JSON string back through JSON.stringify", async () => {
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      await userEvent.type(await screen.findByLabelText("Metadata"), '{{"team":"research"}');
      await submit();

      expect((await createdPayload()).metadata).toBe('{"team":"research"}');
    });

    const addBudgetAlertRow = async (threshold: string, emails: string) => {
      await userEvent.click(await screen.findByRole("button", { name: "Add Budget Alert Threshold" }));
      const thresholds = screen.getAllByPlaceholderText("% of budget");
      fireEvent.change(thresholds[thresholds.length - 1], { target: { value: threshold } });
      const recipients = screen.getAllByPlaceholderText("Additional recipients, e.g. finance@example.com");
      fireEvent.change(recipients[recipients.length - 1], { target: { value: emails } });
    };

    it("merges the budget alert rows into the metadata JSON box content", async () => {
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      fireEvent.change(await screen.findByLabelText("Metadata"), { target: { value: '{"team":"research"}' } });
      await addBudgetAlertRow("80", "shared-mailbox@example.com, finance-dl@example.com");
      await submit();

      const payload = await createdPayload();
      expect(JSON.parse(String(payload.metadata))).toEqual({
        team: "research",
        max_budget_alert_emails: { "80": ["shared-mailbox@example.com", "finance-dl@example.com"] },
      });
      expect(payload).not.toHaveProperty("max_budget_alert_emails");
    });

    it("moves a recipient map typed into the metadata JSON box into the rows on blur", async () => {
      vi.mocked(toast.info).mockClear();
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      await addBudgetAlertRow("80", "row@example.com");
      const metadataBox = await screen.findByLabelText("Metadata");
      fireEvent.change(metadataBox, {
        target: { value: JSON.stringify({ team: "research", max_budget_alert_emails: { "80": "typed@example.com" } }) },
      });
      fireEvent.blur(metadataBox);

      expect(toast.info).toHaveBeenCalledWith(
        "Moved alert thresholds 80% from metadata to the Budget Alert Thresholds rows",
      );
      expect(screen.getByPlaceholderText("Additional recipients, e.g. finance@example.com")).toHaveValue(
        "typed@example.com",
      );
      await submit();

      expect(JSON.parse(String((await createdPayload()).metadata))).toEqual({
        team: "research",
        max_budget_alert_emails: { "80": ["typed@example.com"] },
      });
    });

    it("blocks the create on a duplicate budget alert threshold", async () => {
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      await addBudgetAlertRow("80", "a@example.com");
      await addBudgetAlertRow("80", "b@example.com");
      await submit();

      expect(await screen.findAllByText("Duplicate threshold")).toHaveLength(2);
      expect(vi.mocked(keyCreateCall)).not.toHaveBeenCalled();
    });

    it("reopens the minimized budget sections to show a duplicate budget alert threshold", async () => {
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      await addBudgetAlertRow("80", "a@example.com");
      await addBudgetAlertRow("80", "b@example.com");
      await userEvent.click(screen.getByRole("button", { name: "Budget Settings" }));
      await submit();

      const errors = await screen.findAllByText("Duplicate threshold");
      await waitFor(() => expect(errors[0]).toBeVisible());
      expect(vi.mocked(keyCreateCall)).not.toHaveBeenCalled();
    });

    it("carries the typed key alias and the chosen team onto the wire", async () => {
      state.teams = [{ team_id: "team-1", team_alias: "Team One", models: [] }];
      await openModal({ teams: state.teams as unknown as Team[] });
      await nameTheKey("wire-alias");
      await userEvent.click(await screen.findByLabelText("Team"));
      await userEvent.click(await screen.findByRole("option", { name: /Team One/ }));
      await submit();

      expect(await createdPayload()).toMatchObject({ key_alias: "wire-alias", team_id: "team-1" });
    });

    it("offers a team member only the teams where they are allowed to create keys", async () => {
      state.authorized = { ...state.authorized, userRole: "Internal User" };
      const membership = (role: string) => [{ user_id: state.authorized.userId, user_email: null, role }];
      state.teams = [
        {
          team_id: "team-allowed",
          team_alias: "Keys Allowed",
          models: [],
          members_with_roles: membership("user"),
          team_member_permissions: ["/key/generate"],
        },
        {
          team_id: "team-blocked",
          team_alias: "Keys Blocked",
          models: [],
          members_with_roles: membership("user"),
          team_member_permissions: ["/key/info"],
        },
        {
          team_id: "team-administered",
          team_alias: "Team I Administer",
          models: [],
          members_with_roles: membership("admin"),
          team_member_permissions: [],
        },
      ];
      await openModal({ teams: state.teams as unknown as Team[] });
      await userEvent.click(await screen.findByLabelText("Team"));

      expect(await screen.findByRole("option", { name: /Keys Allowed/ })).toBeInTheDocument();
      expect(screen.getByRole("option", { name: /Team I Administer/ })).toBeInTheDocument();
      expect(screen.queryByRole("option", { name: /Keys Blocked/ })).not.toBeInTheDocument();
    });

    it("sends team_id as an explicit null when no team is chosen", async () => {
      await openModal();
      await nameTheKey();
      await submit();

      expect(await createdPayload()).toHaveProperty("team_id", null);
    });

    it("offers service-account-only teams for service-account owners", async () => {
      state.authorized = { ...state.authorized, userRole: "Internal User" };
      state.teams = [
        {
          team_id: "service-team",
          team_alias: "Service Team",
          models: [],
          members_with_roles: [{ user_id: state.authorized.userId, role: "user" }],
          team_member_permissions: ["/key/service-account/generate"],
        },
        {
          team_id: "personal-team",
          team_alias: "Personal Team",
          models: [],
          members_with_roles: [{ user_id: state.authorized.userId, role: "user" }],
          team_member_permissions: ["/key/generate"],
        },
      ];
      await openModal({ team: state.teams[1] as Team, teams: state.teams as Team[] });
      await userEvent.click(screen.getByRole("radio", { name: "Service Account" }));
      expect(screen.getByLabelText("Team")).toHaveValue("");
      await userEvent.click(await screen.findByLabelText("Team"));
      expect(screen.queryByRole("option", { name: /Personal Team/ })).not.toBeInTheDocument();
      await userEvent.click(await screen.findByRole("option", { name: /Service Team/ }));
      await userEvent.click(screen.getByRole("radio", { name: "You" }));
      expect(screen.getByLabelText("Team")).toHaveValue("");
      await userEvent.click(screen.getByRole("radio", { name: "Service Account" }));
      await userEvent.click(screen.getByLabelText("Team"));
      await userEvent.click(await screen.findByRole("option", { name: /Service Team/ }));
      fireEvent.change(await screen.findByLabelText(/Service Account ID/), { target: { value: "svc-only" } });
      await submit();

      await waitFor(() => expect(vi.mocked(keyCreateServiceAccountCall)).toHaveBeenCalled());
      expect(vi.mocked(keyCreateServiceAccountCall).mock.calls[0][1]).toMatchObject({ team_id: "service-team" });
    });

    it("offers projects for a selected team outside the parent's team page", async () => {
      state.authorized = { ...state.authorized, userRole: "Internal User" };
      state.teams = [
        {
          team_id: "team-later-page",
          team_alias: "Later Team",
          models: [],
          members_with_roles: [{ user_id: state.authorized.userId, role: "user" }],
          team_member_permissions: ["/key/generate"],
        },
      ];
      state.projects = [
        { project_id: "project-later-page", project_alias: "Later Project", team_id: "team-later-page" },
      ];
      await openModal({ teams: [] });
      await userEvent.click(await screen.findByLabelText("Team"));
      await userEvent.click(await screen.findByRole("option", { name: /Later Team/ }));
      await userEvent.click(await screen.findByLabelText("Project"));
      await userEvent.click(await screen.findByRole("option", { name: /Later Project/ }));
      await nameTheKey();
      await submit();

      expect(await createdPayload()).toMatchObject({ team_id: "team-later-page", project_id: "project-later-page" });
    });

    it("offers a proxy admin projects outside the parent's team page", async () => {
      state.projects = [{ project_id: "project-remote", project_alias: "Remote Project", team_id: "team-remote" }];
      await openModal({ teams: [] });
      await userEvent.click(await screen.findByLabelText("Project"));
      await userEvent.click(await screen.findByRole("option", { name: /Remote Project/ }));
      await nameTheKey();
      await submit();

      expect(await createdPayload()).toMatchObject({ team_id: "team-remote", project_id: "project-remote" });
    });

    it("does not select an ineligible team through a project", async () => {
      state.authorized = { ...state.authorized, userRole: "Internal User" };
      state.teams = [
        {
          team_id: "team-blocked",
          team_alias: "Keys Blocked",
          models: [],
          members_with_roles: [{ user_id: state.authorized.userId, role: "user" }],
          team_member_permissions: [],
        },
      ];
      state.projects = [
        { project_id: "project-blocked", project_alias: "Blocked Project", team_id: "team-blocked" },
        { project_id: "project-missing", project_alias: "Missing Team Project", team_id: "team-missing" },
        { project_id: "project-unowned", project_alias: "Unowned Project", team_id: null },
      ];
      await openModal({ teams: state.teams as unknown as Team[] });
      await userEvent.click(await screen.findByLabelText("Project"));
      expect(screen.queryByRole("option", { name: /Blocked Project/ })).not.toBeInTheDocument();
      expect(screen.queryByRole("option", { name: /Missing Team Project/ })).not.toBeInTheDocument();
      await userEvent.click(await screen.findByRole("option", { name: /Unowned Project/ }));
      await nameTheKey();
      await submit();

      expect(await createdPayload()).toMatchObject({ team_id: null, project_id: "project-unowned" });
    });

    it.fails(
      "adds no keys for an Optional Settings section the user opened but never filled (expected to fail until the forms revamp, tri-state PATCH tracker)",
      async () => {
        await openModal();
        await nameTheKey();
        await openSection(/Optional Settings/i);
        await submit();

        expect(await createdPayload()).toStrictEqual(ALL_CLOSED_PAYLOAD);
      },
    );
  });

  describe("key ownership", () => {
    it("stamps the signed-in user onto user_id when the key is owned by you", async () => {
      await openModal();
      await nameTheKey();
      await submit();

      expect((await createdPayload()).user_id).toBe("test-user-id");
    });

    it("mounts the user search control only once Another User is chosen", async () => {
      await openModal();
      expect(screen.queryByPlaceholderText("Type email or user ID to search for users")).not.toBeInTheDocument();

      await userEvent.click(screen.getByRole("radio", { name: "Another User" }));

      expect(await userSearchInput()).toBeInTheDocument();
    });

    it("keeps send_invite_email out of the payload for another user while the switch is off", async () => {
      await openModal();
      await nameTheKey();
      await userEvent.click(screen.getByRole("radio", { name: "Another User" }));
      await pickAlice();
      await submit();

      const payload = await createdPayload();
      expect(payload.user_id).toBe("alice");
      expect(payload.send_invite_email).toBeUndefined();
    });

    it("sends send_invite_email for another user once the email switch is on", async () => {
      await openModal();
      await nameTheKey();
      await userEvent.click(screen.getByRole("radio", { name: "Another User" }));
      await pickAlice();
      await userEvent.click(await screen.findByRole("switch", { name: /Email the key to its owner/ }));
      await submit();

      expect(await createdPayload()).toMatchObject({ user_id: "alice", send_invite_email: true });
    });

    it("sends send_invite_email for a key owned by you once the email switch is on", async () => {
      await openModal();
      await nameTheKey();
      await userEvent.click(await screen.findByRole("switch", { name: /Email the key to its owner/ }));
      await submit();

      expect(await createdPayload()).toMatchObject({ user_id: "test-user-id", send_invite_email: true });
    });

    it("does not offer the email switch for a service account key", async () => {
      await openModal();
      await userEvent.click(screen.getByRole("radio", { name: "Service Account" }));

      expect(screen.queryByRole("switch", { name: /Email the key to its owner/ })).not.toBeInTheDocument();
    });

    it("offers send_invite_email only as the owner switch, never as a free-text advanced field", async () => {
      await openModal();
      await openSection(/Optional Settings/i);
      await openSection(SECTIONS.advanced);

      expect(await screen.findByRole("spinbutton", { name: "Soft Budget" })).toBeInTheDocument();
      expect(screen.queryByRole("textbox", { name: "Send Invite Email" })).not.toBeInTheDocument();
    });

    it("hides the Another User option from a non-admin", async () => {
      state.authorized = { ...state.authorized, userRole: "Internal User" };
      await openModal();

      expect(screen.queryByRole("radio", { name: "Another User" })).not.toBeInTheDocument();
    });

    describe("for a team admin", () => {
      const administeredTeam = {
        team_id: "team-admin-of",
        team_alias: "Administered Team",
        models: [],
        members_with_roles: [
          { user_id: "test-user-id", role: "admin" },
          { user_id: "member-1", role: "user", user_email: "member@example.com" },
        ],
      };
      const joinedTeam = {
        team_id: "team-member-of",
        team_alias: "Joined Team",
        models: [],
        members_with_roles: [
          { user_id: "test-user-id", role: "user" },
          { user_id: "outsider-1", role: "admin", user_email: "outsider@example.com" },
        ],
      };

      beforeEach(() => {
        state.authorized = { ...state.authorized, userRole: "Internal User" };
        state.teams = [joinedTeam, administeredTeam];
      });

      it("hides the Another User option until the proxy enables create_member_keys", async () => {
        state.uiSettings = { team_admin_editable_team_fields: ["max_budget"] };
        await openModal({ teams: state.teams as unknown as Team[] });

        expect(screen.queryByRole("radio", { name: "Another User" })).not.toBeInTheDocument();
      });

      it("creates a key for a member of an administered team without the proxy-wide user search", async () => {
        state.uiSettings = { team_admin_editable_team_fields: ["create_member_keys"] };
        await openModal({ teams: state.teams as unknown as Team[] });
        await nameTheKey();
        await userEvent.click(screen.getByRole("radio", { name: "Another User" }));

        await userEvent.click(await screen.findByLabelText(/^Team/));
        expect(await screen.findByRole("option", { name: /Administered Team/ })).toBeInTheDocument();
        expect(screen.queryByRole("option", { name: /Joined Team/ })).not.toBeInTheDocument();
        await userEvent.click(screen.getByRole("option", { name: /Administered Team/ }));

        await userEvent.click(await screen.findByLabelText(/^User ID/));
        expect(await screen.findAllByRole("option")).toHaveLength(1);
        await userEvent.click(screen.getByRole("option", { name: "member@example.com (member-1)" }));
        await submit();

        expect(await createdPayload()).toMatchObject({ user_id: "member-1", team_id: "team-admin-of" });
        expect(userFilterUICall).not.toHaveBeenCalled();
      });
    });

    it("routes a service account through the service account endpoint and stamps the alias into metadata", async () => {
      state.teams = [{ team_id: "team-1", team_alias: "Team One", models: [] }];
      await openModal({ teams: state.teams as unknown as Team[] });
      await userEvent.click(screen.getByRole("radio", { name: "Service Account" }));
      await userEvent.type(await screen.findByLabelText(/Service Account ID/), "svc-account-1");

      await userEvent.click(await screen.findByLabelText("Team"));
      await userEvent.click(await screen.findByRole("option", { name: /Team One/ }));

      await submit();

      await waitFor(() => {
        expect(vi.mocked(keyCreateServiceAccountCall)).toHaveBeenCalled();
      });
      expect(vi.mocked(keyCreateCall)).not.toHaveBeenCalled();
      const payload = vi.mocked(keyCreateServiceAccountCall).mock.calls[0][1] as Record<string, unknown>;
      expect(JSON.parse(String(payload.metadata))).toStrictEqual({ service_account_id: "svc-account-1" });
      expect(payload).not.toHaveProperty("user_id");
    });

    it("sends the chosen default customer budget with a service account", async () => {
      state.teams = [{ team_id: "team-1", team_alias: "Team One", models: [] }];
      await openModal({ teams: state.teams as unknown as Team[] });
      await userEvent.click(screen.getByRole("radio", { name: "Service Account" }));
      await userEvent.type(await screen.findByLabelText(/Service Account ID/), "svc-account-1");
      await userEvent.click(await screen.findByLabelText("Team"));
      await userEvent.click(await screen.findByRole("option", { name: /Team One/ }));
      await openSection(/Optional Settings/i);
      await userEvent.click(await screen.findByRole("combobox", { name: "Default Customer Budget" }));
      await userEvent.click(await screen.findByRole("option", { name: /svc-a-budget/ }));

      await submit();

      await waitFor(() => {
        expect(vi.mocked(keyCreateServiceAccountCall)).toHaveBeenCalled();
      });
      const payload = vi.mocked(keyCreateServiceAccountCall).mock.calls[0][1] as Record<string, unknown>;
      expect(payload).toHaveProperty("end_user_budget_id", "svc-a-budget");
    });

    it("offers the default customer budget only to admins creating a service account", async () => {
      await openModal();
      await openSection(/Optional Settings/i);
      await screen.findByLabelText(/Max Budget/);
      expect(screen.queryByRole("combobox", { name: "Default Customer Budget" })).not.toBeInTheDocument();

      await userEvent.click(screen.getByRole("radio", { name: "Service Account" }));
      expect(await screen.findByRole("combobox", { name: "Default Customer Budget" })).toBeInTheDocument();
    });

    it("hides the default customer budget from a non-admin creating a service account", async () => {
      state.authorized = { ...state.authorized, userRole: "Internal User" };
      await openModal();
      await userEvent.click(screen.getByRole("radio", { name: "Service Account" }));
      await openSection(/Optional Settings/i);

      await screen.findByLabelText(/Max Budget/);
      expect(screen.queryByRole("combobox", { name: "Default Customer Budget" })).not.toBeInTheDocument();
    });
  });

  describe("required field validation", () => {
    it("blocks the submit and marks the alias invalid when it is blank", async () => {
      await openModal();
      await submit();

      await waitFor(() => {
        expect(screen.getByLabelText(/Key Name/)).toHaveAttribute("aria-invalid", "true");
      });
      expect(vi.mocked(keyCreateCall)).not.toHaveBeenCalled();
    });

    it("suppresses the required message behind the always-visible help text", async () => {
      await openModal();
      await submit();

      await waitFor(() => {
        expect(screen.getByLabelText(/Key Name/)).toHaveAttribute("aria-invalid", "true");
      });
      expect(screen.queryByText("Please input a key name")).not.toBeInTheDocument();
      expect(screen.getByText("required")).toBeInTheDocument();
    });

    it("blocks a service account submit until a team is chosen, then lets it through", async () => {
      state.teams = [{ team_id: "team-1", team_alias: "Team One", models: [] }];
      await openModal({ teams: state.teams as unknown as Team[] });
      await userEvent.click(screen.getByRole("radio", { name: "Service Account" }));
      await userEvent.type(await screen.findByLabelText(/Service Account ID/), "svc-account-1");
      await submit();

      await waitFor(() => {
        expect(vi.mocked(keyCreateServiceAccountCall)).not.toHaveBeenCalled();
      });

      await userEvent.click(await screen.findByLabelText("Team"));
      await userEvent.click(await screen.findByRole("option", { name: /Team One/ }));
      await submit();

      await waitFor(() => {
        expect(vi.mocked(keyCreateServiceAccountCall)).toHaveBeenCalledTimes(1);
      });
    });

    it("blocks the submit when the budget exceeds the team ceiling", async () => {
      await openModal({ team: { team_id: "team-1", max_budget: 10 } as unknown as Team });
      await nameTheKey();
      await openSection(/Optional Settings/i);
      await userEvent.type(await screen.findByLabelText(/Max Budget \(USD\)/), "50");
      await submit();

      await waitFor(() => {
        expect(screen.getByLabelText(/Max Budget \(USD\)/)).toHaveAttribute("aria-invalid", "true");
      });
      expect(vi.mocked(keyCreateCall)).not.toHaveBeenCalled();
    });
  });

  describe("deep link prefill", () => {
    it("prefills a team using the requested service-account owner permission", async () => {
      state.authorized = { ...state.authorized, userRole: "Internal User" };
      state.teams = [
        {
          team_id: "service-team",
          team_alias: "Service Team",
          models: [],
          members_with_roles: [{ user_id: state.authorized.userId, role: "user" }],
          team_member_permissions: ["/key/service-account/generate"],
        },
      ];
      renderCreateKey({
        teams: state.teams as Team[],
        autoOpenCreate: true,
        prefillData: { owned_by: "service_account", team_id: "service-team" },
      });

      expect(await screen.findByLabelText("Team")).toHaveValue("Service Team");
      fireEvent.change(await screen.findByLabelText(/Service Account ID/), { target: { value: "svc-prefill" } });
      await submit();

      await waitFor(() => expect(vi.mocked(keyCreateServiceAccountCall)).toHaveBeenCalled());
      expect(vi.mocked(keyCreateServiceAccountCall).mock.calls[0][1]).toMatchObject({ team_id: "service-team" });
    });

    it.each(["initial team", "deep link"])("ignores an ineligible team supplied through %s", async (source) => {
      state.authorized = { ...state.authorized, userRole: "Internal User" };
      const blockedTeam = {
        team_id: "team-blocked",
        team_alias: "Keys Blocked",
        models: [],
        members_with_roles: [{ user_id: state.authorized.userId, user_email: null, role: "user" }],
        team_member_permissions: [],
      };
      state.teams = [blockedTeam];
      renderCreateKey({
        team: source === "initial team" ? (blockedTeam as Team) : null,
        teams: [blockedTeam as Team],
        autoOpenCreate: true,
        prefillData: {
          key_alias: "without-blocked-team",
          ...(source === "deep link" ? { team_id: blockedTeam.team_id } : {}),
        },
      });

      expect(await screen.findByLabelText("Team")).toHaveValue("");
      await submit();

      expect((await createdPayload()).team_id).toBeNull();
    });

    it("prefills the key alias", async () => {
      renderCreateKey({ autoOpenCreate: true, prefillData: { key_alias: "prefilled-key" } });

      expect(await screen.findByLabelText(/Key Name/)).toHaveValue("prefilled-key");
    });

    it("prefills models once the available model list arrives", async () => {
      renderCreateKey({ autoOpenCreate: true, prefillData: { models: ["gpt-4"] } });

      expect(await screen.findByLabelText("gpt-4", {}, { timeout: 5000 })).toBeInTheDocument();
    });

    it("ignores a team the user has no access to", async () => {
      renderCreateKey({
        teams: [{ team_id: "team-1", models: [] } as unknown as Team],
        autoOpenCreate: true,
        prefillData: { team_id: "team-404", key_alias: "example-key" },
      });

      await userEvent.type(await screen.findByLabelText(/Key Name/), "-suffix");
      await submit();

      const payload = await createdPayload();
      expect(payload.team_id).toBeNull();
      expect(payload.key_alias).toBe("example-key-suffix");
    });

    it("falls back to you when another_user is requested by a non-admin", async () => {
      state.authorized = { ...state.authorized, userRole: "Internal User" };
      renderCreateKey({ autoOpenCreate: true, prefillData: { owned_by: "another_user", key_alias: "example-key" } });

      expect(await screen.findByRole("radio", { name: "You" })).toBeChecked();
    });

    it("applies another_user for an admin", async () => {
      renderCreateKey({ autoOpenCreate: true, prefillData: { owned_by: "another_user" } });

      expect(await screen.findByRole("radio", { name: "Another User" })).toBeChecked();
    });

    it("prefills the key type", async () => {
      renderCreateKey({ autoOpenCreate: true, prefillData: { key_type: "management" } });

      await screen.findByLabelText(/Key Name/);
      await userEvent.type(await screen.findByLabelText(/Key Name/), "prefilled-type");
      await submit();

      expect((await createdPayload()).key_type).toBe("management");
    });

    it("keeps a management key type prefill for a non proxy admin so the key is not made as AI APIs", async () => {
      state.authorized = { ...state.authorized, userRole: "Internal User" };
      renderCreateKey({ autoOpenCreate: true, prefillData: { key_type: "management" } });

      expect(await screen.findByLabelText("Key Type")).toHaveTextContent("Management");
      fireEvent.change(await screen.findByLabelText(/Key Name/), { target: { value: "linked-management" } });
      await submit();

      expect((await createdPayload()).key_type).toBe("management");
    });
  });

  describe("models dropdown team gating", () => {
    it("offers all-proxy-models but not all-team-models when no team is selected", async () => {
      await openModal();
      await userEvent.click(await screen.findByLabelText("Models"));

      expect(await screen.findByRole("option", { name: "All Proxy Models" })).toBeInTheDocument();
      expect(screen.queryByRole("option", { name: "All Team Models" })).not.toBeInTheDocument();
    });

    it("offers all-team-models but hides all-proxy-models once a team is selected", async () => {
      state.teams = [{ team_id: "team-1", team_alias: "Team One", models: ["team-model-1"] }];
      await openModal({ teams: state.teams as unknown as Team[] });

      await userEvent.click(await screen.findByLabelText("Team"));
      await userEvent.click(await screen.findByRole("option", { name: /Team One/ }));

      await userEvent.click(await screen.findByLabelText("Models"));

      expect(await screen.findByRole("option", { name: "All Team Models" })).toBeInTheDocument();
      expect(screen.queryByRole("option", { name: "All Proxy Models" })).not.toBeInTheDocument();
    });
  });

  describe("organization dropdown", () => {
    it("is editable for an admin", async () => {
      state.organizations = [{ organization_id: "org-1", organization_alias: "Engineering" }];
      await openModal();

      expect(await screen.findByLabelText("Organization")).not.toHaveAttribute("data-disabled");
    });

    it("is read-only for a non-admin", async () => {
      state.authorized = { ...state.authorized, userRole: "Internal User" };
      state.organizations = [{ organization_id: "org-1", organization_alias: "Engineering" }];
      await openModal();

      expect(await screen.findByLabelText("Organization")).toHaveAttribute("data-disabled", "");
    });

    it("routes a chosen organization into organization_id", async () => {
      state.organizations = [{ organization_id: "org-1", organization_alias: "Engineering" }];
      await openModal();
      await nameTheKey();

      await userEvent.click(await screen.findByLabelText("Organization"));
      await userEvent.click(await screen.findByRole("option", { name: /Engineering/ }));
      await submit();

      expect((await createdPayload()).organization_id).toBe("org-1");
    });

    it("discards the old project and team when the organization changes", async () => {
      state.organizations = [
        { organization_id: "scope-silver", organization_alias: "Silver" },
        { organization_id: "scope-copper", organization_alias: "Copper" },
      ];
      state.teams = [{ team_id: "group-maple", team_alias: "Maple", organization_id: "scope-silver", models: [] }];
      state.projects = [{ project_id: "project-orbit", project_alias: "Orbit", team_id: "group-maple", models: [] }];
      await openModal({ teams: state.teams as Team[] });
      await nameTheKey();
      await userEvent.click(await screen.findByLabelText("Organization"));
      await userEvent.click(await screen.findByRole("option", { name: /Silver/ }));
      await userEvent.click(await screen.findByLabelText("Project"));
      await userEvent.click(await screen.findByRole("option", { name: /Orbit/ }));
      await waitFor(() => expect(screen.getByLabelText("Team")).toHaveValue("Maple"));
      expect(screen.getByLabelText("Team")).toBeDisabled();

      await userEvent.click(screen.getByLabelText("Organization"));
      await userEvent.click(await screen.findByRole("option", { name: /Copper/ }));
      expect(screen.getByLabelText("Project")).toHaveValue("");
      expect(screen.getByLabelText("Team")).toHaveValue("");
      expect(screen.getByLabelText("Team")).toBeEnabled();
      await submit();

      const payload = JSON.parse(JSON.stringify(await createdPayload()));
      expect(payload.organization_id).toBe("scope-copper");
      expect(payload.team_id).toBeNull();
      expect(payload).not.toHaveProperty("project_id");
    });

    it("drops organization_id when the chosen organization is cleared again", async () => {
      state.organizations = [{ organization_id: "org-1", organization_alias: "Engineering" }];
      await openModal();
      await nameTheKey();

      await userEvent.click(await screen.findByLabelText("Organization"));
      await userEvent.click(await screen.findByRole("option", { name: /Engineering/ }));
      await userEvent.click(await screen.findByRole("button", { name: "Clear" }));
      await submit();

      expect((await createdPayload()).organization_id).toBeUndefined();
    });
  });

  describe("policy and prompt fields", () => {
    it("loads and offers both selectors for a role that can see them", async () => {
      await openModal();
      await openSection(/Optional Settings/i);

      expect(await screen.findByLabelText("Policies")).toBeInTheDocument();
      expect(await screen.findByLabelText("Prompts")).toBeInTheDocument();
    });

    it("omits both selectors for a role that cannot see them", async () => {
      state.can = { viewPolicies: false, viewPrompts: false };
      await openModal();
      await openSection(/Optional Settings/i);

      await screen.findByLabelText("Guardrails");
      expect(screen.queryByLabelText("Policies")).not.toBeInTheDocument();
      expect(screen.queryByLabelText("Prompts")).not.toBeInTheDocument();
    });
  });

  describe("tags dropdown", () => {
    it("offers the tags returned by the tags hook", async () => {
      state.tags = { production: { name: "production" }, staging: { name: "staging" } };
      await openModal();
      await openSection(/Optional Settings/i);

      await userEvent.click(await screen.findByLabelText("Tags"));

      expect(await screen.findByTitle("production")).toBeInTheDocument();
      expect(await screen.findByTitle("staging")).toBeInTheDocument();
    });
  });

  describe("user search debounce", () => {
    it("fires exactly one search carrying the last typed value", async () => {
      const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
      vi.useFakeTimers({ shouldAdvanceTime: true });
      try {
        renderCreateKey({ autoOpenCreate: true, prefillData: { owned_by: "another_user" } });
        const search = await userSearchInput();

        await user.type(search, "ali");
        expect(vi.mocked(userFilterUICall)).not.toHaveBeenCalled();

        await user.type(search, "ce");
        await vi.advanceTimersByTimeAsync(400);

        expect(vi.mocked(userFilterUICall)).toHaveBeenCalledTimes(1);
        const params = vi.mocked(userFilterUICall).mock.calls[0][1] as URLSearchParams;
        expect(params.get("search")).toBe("alice");
      } finally {
        vi.useRealTimers();
      }
    });

    it("keeps the current search's users when an abandoned search answers last", async () => {
      const answers = new Map<string, (users: { user_id: string; user_email: string | null }[]) => void>();
      vi.mocked(userFilterUICall).mockImplementation(
        (_accessToken, params) =>
          new Promise((resolve) => {
            answers.set(params.get("search") ?? "", resolve);
          }) as never,
      );

      const user = userEvent.setup();
      renderCreateKey({ autoOpenCreate: true, prefillData: { owned_by: "another_user" } });
      const search = await userSearchInput();

      await user.type(search, "ali");
      await waitFor(() => expect(answers.has("ali")).toBe(true), { timeout: 3000 });

      await user.type(search, "ce.smith@example.com");
      await waitFor(() => expect(answers.has("alice.smith@example.com")).toBe(true), { timeout: 3000 });

      await act(async () => {
        answers.get("alice.smith@example.com")?.([{ user_id: "u-smith", user_email: "alice.smith@example.com" }]);
      });
      await screen.findByRole("option", { name: "alice.smith@example.com (u-smith)" });

      await act(async () => {
        answers.get("ali")?.([{ user_id: "u-jones", user_email: "alice.jones@example.com" }]);
      });

      expect(screen.queryByRole("option", { name: "alice.jones@example.com (u-jones)" })).not.toBeInTheDocument();
      expect(screen.getByRole("option", { name: "alice.smith@example.com (u-smith)" })).toBeInTheDocument();
    });

    it("labels a user with no email by their user id", async () => {
      const answers = new Map<string, (users: { user_id: string; user_email: string | null }[]) => void>();
      vi.mocked(userFilterUICall).mockImplementation(
        (_accessToken, params) =>
          new Promise((resolve) => {
            answers.set(params.get("search") ?? "", resolve);
          }) as never,
      );

      const user = userEvent.setup();
      renderCreateKey({ autoOpenCreate: true, prefillData: { owned_by: "another_user" } });
      const search = await userSearchInput();

      await user.type(search, "svc");
      await waitFor(() => expect(answers.has("svc")).toBe(true), { timeout: 3000 });

      await act(async () => {
        answers.get("svc")?.([{ user_id: "svc-bot", user_email: null }]);
      });

      expect(await screen.findByRole("option", { name: "svc-bot" })).toBeInTheDocument();
      expect(screen.queryByRole("option", { name: /null/ })).not.toBeInTheDocument();
    });

    it("stops searching once the box is cleared and the abandoned search answers", async () => {
      const answers = new Map<string, (users: { user_id: string; user_email: string | null }[]) => void>();
      vi.mocked(userFilterUICall).mockImplementation(
        (_accessToken, params) =>
          new Promise((resolve) => {
            answers.set(params.get("search") ?? "", resolve);
          }) as never,
      );

      const user = userEvent.setup();
      renderCreateKey({ autoOpenCreate: true, prefillData: { owned_by: "another_user" } });
      const search = await userSearchInput();

      await user.type(search, "ali");
      await waitFor(() => expect(answers.has("ali")).toBe(true), { timeout: 3000 });
      await screen.findByText("Searching...");

      await user.clear(search);
      await screen.findByText("No users found");

      await act(async () => {
        answers.get("ali")?.([{ user_id: "u-jones", user_email: "alice.jones@example.com" }]);
      });

      expect(screen.queryByRole("option", { name: "alice.jones@example.com (u-jones)" })).not.toBeInTheDocument();
      expect(screen.getByText("No users found")).toBeInTheDocument();
    });

    it("keeps searching while a newer search is still in flight", async () => {
      const answers = new Map<string, (users: { user_id: string; user_email: string | null }[]) => void>();
      vi.mocked(userFilterUICall).mockImplementation(
        (_accessToken, params) =>
          new Promise((resolve) => {
            answers.set(params.get("search") ?? "", resolve);
          }) as never,
      );

      const user = userEvent.setup();
      renderCreateKey({ autoOpenCreate: true, prefillData: { owned_by: "another_user" } });
      const search = await userSearchInput();

      await user.type(search, "ali");
      await waitFor(() => expect(answers.has("ali")).toBe(true), { timeout: 3000 });

      await user.type(search, "ce.smith@example.com");
      await waitFor(() => expect(answers.has("alice.smith@example.com")).toBe(true), { timeout: 3000 });

      await act(async () => {
        answers.get("ali")?.([]);
      });

      expect(screen.getByText("Searching...")).toBeInTheDocument();
      expect(screen.queryByText("No users found")).not.toBeInTheDocument();

      await act(async () => {
        answers.get("alice.smith@example.com")?.([{ user_id: "u-smith", user_email: "alice.smith@example.com" }]);
      });
      await screen.findByRole("option", { name: "alice.smith@example.com (u-smith)" });
    });

    it("only warns about a failed search when it is the one the box is waiting on", async () => {
      const answers = new Map<
        string,
        { resolve: (users: { user_id: string; user_email: string | null }[]) => void; reject: (error: Error) => void }
      >();
      vi.mocked(userFilterUICall).mockImplementation(
        (_accessToken, params) =>
          new Promise((resolve, reject) => {
            answers.set(params.get("search") ?? "", { resolve, reject });
          }) as never,
      );

      const user = userEvent.setup();
      renderCreateKey({ autoOpenCreate: true, prefillData: { owned_by: "another_user" } });
      const search = await userSearchInput();

      await user.type(search, "ali");
      await waitFor(() => expect(answers.has("ali")).toBe(true), { timeout: 3000 });

      await user.type(search, "ce.smith@example.com");
      await waitFor(() => expect(answers.has("alice.smith@example.com")).toBe(true), { timeout: 3000 });

      await act(async () => {
        answers
          .get("alice.smith@example.com")
          ?.resolve([{ user_id: "u-smith", user_email: "alice.smith@example.com" }]);
      });
      await screen.findByRole("option", { name: "alice.smith@example.com (u-smith)" });

      await act(async () => {
        answers.get("ali")?.reject(new Error("search failed"));
      });

      expect(toast.fromError).not.toHaveBeenCalled();
      expect(screen.getByRole("option", { name: "alice.smith@example.com (u-smith)" })).toBeInTheDocument();

      await user.type(search, "x");
      await waitFor(() => expect(answers.has("alice.smith@example.comx")).toBe(true), { timeout: 3000 });

      await act(async () => {
        answers.get("alice.smith@example.comx")?.reject(new Error("search failed"));
      });

      expect(toast.fromError).toHaveBeenCalledTimes(1);
    });
  });

  describe("user picker selection", () => {
    it("keeps the picked user in the box instead of searching for its own label", async () => {
      const directory = [
        { user_id: "u-77", user_email: "alice@example.com" },
        { user_id: "u-88", user_email: "bob@example.com" },
      ];
      vi.mocked(userFilterUICall).mockImplementation(
        (_accessToken, params) =>
          Promise.resolve(directory.filter((entry) => entry.user_email.includes(params.get("search") ?? ""))) as never,
      );

      const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
      vi.useFakeTimers({ shouldAdvanceTime: true });
      try {
        renderCreateKey({
          autoOpenCreate: true,
          prefillData: { owned_by: "another_user", key_alias: "contract-key" },
        });
        const search = await userSearchInput();

        await user.type(search, "alice");
        await user.click(await screen.findByRole("option", { name: "alice@example.com (u-77)" }));
        await act(async () => {
          await vi.advanceTimersByTimeAsync(1000);
        });

        expect(search).toHaveValue("alice@example.com (u-77)");
        expect(vi.mocked(userFilterUICall)).toHaveBeenCalledTimes(1);
      } finally {
        vi.useRealTimers();
      }

      await submit();
      expect((await createdPayload()).user_id).toBe("u-77");
    });
  });

  describe("created key display", () => {
    it("surfaces the generated key after a successful create", async () => {
      await openModal();
      await nameTheKey();
      await submit();
      await createdPayload();

      expect(await screen.findByText("Save your Key")).toBeInTheDocument();
    });

    it("rejects a duplicate alias within the same team without calling the API", async () => {
      await openModal({ data: [{ team_id: null, key_alias: "contract-key" }] });
      await nameTheKey();
      await submit();

      await waitFor(() => {
        expect(screen.getByRole("button", { name: /^create key$/i })).toBeInTheDocument();
      });
      expect(vi.mocked(keyCreateCall)).not.toHaveBeenCalled();
    });
  });

  describe("dialog accessible names", () => {
    it("names the create form dialog", async () => {
      await openModal();

      expect(screen.getByRole("dialog", { name: "Create New Key" })).toBeInTheDocument();
    });

    it("names the created key dialog", async () => {
      await openModal();
      await nameTheKey();
      await submit();
      await createdPayload();

      expect(await screen.findByRole("dialog", { name: "Save your Key" })).toBeInTheDocument();
    });
  });

  describe("key type gating", () => {
    it("labels the llm_api option AI APIs", async () => {
      await openModal();
      await userEvent.click(await screen.findByLabelText("Key Type"));

      expect(
        await screen.findByText("Can call only AI API routes (chat/completions, embeddings, etc.)"),
      ).toBeInTheDocument();
      expect(screen.queryByText("LLM API")).not.toBeInTheDocument();
    });

    it("clears and disables models when a management key type is chosen", async () => {
      await openModal();
      await nameTheKey();

      await userEvent.click(await screen.findByLabelText("Key Type"));
      await userEvent.click(await screen.findByRole("option", { name: /^Management/ }));
      await submit();

      const payload = await createdPayload();
      expect(payload.key_type).toBe("management");
      expect(payload.models).toStrictEqual([]);
    });

    it("offers Management to a user promoted to proxy admin while the page was open", async () => {
      state.authorized = { ...state.authorized, userRole: "Internal User" };
      state.roleOnServer = "Admin";
      await openModal();
      await nameTheKey();

      await userEvent.click(await screen.findByLabelText("Key Type"));
      await userEvent.click(await screen.findByRole("option", { name: /^Management/ }));
      await submit();

      expect((await createdPayload()).key_type).toBe("management");
    });

    it("disables the Management key type for a non proxy admin", async () => {
      state.authorized = { ...state.authorized, userRole: "Internal User" };
      await openModal();
      await userEvent.click(await screen.findByLabelText("Key Type"));

      expect(await screen.findByRole("option", { name: /^Management/ })).toHaveAttribute("aria-disabled", "true");
      expect(screen.getByRole("option", { name: /^AI APIs/ })).not.toHaveAttribute("aria-disabled", "true");
    });
  });

  describe("mount-gate liveness", () => {
    it("keeps the MCP tool permissions key out of the payload even with its section open", async () => {
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      await openSection(SECTIONS.mcp);
      await submit();

      const payload = await createdPayload();
      expect(payload).not.toHaveProperty("mcp_tool_permissions");
      expect(payload).toHaveProperty("allowed_mcp_servers_and_groups");
    });

    it("registers no Optional Settings field while a team choice is still required", async () => {
      vi.mocked(modelAvailableCall).mockResolvedValue({ data: [{ id: "no-default-models" }] });
      renderCreateKey();
      await userEvent.click(screen.getByTestId("create-key-button"));

      expect(await screen.findByText(/Please select a team to continue/)).toBeInTheDocument();
      expect(screen.queryByLabelText(/Key Name/)).not.toBeInTheDocument();
      expect(screen.queryByRole("button", { name: /Optional Settings/i })).not.toBeInTheDocument();
    });
  });

  describe("writers outside the submit path", () => {
    it("shows an SSO owner's alias without changing the submitted user ID", async () => {
      const userId = "abc301ea-49c0-47c9-aee2-53b86a550582";
      vi.mocked(userFilterUICall).mockResolvedValue([
        { user_id: userId, user_email: null, user_alias: "Acme Developer" },
      ]);

      await openModal();
      await userEvent.click(screen.getByRole("radio", { name: "Another User" }));
      await nameTheKey();

      await userEvent.type(await userSearchInput(), userId.slice(0, 8));
      await userEvent.click(await screen.findByRole("option", { name: `Acme Developer (${userId})` }));
      await submit();

      expect((await createdPayload()).user_id).toBe(userId);
    });

    it("lets the selected user win over the search text typed into the same field", async () => {
      vi.mocked(userFilterUICall).mockResolvedValue([
        { user_id: "u-77", user_email: "alice@example.com" },
      ] as unknown as Awaited<ReturnType<typeof userFilterUICall>>);

      await openModal();
      await userEvent.click(screen.getByRole("radio", { name: "Another User" }));
      await nameTheKey();

      await userEvent.type(await userSearchInput(), "alice");
      await userEvent.click(await screen.findByRole("option", { name: "alice@example.com (u-77)" }));
      await submit();

      expect((await createdPayload()).user_id).toBe("u-77");
    });

    it("surfaces the required message on a field that carries no help text", async () => {
      await openModal();
      await userEvent.click(screen.getByRole("radio", { name: "Another User" }));
      await nameTheKey();
      await submit();

      expect(
        await screen.findByText("Please input the user ID of the user you are assigning the key to"),
      ).toBeInTheDocument();
      expect(vi.mocked(keyCreateCall)).not.toHaveBeenCalled();
    });
  });

  describe("validation follows the mounted set", () => {
    it("submits an over-ceiling budget typed into a section the user closed again, omitting the key", async () => {
      await openModal({ team: { team_id: "team-1", max_budget: 10 } as unknown as Team });
      await nameTheKey();
      await openSection(/Optional Settings/i);
      await userEvent.type(await screen.findByLabelText(/Max Budget \(USD\)/), "50");
      await openSection(/Optional Settings/i);
      await submit();

      const payload = await createdPayload();
      expect(payload).not.toHaveProperty("max_budget");
      expect(payload.key_alias).toBe("contract-key");
    });
  });

  describe("submit gestures", () => {
    it("creates the key when Enter is pressed inside a text field", async () => {
      await openModal();
      await userEvent.type(await screen.findByLabelText(/Key Name/), "enter-key{Enter}");

      expect((await createdPayload()).key_alias).toBe("enter-key");
    });
  });

  describe("switch coercion", () => {
    it("sends enable_prompt_caching as a boolean once the switch is on", async () => {
      await openModal();
      await nameTheKey();
      await openSection(/Optional Settings/i);
      await userEvent.click(await screen.findByRole("switch", { name: /Enable Prompt Caching/ }));
      await submit();

      expect((await createdPayload()).enable_prompt_caching).toBe(true);
    });
  });
});
