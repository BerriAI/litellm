import React from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, screen, waitFor } from "@testing-library/react";
import { chooseSelectOption, jsonResponse, renderWithProviders as render } from "../../../../../tests/test-utils";
import { ApiError } from "@/lib/http/client";
import { toast } from "@/lib/toast";
import type { Team } from "@/components/key_team_helpers/key_list";
import userEvent, { PointerEventsCheckLevel } from "@testing-library/user-event";
import { describe, it, expect, vi, afterEach, beforeEach } from "vitest";
import AgentInfoView from "./agent_info";
import * as networking from "@/components/networking";
import type { AgentCreateInfo } from "@/components/networking";

vi.mock("@/components/networking", () => ({
  apiClient: { get: vi.fn() },
  getGlobalLitellmHeaderName: () => "Authorization",
  getGuardrailsList: vi.fn(async () => ({ guardrails: [] })),
  getAgentInfo: vi.fn(),
  patchAgentCall: vi.fn(),
  proposeAgentChangeCall: vi.fn(),
  getAgentCreateMetadata: vi.fn(),
  getProxyBaseUrl: vi.fn(() => ""),
  getUiConfig: vi.fn(async () => ({})),
  fetchMCPServers: vi.fn(async () => []),
  fetchMCPAccessGroups: vi.fn(async () => []),
  fetchMCPToolsets: vi.fn(async () => []),
  listMCPTools: vi.fn(async () => ({ tools: [] })),
}));

const A2A_AGENT = {
  agent_id: "agent-1",
  agent_name: "my-agent",
  agent_card_params: {
    protocolVersion: "1.0",
    name: "My Agent",
    description: "does things",
    url: "http://localhost:9999/",
    version: "2.3.4",
    defaultInputModes: ["text"],
    defaultOutputModes: ["text"],
    capabilities: { streaming: true, pushNotifications: true },
    skills: [{ id: "chat", name: "Chat", description: "chat skill", tags: ["a"], examples: ["ex1"] }],
    iconUrl: "https://example.com/icon.png",
    documentationUrl: "https://example.com/docs",
  },
  litellm_params: { model: "gpt-4o", make_public: true, cost_per_query: 0.5 },
  tpm_limit: 111,
  rpm_limit: 222,
  session_tpm_limit: 333,
  session_rpm_limit: 444,
  static_headers: { Authorization: "Bearer x" },
  extra_headers: ["x-api-key"],
};

const LANGGRAPH_AGENT = {
  agent_id: "agent-2",
  agent_name: "lg-agent",
  agent_card_params: { name: "LG", description: "graph agent", url: "", version: "1.0.0", skills: [] },
  litellm_params: {
    custom_llm_provider: "langgraph",
    model: "langgraph/asst_1",
    api_base: "https://lg.example.com",
    cost_per_query: 0.25,
  },
};

const langgraphInfo: AgentCreateInfo = {
  agent_type: "langgraph",
  agent_type_display_name: "LangGraph",
  description: "LangGraph platform",
  logo_url: "/l.png",
  use_a2a_form_fields: false,
  litellm_params_template: { custom_llm_provider: "langgraph" },
  model_template: "langgraph/{assistant_id}",
  credential_fields: [
    { key: "api_base", label: "API Base", field_type: "text", required: true },
    {
      key: "assistant_id",
      label: "Assistant ID",
      field_type: "text",
      required: false,
      include_in_litellm_params: false,
    },
  ],
};

const FULL_RUNTIME_ARN = "arn:aws:bedrock-agentcore:eu-central-1:123456789012:runtime/hosted_agent_4vm3i-BaTdfOELAs";

const BEDROCK_AGENTCORE_AGENT = {
  agent_id: "agent-3",
  agent_name: "bedrock-agent",
  agent_card_params: { name: "bedrock-agent", description: "agentcore agent", url: "", version: "1.0.0", skills: [] },
  litellm_params: {
    custom_llm_provider: "bedrock",
    model: `bedrock/agentcore/${FULL_RUNTIME_ARN}`,
  },
};

const bedrockAgentcoreInfo: AgentCreateInfo = {
  agent_type: "bedrock_agentcore",
  agent_type_display_name: "Bedrock AgentCore",
  description: "Bedrock AgentCore runtimes",
  logo_url: "/b.png",
  use_a2a_form_fields: false,
  litellm_params_template: { custom_llm_provider: "bedrock" },
  model_template: "bedrock/agentcore/{agent_runtime_arn}",
  credential_fields: [
    {
      key: "agent_runtime_arn",
      label: "Agent Runtime ARN",
      field_type: "text",
      required: true,
      include_in_litellm_params: false,
      validation_pattern: "^arn:aws[a-zA-Z0-9-]*:bedrock-agentcore:[a-z0-9-]+:[0-9]{12}:runtime/.+$",
      validation_message:
        'Enter the complete Bedrock AgentCore runtime ARN, including the runtime ID after "runtime/".',
    },
  ],
};

const setup = () => userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });

const renderView = () => {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={queryClient}>
      <AgentInfoView agentId="agent-1" onClose={vi.fn()} accessToken="tok" isAdmin={true} />
    </QueryClientProvider>,
  );
};

const openEditor = async (user: ReturnType<typeof setup>) => {
  await user.click(await screen.findByRole("tab", { name: "Settings" }));
  await user.click(await screen.findByRole("button", { name: "Edit Settings" }));
  await screen.findByLabelText("Agent Name");
};

const patchedPayload = () => vi.mocked(networking.patchAgentCall).mock.calls[0][2] as Record<string, unknown>;

const save = async (user: ReturnType<typeof setup>) => {
  await user.click(screen.getByRole("button", { name: "Save Changes" }));
  await waitFor(() => expect(networking.patchAgentCall).toHaveBeenCalledTimes(1));
};

describe("AgentInfoView update payload", () => {
  afterEach(() => vi.unstubAllGlobals());

  beforeEach(() => {
    vi.stubGlobal("fetch", async (input: RequestInfo | URL) => {
      const url = new URL(input instanceof Request ? input.url : input.toString(), window.location.origin);
      if (url.pathname.endsWith("/v2/team/list")) return jsonResponse({ teams: [], total_pages: 1 });
      if (url.pathname.endsWith("/key/list")) return jsonResponse({ keys: [], total_pages: 1 });
      return jsonResponse([]);
    });
    vi.mocked(networking.getAgentCreateMetadata).mockReset().mockResolvedValue([langgraphInfo]);
    vi.mocked(networking.getAgentInfo)
      .mockReset()
      .mockResolvedValue(A2A_AGENT as never);
    vi.mocked(networking.patchAgentCall)
      .mockReset()
      .mockResolvedValue({} as never);
  });

  it("keeps an Okta binding when the agent is renamed", async () => {
    const user = setup();
    const issuer = "https://example.okta.com/oauth2/aus1agents";
    const identity = { provider: "okta", issuer, client_id: "0oa1AgentClient", required_scopes: ["agents:invoke"] };
    vi.mocked(networking.getAgentInfo).mockResolvedValue({
      ...A2A_AGENT,
      identity: { ...identity, agent_id: "agent-1", tenant_id: issuer, revision: "rev", active: true },
      identity_managed: true,
      execution_mode: "autonomous",
      enabled: true,
    } as never);
    vi.mocked(networking.apiClient.get).mockImplementation(async (path) =>
      path.includes("/identity/providers") ? [issuer] : { last_authenticated_at: null },
    );
    renderView();
    expect(await screen.findByRole("heading", { name: "Agent Identity: Okta" })).toBeInTheDocument();
    await openEditor(user);
    expect(screen.getByRole("combobox", { name: "Identity Provider" })).toHaveTextContent("Okta");
    expect(screen.getByLabelText("Client ID")).toHaveValue("0oa1AgentClient");
    await waitFor(() =>
      expect(networking.apiClient.get).toHaveBeenCalledWith("/v1/agents/identity/providers/okta", {
        accessToken: "tok",
      }),
    );
    fireEvent.change(screen.getByLabelText("Agent Name"), { target: { value: "Renamed agent" } });
    await save(user);
    expect(patchedPayload().identity).toEqual(identity);
    expect(patchedPayload().execution_mode).toBe("autonomous");
  });

  it("unbinds an Okta agent when the admin picks no identity provider", async () => {
    const user = setup();
    const issuer = "https://example.okta.com/oauth2/aus1agents";
    const identity = { provider: "okta", issuer, client_id: "0oa1AgentClient", required_scopes: ["agents:invoke"] };
    vi.mocked(networking.getAgentInfo).mockResolvedValue({
      ...A2A_AGENT,
      identity: { ...identity, agent_id: "agent-1", tenant_id: issuer, revision: "rev", active: true },
      identity_managed: true,
      execution_mode: "autonomous",
      enabled: true,
    } as never);
    vi.mocked(networking.apiClient.get).mockImplementation(async (path) =>
      path.includes("/identity/providers") ? [issuer] : { last_authenticated_at: null },
    );
    renderView();
    expect(await screen.findByRole("heading", { name: "Agent Identity: Okta" })).toBeInTheDocument();
    await openEditor(user);
    await user.click(screen.getByRole("combobox", { name: "Identity Provider" }));
    await user.click(await screen.findByRole("option", { name: "No explicit identity binding" }));
    await save(user);
    expect(patchedPayload().identity).toBeNull();
  });

  it("blocks an edit that switches an org issuer to autonomous-only execution", async () => {
    const user = setup();
    const issuer = "https://example.okta.com";
    const identity = { provider: "okta", issuer, client_id: "0oa1AgentClient", required_scopes: [] };
    vi.mocked(networking.getAgentInfo).mockResolvedValue({
      ...A2A_AGENT,
      identity: { ...identity, agent_id: "agent-1", tenant_id: issuer, revision: "rev", active: true },
      identity_managed: true,
      execution_mode: "delegated",
      enabled: true,
    } as never);
    vi.mocked(networking.apiClient.get).mockImplementation(async (path) =>
      path.includes("/identity/providers") ? [issuer] : { last_authenticated_at: null },
    );
    renderView();
    await openEditor(user);
    await user.click(screen.getByLabelText("Execution Mode"));
    await user.click(await screen.findByRole("option", { name: "Autonomous" }));
    await user.click(screen.getByRole("button", { name: "Save Changes" }));
    expect(await screen.findByText("Choose a custom authorization server for autonomous execution.")).toBeVisible();
    expect(networking.patchAgentCall).not.toHaveBeenCalled();
  });

  it.each([
    { card: "complete", editCard: false },
    { card: "empty", editCard: false },
    { card: "empty", editCard: true },
  ])("preserves identity and runtime intent with a $card card (card edits: $editCard)", async ({ card, editCard }) => {
    const user = setup();
    const identity = {
      provider: "microsoft_entra",
      tenant_id: "11111111-1111-4111-8111-111111111111",
      client_id: "22222222-2222-4222-8222-222222222222",
      service_principal_id: "33333333-3333-4333-8333-333333333333",
    };
    const params = { ...A2A_AGENT.litellm_params, require_trace_id_on_calls_by_agent: true };
    vi.mocked(networking.getAgentInfo).mockResolvedValue({
      ...A2A_AGENT,
      agent_card_params: card === "empty" ? {} : A2A_AGENT.agent_card_params,
      litellm_params: params,
      identity: { ...identity, agent_id: "agent-1", issuer: "https://issuer.example", revision: "rev", active: true },
      identity_managed: true,
      execution_mode: "autonomous",
      enabled: true,
      access_group_ids: ["ag-entra"],
    } as never);
    vi.mocked(networking.apiClient.get).mockImplementation(async (path) =>
      path.includes("/identity/providers")
        ? [`https://login.microsoftonline.com/${identity.tenant_id}/v2.0`]
        : { last_authenticated_at: null },
    );
    renderView();
    expect(await screen.findByText("Configured, awaiting an authenticated request")).toBeInTheDocument();
    await openEditor(user);
    expect(screen.getByLabelText("Application (Client) ID")).toHaveValue(identity.client_id);
    expect(screen.getByRole("combobox", { name: "Identity Provider" })).toHaveTextContent("Microsoft Entra ID");
    expect(screen.getByRole("combobox", { name: "Execution Mode" })).toHaveTextContent("Autonomous");
    expect(screen.getByRole("combobox", { name: /^Execution$/ })).toHaveTextContent("Enabled");
    fireEvent.change(screen.getByLabelText("Agent Name"), { target: { value: "Renamed agent" } });
    if (editCard) {
      fireEvent.change(screen.getByLabelText("Display Name"), { target: { value: "Configured runtime" } });
      fireEvent.change(screen.getByLabelText("URL"), { target: { value: "https://runtime.example/a2a" } });
    }
    await save(user);
    expect(patchedPayload().agent_name).toBe("Renamed agent");
    expect(patchedPayload()).not.toHaveProperty("litellm_params");
    expect(patchedPayload().agent_card_params === undefined).toBe(card === "empty" && !editCard);
    if (editCard) {
      expect(patchedPayload().agent_card_params).toMatchObject({
        name: "Configured runtime",
        url: "https://runtime.example/a2a",
      });
    }
    expect(patchedPayload().identity).toMatchObject(identity);
    expect(patchedPayload().access_group_ids).toEqual(["ag-entra"]);
    expect(networking.patchAgentCall).toHaveBeenCalledWith(
      "tok",
      "agent-1",
      expect.objectContaining({ agent_name: "Renamed agent" }),
    );
  });

  it("sends only the fields whose panel has been opened, dropping the rest", async () => {
    const user = setup();
    renderView();
    await openEditor(user);

    await save(user);

    expect(patchedPayload()).toEqual({
      agent_name: "my-agent",
      agent_card_params: {
        protocolVersion: "1.0",
        name: "My Agent",
        description: "does things",
        url: "http://localhost:9999/",
        version: "2.3.4",
        defaultInputModes: ["text"],
        defaultOutputModes: ["text"],
        capabilities: { streaming: false },
        skills: [],
      },
      tpm_limit: 111,
      rpm_limit: 222,
      session_tpm_limit: 333,
      session_rpm_limit: 444,
      object_permission: { mcp_servers: [], mcp_access_groups: [], mcp_toolsets: [], mcp_tool_permissions: {} },
      access_group_ids: [],
    });
  });

  it("sends the loaded values of every panel the user opens", async () => {
    const user = setup();
    renderView();
    await openEditor(user);

    await user.click(screen.getByRole("button", { name: /Skills/ }));
    await user.click(screen.getByRole("button", { name: /Capabilities/ }));
    expect(screen.getByRole("switch", { name: "Push Notifications" })).toBeInTheDocument();
    expect(screen.getByRole("switch", { name: "State Transition History" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Optional Settings/ }));
    await user.click(screen.getByRole("button", { name: /Cost Configuration/ }));
    await user.click(screen.getByRole("button", { name: /LiteLLM Parameters/ }));
    await user.click(screen.getByRole("button", { name: /Authentication Headers/ }));
    await screen.findByLabelText("Forward Client Headers");

    await save(user);

    expect(patchedPayload()).toEqual({
      agent_name: "my-agent",
      agent_card_params: {
        protocolVersion: "1.0",
        name: "My Agent",
        description: "does things",
        url: "http://localhost:9999/",
        version: "2.3.4",
        defaultInputModes: ["text"],
        defaultOutputModes: ["text"],
        capabilities: { streaming: true, pushNotifications: true, stateTransitionHistory: undefined },
        skills: [{ id: "chat", name: "Chat", description: "chat skill", tags: ["a"], examples: ["ex1"] }],
        iconUrl: "https://example.com/icon.png",
        documentationUrl: "https://example.com/docs",
      },
      litellm_params: { model: "gpt-4o", make_public: true, cost_per_query: 0.5 },
      static_headers: { Authorization: "Bearer x" },
      extra_headers: ["x-api-key"],
      tpm_limit: 111,
      rpm_limit: 222,
      session_tpm_limit: 333,
      session_rpm_limit: 444,
      object_permission: { mcp_servers: [], mcp_access_groups: [], mcp_toolsets: [], mcp_tool_permissions: {} },
      access_group_ids: [],
    });
  });

  it("clamps a rate limit typed below its minimum up to that minimum", async () => {
    const user = setup();
    renderView();
    await openEditor(user);

    await user.clear(screen.getByLabelText("TPM Limit"));
    fireEvent.change(screen.getByLabelText("TPM Limit"), { target: { value: "-5" } });
    await save(user);

    expect(patchedPayload().tpm_limit).toBe(0);
  });

  it("drops a rate limit the user cleared", async () => {
    const user = setup();
    renderView();
    await openEditor(user);

    await user.clear(screen.getByLabelText("RPM Limit"));
    await save(user);

    expect(patchedPayload()).not.toHaveProperty("rpm_limit");
  });

  it("submits when Enter is pressed in a text field", async () => {
    const user = setup();
    renderView();
    await openEditor(user);

    await user.type(screen.getByLabelText("Agent Name"), "{Enter}");

    await waitFor(() => expect(networking.patchAgentCall).toHaveBeenCalledTimes(1));
  });

  it("blocks the save while a required field is empty", async () => {
    const user = setup();
    renderView();
    await openEditor(user);

    await user.clear(screen.getByLabelText("Agent Name"));
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    expect(await screen.findByText("Please enter a unique agent name")).toBeInTheDocument();
    expect(networking.patchAgentCall).not.toHaveBeenCalled();
  });

  it("sends credential fields and the rebuilt model for a dynamic agent type", async () => {
    vi.mocked(networking.getAgentInfo).mockResolvedValue(LANGGRAPH_AGENT as never);
    const user = setup();
    renderView();
    await openEditor(user);

    await user.clear(screen.getByLabelText("API Base"));
    fireEvent.change(screen.getByLabelText("API Base"), { target: { value: "https://other.example.com" } });

    await save(user);

    expect(patchedPayload()).toEqual({
      agent_name: "lg-agent",
      agent_card_params: {
        protocolVersion: "1.0",
        name: "lg-agent",
        description: "graph agent",
        url: "https://other.example.com",
        version: "1.0.0",
        defaultInputModes: ["text"],
        defaultOutputModes: ["text"],
        capabilities: { streaming: true },
        skills: [{ id: "chat", name: "Chat", description: "General chat capability", tags: ["chat", "conversation"] }],
      },
      litellm_params: {
        custom_llm_provider: "langgraph",
        api_base: "https://other.example.com",
        model: "langgraph/asst_1",
      },
      object_permission: { mcp_servers: [], mcp_access_groups: [], mcp_toolsets: [], mcp_tool_permissions: {} },
      access_group_ids: [],
    });
  });

  it("keeps the agent's existing MCP grants in the update payload", async () => {
    const existingMcpGrants = {
      mcp_servers: ["srv-1"],
      mcp_access_groups: ["grp-a"],
      mcp_toolsets: ["toolset-1"],
      mcp_tool_permissions: { "srv-1": ["tool_x"] },
    };
    vi.mocked(networking.getAgentInfo).mockResolvedValue({
      ...A2A_AGENT,
      object_permission: existingMcpGrants,
    } as never);
    const user = setup();
    renderView();
    await openEditor(user);

    await save(user);

    expect(patchedPayload().object_permission).toEqual(existingMcpGrants);
  });

  it("preserves the full AgentCore runtime ARN (including the resource id after runtime/) across an unedited save", async () => {
    vi.mocked(networking.getAgentCreateMetadata).mockResolvedValue([bedrockAgentcoreInfo]);
    vi.mocked(networking.getAgentInfo).mockResolvedValue(BEDROCK_AGENTCORE_AGENT as never);
    const user = setup();
    renderView();
    await openEditor(user);

    expect(await screen.findByLabelText("Agent Runtime ARN")).toHaveValue(FULL_RUNTIME_ARN);

    await save(user);

    expect((patchedPayload().litellm_params as Record<string, unknown>).model).toBe(
      `bedrock/agentcore/${FULL_RUNTIME_ARN}`,
    );
  });

  it("blocks the save and shows a validation error when the Agent Runtime ARN is truncated", async () => {
    vi.mocked(networking.getAgentCreateMetadata).mockResolvedValue([bedrockAgentcoreInfo]);
    vi.mocked(networking.getAgentInfo).mockResolvedValue(BEDROCK_AGENTCORE_AGENT as never);
    const user = setup();
    renderView();
    await openEditor(user);

    const arnField = await screen.findByLabelText("Agent Runtime ARN");
    await user.clear(arnField);
    fireEvent.change(arnField, {
      target: { value: "arn:aws:bedrock-agentcore:eu-central-1:123456789012:runtime" },
    });
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    expect(
      await screen.findByText(
        'Enter the complete Bedrock AgentCore runtime ARN, including the runtime ID after "runtime/".',
      ),
    ).toBeInTheDocument();
    expect(networking.patchAgentCall).not.toHaveBeenCalled();
  });

  it("renders and saves normally when a field's validation_pattern is not a valid regex", async () => {
    const infoWithBadPattern: AgentCreateInfo = {
      ...bedrockAgentcoreInfo,
      credential_fields: [
        {
          ...bedrockAgentcoreInfo.credential_fields[0],
          validation_pattern: "(unterminated",
        },
      ],
    };
    vi.mocked(networking.getAgentCreateMetadata).mockResolvedValue([infoWithBadPattern]);
    vi.mocked(networking.getAgentInfo).mockResolvedValue(BEDROCK_AGENTCORE_AGENT as never);
    const user = setup();
    renderView();
    await openEditor(user);

    expect(await screen.findByLabelText("Agent Runtime ARN")).toHaveValue(FULL_RUNTIME_ARN);

    await save(user);

    expect((patchedPayload().litellm_params as Record<string, unknown>).model).toBe(
      `bedrock/agentcore/${FULL_RUNTIME_ARN}`,
    );
  });

  it("reloads the agent and leaves edit mode when the edit is cancelled", async () => {
    const user = setup();
    renderView();
    await openEditor(user);
    expect(networking.getAgentInfo).toHaveBeenCalledTimes(1);

    await user.click(screen.getByRole("button", { name: "Cancel" }));

    expect(await screen.findByRole("button", { name: "Edit Settings" })).toBeInTheDocument();
    expect(networking.getAgentInfo).toHaveBeenCalledTimes(2);
    expect(networking.patchAgentCall).not.toHaveBeenCalled();
  });

  describe("when the team member may only propose", () => {
    const platform = { team_id: "team-1", team_alias: "Platform" } as Team;
    const renderProposer = (
      teams: Team[] = [platform],
      onProposed = vi.fn(),
      revision?: networking.ChangeRequest,
      lastSaved?: React.ComponentProps<typeof AgentInfoView>["lastSaved"],
    ) => {
      vi.mocked(networking.proposeAgentChangeCall)
        .mockReset()
        .mockResolvedValue({} as never);
      const user = setup();
      const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
      const view = (available: Team[]) => (
        <QueryClientProvider client={client}>
          <AgentInfoView
            agentId="agent-1"
            onClose={vi.fn()}
            accessToken="tok"
            isAdmin={false}
            canPropose={available.length > 0}
            teams={available}
            onProposed={onProposed}
            revision={revision}
            lastSaved={lastSaved}
          />
        </QueryClientProvider>
      );
      const { rerender } = render(view(teams));
      return { user, onProposed, setTeams: (next: Team[]) => rerender(view(next)) };
    };
    const proposedChange = () => vi.mocked(networking.proposeAgentChangeCall).mock.calls[0][1];

    const rejected: networking.ChangeRequest = {
      id: "rejected",
      resource_type: "agent",
      resource_id: "agent-1",
      made_from: 1,
      is_create: false,
      out_of_date: false,
      status: "rejected",
      version: null,
      team_id: "team-1",
      created_by: "member",
      decided_by: "admin",
      note: null,
      created_at: "2026-12-01T10:00:00Z",
      decided_at: "2026-12-01T10:02:00Z",
      config: {
        agent_name: "my-agent",
        agent_card_params: { description: "my saved text" },
        litellm_params: A2A_AGENT.litellm_params,
      },
      live_config: { agent_name: "my-agent" },
    };

    it("keeps the new live name if an admin renamed the agent after the rejected proposal was listed", async () => {
      vi.mocked(networking.getAgentInfo).mockResolvedValue({
        ...A2A_AGENT,
        agent_name: "newer-name",
        updated_at: "2026-12-01T11:00:00Z",
      } as never);
      const { user } = renderProposer([platform], vi.fn(), rejected);
      await openEditor(user);
      fireEvent.change(screen.getByLabelText("Description"), { target: { value: "my revised text" } });
      await user.click(screen.getByRole("button", { name: "Propose Changes" }));
      await waitFor(() => expect(networking.proposeAgentChangeCall).toHaveBeenCalledTimes(1));
      expect(proposedChange().change).toEqual({ agent_card_patch: { description: "my revised text" } });
      expect(proposedChange().expectedVersion).toBeUndefined();
    });

    it("offers a rename without invalid card fields when the agent has no card", async () => {
      vi.mocked(networking.getAgentInfo).mockResolvedValue({ ...A2A_AGENT, agent_card_params: {} } as never);
      const { user } = renderProposer();
      await openEditor(user);
      expect(screen.queryByLabelText("Description")).not.toBeInTheDocument();
      expect(screen.queryByRole("button", { name: /Skills/ })).not.toBeInTheDocument();
      fireEvent.change(screen.getByLabelText("Agent Name"), { target: { value: "new-name" } });
      await user.click(screen.getByRole("button", { name: "Propose Changes" }));
      await waitFor(() => expect(networking.proposeAgentChangeCall).toHaveBeenCalledOnce());
      expect(proposedChange().change).toStrictEqual({ agent_name: "new-name" });
    });

    it("explains how to restore a proposed destination without submitting the proxy URL", async () => {
      const revision = {
        ...rejected,
        config: { ...rejected.config, agent_card_params: { url: "https://proxy.example/a2a/agent-1" } },
      };
      const { user } = renderProposer([platform], vi.fn(), revision);
      await openEditor(user);
      expect(screen.getByText(/Re-enter the upstream URL/)).toBeVisible();
      fireEvent.change(screen.getByLabelText("Agent Name"), { target: { value: "new-name" } });
      await user.click(screen.getByRole("button", { name: "Propose Changes" }));
      await waitFor(() => expect(networking.proposeAgentChangeCall).toHaveBeenCalledOnce());
      expect(proposedChange().change).toStrictEqual({ agent_name: "new-name" });
    });

    it("keeps the rejected draft when only the timestamp changed", async () => {
      vi.mocked(networking.getAgentInfo).mockResolvedValue({
        ...A2A_AGENT,
        updated_at: "2026-12-01T11:00:00Z",
        resourceVersion: rejected.made_from,
      } as never);
      const { user } = renderProposer([platform], vi.fn(), rejected);
      await openEditor(user);
      expect(screen.getByLabelText("Description")).toHaveValue("my saved text");
    });

    it("keeps the writer version when a local timestamp is newer", async () => {
      vi.mocked(networking.getAgentInfo).mockResolvedValue({
        ...A2A_AGENT,
        updated_at: "2026-12-01T10:00:00Z",
        resourceVersion: 0,
      } as never);
      const local = { ...A2A_AGENT, agent_name: "local", updated_at: "2026-12-01T11:00:00Z" };
      const { user } = renderProposer([platform], vi.fn(), undefined, local as never);
      await openEditor(user);
      expect(screen.getByLabelText("Agent Name")).toHaveValue("my-agent");
      fireEvent.change(screen.getByLabelText("Description"), { target: { value: "update" } });
      await user.click(screen.getByRole("button", { name: "Propose Changes" }));
      await waitFor(() => expect(networking.proposeAgentChangeCall).toHaveBeenCalledOnce());
      expect(proposedChange().expectedVersion).toBe(0);
    });

    it.each([undefined, rejected.made_from])("keeps cost removal at version %s", async (resourceVersion) => {
      vi.mocked(networking.getAgentInfo).mockResolvedValue({
        ...A2A_AGENT,
        resourceVersion,
        updated_at: resourceVersion === undefined ? undefined : "2026-12-01T11:00:00Z",
      } as never);
      const revision = {
        ...rejected,
        config: { ...rejected.config, litellm_params: { model: A2A_AGENT.litellm_params.model } },
      };
      const { user } = renderProposer([platform], vi.fn(), revision);
      await openEditor(user);
      fireEvent.change(screen.getByLabelText("Description"), { target: { value: "my revised text" } });
      await user.click(screen.getByRole("button", { name: "Propose Changes" }));
      await waitFor(() => expect(networking.proposeAgentChangeCall).toHaveBeenCalledTimes(1));
      expect(proposedChange().expectedVersion).toBe(revision.made_from);
      expect(proposedChange().change).toEqual({
        agent_card_patch: { description: "my revised text" },
        litellm_params_patch: { cost_per_query: null },
      });
    });

    it("does not replace skills if the proxy did not return the version being edited", async () => {
      const { user } = renderProposer();
      await openEditor(user);
      await user.click(screen.getByRole("button", { name: /Skills/ }));
      fireEvent.change(screen.getByLabelText("Skill Name"), { target: { value: "Help" } });
      await user.click(screen.getByRole("button", { name: "Propose Changes" }));
      await waitFor(() =>
        expect(toast.error).toHaveBeenCalledWith("Reload the agent to verify its version before changing skills."),
      );
      expect(networking.proposeAgentChangeCall).not.toHaveBeenCalled();
    });

    it("sends just the edited fields and keeps sparse skills when teams load after the agent", async () => {
      const skill = {
        id: "chat",
        name: "Chat",
        description: "Support chat",
        tags: ["chat"],
        inputModes: ["text"],
        security: [{ demo: ["read"] }],
      };
      const card = {
        name: "Support",
        url: "https://example.org/agent",
        capabilities: { extensions: [{ uri: "https://example.org/skill" }] },
        skills: [skill],
        provider: { organization: "Example", url: "https://example.org" },
      };
      vi.mocked(networking.getAgentInfo).mockResolvedValue({
        ...A2A_AGENT,
        agent_card_params: card,
        resourceVersion: 5,
      } as never);
      const { user, setTeams } = renderProposer([]);
      await screen.findByRole("tab", { name: "Overview" });
      setTeams([platform]);
      await openEditor(user);
      fireEvent.change(screen.getByLabelText("Agent Name"), { target: { value: "renamed-agent" } });
      await user.click(screen.getByRole("button", { name: "Propose Changes" }));
      await waitFor(() => expect(networking.proposeAgentChangeCall).toHaveBeenCalledTimes(1));
      expect(proposedChange().change).toEqual({ agent_name: "renamed-agent" });

      await openEditor(user);
      vi.mocked(networking.getAgentInfo).mockClear();
      fireEvent.change(screen.getByLabelText("Description"), { target: { value: "New description" } });
      await user.click(screen.getByRole("button", { name: /Skills/ }));
      fireEvent.change(screen.getByLabelText("Skill Name"), { target: { value: "Help" } });
      await user.click(screen.getByRole("button", { name: "Propose Changes" }));
      await waitFor(() => expect(networking.proposeAgentChangeCall).toHaveBeenCalledTimes(2));
      expect(vi.mocked(networking.proposeAgentChangeCall).mock.calls[1][1].expectedVersion).toBe(5);
      const change = vi.mocked(networking.proposeAgentChangeCall).mock.calls[1][1].change;
      expect(networking.getAgentInfo).not.toHaveBeenCalled();
      expect(JSON.parse(JSON.stringify(change))).toStrictEqual({
        agent_card_patch: { description: "New description", skills: [{ ...skill, name: "Help" }] },
      });
    });

    it("proposes only what the team member changed, for their team, without the admin-only settings", async () => {
      const { user, onProposed } = renderProposer();
      await openEditor(user);
      expect(screen.queryByRole("button", { name: /Authentication Headers/ })).not.toBeInTheDocument();
      expect(screen.queryByText("Discover from agent URL")).not.toBeInTheDocument();
      expect(screen.queryByLabelText("TPM Limit")).not.toBeInTheDocument();
      await user.click(screen.getByRole("button", { name: /Capabilities/ }));
      expect(screen.getByRole("switch", { name: "Streaming" })).toBeInTheDocument();
      expect(screen.queryByRole("switch", { name: "Push Notifications" })).not.toBeInTheDocument();
      expect(screen.queryByRole("switch", { name: "State Transition History" })).not.toBeInTheDocument();

      fireEvent.change(screen.getByLabelText("Agent Name"), { target: { value: "renamed-agent" } });
      await user.click(screen.getByRole("button", { name: "Propose Changes" }));

      await waitFor(() => expect(networking.proposeAgentChangeCall).toHaveBeenCalledTimes(1));
      const [token, proposal] = vi.mocked(networking.proposeAgentChangeCall).mock.calls[0];
      expect(token).toBe("tok");
      expect(proposal.resourceId).toBe("agent-1");
      expect(proposal.teamId).toBe("team-1");
      expect(proposal.change).toStrictEqual({ agent_name: "renamed-agent" });
      expect(networking.patchAgentCall).not.toHaveBeenCalled();
      expect(onProposed).toHaveBeenCalledTimes(1);

      await openEditor(user);
      expect(screen.getByLabelText("Agent Name")).toHaveValue(A2A_AGENT.agent_name);
    });

    it("proposes only the edited model without echoing list flags, costs or guardrails", async () => {
      const { agent_card_params: card, ...rest } = A2A_AGENT;
      const { capabilities, skills, ...bareCard } = card;
      expect([capabilities, skills]).toHaveLength(2);
      vi.mocked(networking.getAgentInfo).mockResolvedValue({
        ...rest,
        agent_card_params: bareCard,
        litellm_params: { ...A2A_AGENT.litellm_params, guardrails: ["pii"], is_public: false },
      } as never);
      const { user } = renderProposer();
      await openEditor(user);

      await user.click(screen.getByRole("button", { name: /LiteLLM Parameters/ }));
      expect(screen.queryByRole("switch", { name: "Make Public" })).not.toBeInTheDocument();
      fireEvent.change(await screen.findByLabelText("Model (Optional)"), { target: { value: "gpt-4.1" } });
      await user.click(screen.getByRole("button", { name: "Propose Changes" }));

      await waitFor(() => expect(networking.proposeAgentChangeCall).toHaveBeenCalledTimes(1));
      expect(proposedChange().change).toEqual({ litellm_params_patch: { model: "gpt-4.1" } });
    });

    it("proposes clearing the model and cost alongside a rename", async () => {
      const { user } = renderProposer();
      await openEditor(user);
      fireEvent.change(screen.getByLabelText("Agent Name"), { target: { value: "renamed-agent" } });
      await user.click(screen.getByRole("button", { name: /LiteLLM Parameters/ }));
      fireEvent.change(await screen.findByLabelText("Model (Optional)"), { target: { value: "" } });
      await user.click(screen.getByRole("button", { name: /Cost Configuration/ }));
      fireEvent.change(await screen.findByLabelText(/Cost Per Query/), { target: { value: "" } });
      await user.click(screen.getByRole("button", { name: "Propose Changes" }));

      await waitFor(() => expect(networking.proposeAgentChangeCall).toHaveBeenCalledTimes(1));
      expect(proposedChange().change).toEqual({
        agent_name: "renamed-agent",
        litellm_params_patch: { model: null, cost_per_query: null },
      });
    });

    it("shows the proxy's reason when the proposal is refused", async () => {
      const { user, onProposed } = renderProposer();
      vi.mocked(networking.proposeAgentChangeCall).mockRejectedValue(
        new ApiError("litellm_params: api_base must be a public URL", 400, {}),
      );
      await openEditor(user);

      fireEvent.change(screen.getByLabelText("Agent Name"), { target: { value: "renamed-agent" } });
      await user.click(screen.getByRole("button", { name: "Propose Changes" }));

      await waitFor(() =>
        expect(toast.error).toHaveBeenCalledWith("Failed to propose the change", {
          description: "litellm_params: api_base must be a public URL",
        }),
      );
      expect(onProposed).not.toHaveBeenCalled();
    });

    it("hides the kill switch panel and says an admin sets it", async () => {
      const { user } = renderProposer();
      await openEditor(user);

      expect(screen.queryByRole("button", { name: /Kill Switch/ })).not.toBeInTheDocument();
      expect(screen.getByText(/and the kill switch are changed by an admin/)).toBeInTheDocument();
    });

    describe("on a provider-backed agent", () => {
      const renderProviderProposer = () => {
        vi.mocked(networking.getAgentInfo).mockResolvedValue(LANGGRAPH_AGENT as never);
        const region = { key: "region", label: "Region", field_type: "text" as const, default_value: "us" };
        vi.mocked(networking.getAgentCreateMetadata).mockResolvedValue([
          { ...langgraphInfo, credential_fields: [...langgraphInfo.credential_fields, region] },
        ]);
        return renderProposer();
      };

      it("keeps provider settings closed when the field metadata is missing", async () => {
        vi.mocked(networking.getAgentInfo).mockResolvedValue(LANGGRAPH_AGENT as never);
        vi.mocked(networking.getAgentCreateMetadata).mockResolvedValue([]);
        renderProposer();

        expect(await screen.findByRole("heading", { name: "lg-agent" })).toBeVisible();
        expect(screen.queryByRole("tab", { name: "Settings" })).not.toBeInTheDocument();
      });

      it("hides the connection and cost settings, which only an admin changes", async () => {
        const { user } = renderProviderProposer();
        await openEditor(user);

        expect(screen.queryByLabelText("API Base")).not.toBeInTheDocument();
        expect(screen.queryByText("Discover from agent URL")).not.toBeInTheDocument();
        expect(screen.queryByRole("button", { name: /Cost Configuration/ })).not.toBeInTheDocument();
        expect(screen.getByText(/the connection and cost settings of a LangGraph agent/)).toBeInTheDocument();
      });

      it("proposes a rename without rewriting the provider's card or connection", async () => {
        const { user } = renderProviderProposer();
        await openEditor(user);

        fireEvent.change(screen.getByLabelText("Agent Name"), { target: { value: "lg-agent-v2" } });
        await user.click(screen.getByRole("button", { name: "Propose Changes" }));

        await waitFor(() => expect(networking.proposeAgentChangeCall).toHaveBeenCalledTimes(1));
        expect(proposedChange().change).toEqual({ agent_name: "lg-agent-v2" });
      });

      it("only offers a rename when the provider has no card", async () => {
        vi.mocked(networking.getAgentInfo).mockResolvedValue({ ...LANGGRAPH_AGENT, agent_card_params: {} } as never);
        vi.mocked(networking.getAgentCreateMetadata).mockResolvedValue([langgraphInfo]);
        const { user } = renderProposer();
        await openEditor(user);
        expect(screen.getByLabelText("Agent Name")).toBeEnabled();
        expect(screen.queryByLabelText("Description")).not.toBeInTheDocument();
      });

      it("changes only the provider card description when the member edits it", async () => {
        const { user } = renderProviderProposer();
        await openEditor(user);
        vi.mocked(networking.getAgentInfo).mockClear();

        fireEvent.change(screen.getByLabelText("Description"), { target: { value: "New description" } });
        await user.click(screen.getByRole("button", { name: "Propose Changes" }));

        await waitFor(() => expect(networking.proposeAgentChangeCall).toHaveBeenCalledTimes(1));
        expect(networking.getAgentInfo).not.toHaveBeenCalled();
        expect(proposedChange().change).toEqual({ agent_card_patch: { description: "New description" } });
      });
    });

    it("asks a member of several teams which one the proposal is for", async () => {
      const { user } = renderProposer([platform, { team_id: "team-2", team_alias: "Support" } as Team]);
      await openEditor(user);

      fireEvent.change(screen.getByLabelText("Agent Name"), { target: { value: "renamed-agent" } });
      await user.click(screen.getByRole("button", { name: "Propose Changes" }));
      expect(await screen.findByText("Choose the team you are proposing for")).toBeInTheDocument();
      expect(networking.proposeAgentChangeCall).not.toHaveBeenCalled();

      await chooseSelectOption(user, screen.getByRole("combobox", { name: "Team" }), "Support");
      await user.click(screen.getByRole("button", { name: "Propose Changes" }));

      await waitFor(() => expect(networking.proposeAgentChangeCall).toHaveBeenCalledTimes(1));
      expect(proposedChange().teamId).toBe("team-2");

      await openEditor(user);
      expect(screen.getByRole("combobox", { name: "Team" })).toHaveTextContent("Select a team");
    });
  });

  it("shows an admin the kill switch panel", async () => {
    const user = setup();
    renderView();
    await openEditor(user);

    expect(screen.getByRole("button", { name: /Kill Switch/ })).toBeInTheDocument();
  });
});
