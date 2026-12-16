import React from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, screen, waitFor } from "@testing-library/react";
import { renderWithProviders as render } from "../../../../../tests/test-utils";
import userEvent, { PointerEventsCheckLevel } from "@testing-library/user-event";
import { describe, it, expect, vi, beforeEach } from "vitest";
import AgentInfoView from "./agent_info";
import * as networking from "@/components/networking";
import type { AgentCreateInfo } from "@/components/networking";

vi.mock("@/components/networking", () => ({
  apiClient: { get: vi.fn() },
  getAgentInfo: vi.fn(),
  patchAgentCall: vi.fn(),
  getAgentCreateMetadata: vi.fn(),
  getProxyBaseUrl: vi.fn(() => ""),
  getUiConfig: vi.fn(async () => ({})),
  fetchMCPServers: vi.fn(async () => []),
  fetchMCPAccessGroups: vi.fn(async () => []),
  fetchMCPToolsets: vi.fn(async () => []),
  listMCPTools: vi.fn(async () => ({ tools: [] })),
}));

vi.mock("@/app/(dashboard)/hooks/keys/useKeys", () => ({
  useKeys: () => ({ data: { keys: [] }, isLoading: false, refetch: vi.fn() }),
}));

vi.mock("./agent_card_discovery", () => ({ default: () => <div data-testid="agent-card-discovery" /> }));

vi.mock("@/app/(dashboard)/hooks/accessGroups/useAccessGroups", () => ({
  useAccessGroups: () => ({ data: [], isLoading: false, isError: false }),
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
  beforeEach(() => {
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

  describe("spiffe", () => {
    const issuer = "http://spire.example";
    const spiffeId = "spiffe://poc.example/agents/research-bot";
    const openSpiffeAgent = async (user: ReturnType<typeof setup>) => {
      vi.mocked(networking.getAgentInfo).mockResolvedValue({
        ...A2A_AGENT,
        identity: {
          provider: "spiffe",
          issuer,
          tenant_id: "poc.example",
          client_id: spiffeId,
          agent_id: "agent-1",
          revision: "rev",
          active: true,
          required_scopes: [],
          required_roles: [],
        },
        identity_managed: true,
        execution_mode: "autonomous",
        enabled: true,
      } as never);
      vi.mocked(networking.apiClient.get).mockImplementation(async (path) =>
        path === "/v1/agents/identity/providers/spiffe"
          ? [{ issuer, trust_domain: "poc.example" }]
          : { last_authenticated_at: null },
      );
      renderView();
      expect(await screen.findByRole("heading", { name: "Agent Identity: SPIFFE" })).toBeInTheDocument();
      await openEditor(user);
    };

    it("keeps a SPIFFE binding when the agent is renamed", async () => {
      const user = setup();
      await openSpiffeAgent(user);
      expect(screen.getByRole("combobox", { name: "Identity Provider" })).toHaveTextContent("SPIFFE");
      expect(screen.getByLabelText("SPIFFE ID")).toHaveValue(spiffeId);
      fireEvent.change(screen.getByLabelText("Agent Name"), { target: { value: "Renamed agent" } });
      await save(user);
      expect(patchedPayload().identity).toEqual({ provider: "spiffe", issuer, spiffe_id: spiffeId });
      expect(patchedPayload().execution_mode).toBe("autonomous");
    });

    it("rebinds a SPIFFE agent to another workload in the same trust domain", async () => {
      const user = setup();
      await openSpiffeAgent(user);
      const replacement = "spiffe://poc.example/agents/summarizer";
      fireEvent.change(screen.getByLabelText("SPIFFE ID"), { target: { value: replacement } });
      await save(user);
      expect(patchedPayload().identity).toEqual({ provider: "spiffe", issuer, spiffe_id: replacement });
    });

    it("disables a SPIFFE agent without unbinding it", async () => {
      const user = setup();
      await openSpiffeAgent(user);
      await user.click(screen.getByRole("combobox", { name: "Execution" }));
      await user.click(await screen.findByRole("option", { name: "Disabled" }));
      await save(user);
      expect(patchedPayload().enabled).toBe(false);
      expect(patchedPayload().identity).toEqual({ provider: "spiffe", issuer, spiffe_id: spiffeId });
    });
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
});
