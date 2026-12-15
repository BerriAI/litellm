import React from "react";
import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent, { PointerEventsCheckLevel } from "@testing-library/user-event";
import { describe, it, expect, vi, afterEach, beforeEach } from "vitest";
import AddAgentForm from "./add_agent_form";
import { PROPOSABLE_FIELDS } from "./agent_change_requests";
import * as networking from "@/components/networking";
import type { AgentCreateInfo } from "@/components/networking";
import type { Team } from "@/components/key_team_helpers/key_list";
import { registerControlPlaneProxy } from "@/lib/http/controlPlaneProxy";
import { toast } from "@/lib/toast";
import { chooseSelectOption, jsonResponse, renderWithProviders as render } from "../../../../../tests/test-utils";

vi.mock("@/components/networking", () => ({
  apiClient: { get: vi.fn() },
  getGlobalLitellmHeaderName: () => "Authorization",
  getGuardrailsList: vi.fn(async () => ({ guardrails: [] })),
  fetchMCPServers: vi.fn(async () => []),
  fetchMCPAccessGroups: vi.fn(async () => []),
  fetchMCPToolsets: vi.fn(async () => []),
  listMCPTools: vi.fn(async () => ({ tools: [] })),
  createAgentCall: vi.fn(),
  getProxyBaseUrl: () => "http://admin.test:4000/",
  getGatewayBaseUrl: () => "http://gw.test:4000/",
  getAgentCreateMetadata: vi.fn(),
  getAgentsList: vi.fn(),
  keyCreateForAgentCall: vi.fn(),
  keyListCall: vi.fn(),
  keyUpdateCall: vi.fn(),
  modelAvailableCall: vi.fn(),
  proposeAgentChangeCall: vi.fn(),
}));

const a2aInfo: AgentCreateInfo = {
  agent_type: "a2a",
  agent_type_display_name: "A2A Agent",
  description: "Agent-to-agent protocol",
  logo_url: "/ui/assets/logos/a2a_agent.png",
  credential_fields: [],
  use_a2a_form_fields: true,
};

const langgraphInfo: AgentCreateInfo = {
  agent_type: "langgraph",
  agent_type_display_name: "LangGraph",
  description: "LangGraph platform",
  logo_url: "/ui/assets/logos/langgraph.png",
  use_a2a_form_fields: false,
  litellm_params_template: { custom_llm_provider: "langgraph" },
  model_template: "langgraph/{assistant_id}",
  credential_fields: [
    { key: "api_base", label: "API Base", field_type: "text", required: true, placeholder: "https://host" },
    { key: "assistant_id", label: "Assistant ID", field_type: "text", required: true, default_value: "" },
    { key: "api_key", label: "API Key", field_type: "password", required: false },
  ],
};

const renderForm = () =>
  render(<AddAgentForm visible={true} onClose={vi.fn()} accessToken="tok" onSuccess={vi.fn()} />);

const panel = (name: RegExp) => screen.findByRole("button", { name });

const openAgentTypeMenu = async (user: ReturnType<typeof userEvent.setup>) => {
  await user.click(screen.getAllByRole("combobox")[0]);
};

const createdPayload = () => vi.mocked(networking.createAgentCall).mock.calls[0][1] as Record<string, unknown>;

const goToLastStepAndCreate = async (user: ReturnType<typeof userEvent.setup>) => {
  await user.click(await screen.findByRole("button", { name: /^Next/ }));
  await user.click(await screen.findByRole("button", { name: /^Next/ }));
  await user.click(await screen.findByRole("button", { name: /^Next/ }));
  await user.click(await screen.findByRole("button", { name: /Create Agent/ }));
  await waitFor(() => expect(networking.createAgentCall).toHaveBeenCalledTimes(1));
};

const selectAgentType = async (user: ReturnType<typeof userEvent.setup>, label: string) => {
  await openAgentTypeMenu(user);
  await user.click(await screen.findByText(label));
};

describe("AddAgentForm submit payload", () => {
  afterEach(() => vi.unstubAllGlobals());

  beforeEach(() => {
    vi.stubGlobal("fetch", async (input: RequestInfo | URL) => {
      const url = new URL(input instanceof Request ? input.url : input.toString(), window.location.origin);
      if (url.pathname.endsWith("/v2/team/list")) return jsonResponse({ teams: [], total_pages: 1 });
      if (url.pathname.endsWith("/key/list")) return jsonResponse({ keys: [], total_pages: 1 });
      return jsonResponse([]);
    });
    vi.mocked(networking.getAgentCreateMetadata).mockReset().mockResolvedValue([a2aInfo, langgraphInfo]);
    vi.mocked(networking.getAgentsList)
      .mockReset()
      .mockResolvedValue({
        agents: [
          {
            agent_id: "sub-1",
            agent_name: "Sub Agent One",
            agent_card_params: {},
            litellm_params: {},
            object_permission: null,
            enabled: true,
            execution_mode: "autonomous",
            identity_managed: false,
            jwt_auth_configured: false,
          },
        ],
      });
    vi.mocked(networking.keyListCall).mockReset().mockResolvedValue({ keys: [] });
    vi.mocked(networking.modelAvailableCall)
      .mockReset()
      .mockResolvedValue({ data: [{ id: "gpt-4o" }] });
    vi.mocked(networking.createAgentCall)
      .mockReset()
      .mockResolvedValue({ agent_id: "agent-1", agent_name: "created-agent" } as never);
    vi.mocked(networking.keyCreateForAgentCall)
      .mockReset()
      .mockResolvedValue({ key: "sk-new" } as never);
    vi.mocked(networking.keyUpdateCall)
      .mockReset()
      .mockResolvedValue({} as never);
  });

  it("clears the provider error when reselecting Entra successfully loads trusted tenants", async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    const tenant = "11111111-1111-4111-8111-111111111111";
    vi.mocked(networking.apiClient.get)
      .mockReset()
      .mockRejectedValueOnce(new Error("temporarily unavailable"))
      .mockResolvedValue([`https://login.microsoftonline.com/${tenant}/v2.0`]);
    renderForm();
    await user.click(await screen.findByLabelText("Identity Provider"));
    await user.click(await screen.findByRole("option", { name: "Microsoft Entra ID" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Could not load the gateway's trusted identity providers",
    );
    await user.click(screen.getByLabelText("Identity Provider"));
    await user.click(await screen.findByRole("option", { name: "No explicit identity binding" }));
    await user.click(screen.getByLabelText("Identity Provider"));
    await user.click(await screen.findByRole("option", { name: "Microsoft Entra ID" }));
    await user.click(screen.getByLabelText("Trusted Entra Tenant"));
    expect(await screen.findByRole("option", { name: tenant })).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("drops the Entra issuer list when the Okta list fails to load", async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    vi.mocked(networking.apiClient.get)
      .mockReset()
      .mockImplementation(async (path) => {
        if (path === "/v1/agents/identity/providers/okta") throw new Error("temporarily unavailable");
        return ["https://example.okta.com/oauth2/people"];
      });
    renderForm();
    await user.click(await screen.findByLabelText("Identity Provider"));
    await user.click(await screen.findByRole("option", { name: "Microsoft Entra ID" }));
    await waitFor(() => expect(networking.apiClient.get).toHaveBeenCalledTimes(1));
    await user.click(screen.getByLabelText("Identity Provider"));
    await user.click(await screen.findByRole("option", { name: "Okta" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Could not load the gateway's trusted identity providers",
    );
    await user.click(screen.getByLabelText("Trusted Okta Authorization Server"));
    expect(within(await screen.findByRole("listbox")).queryAllByRole("option")).toEqual([]);
  });

  it("keeps an Entra load failure off the Okta fields", async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    const issuer = "https://example.okta.com/oauth2/aus1agents";
    vi.mocked(networking.apiClient.get)
      .mockReset()
      .mockImplementation(async (path) => {
        if (path === "/v1/agents/identity/providers/okta") return [issuer];
        throw new Error("temporarily unavailable");
      });
    renderForm();
    await user.click(await screen.findByLabelText("Identity Provider"));
    await user.click(await screen.findByRole("option", { name: "Microsoft Entra ID" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Could not load the gateway's trusted identity providers",
    );
    await user.click(screen.getByLabelText("Identity Provider"));
    await user.click(await screen.findByRole("option", { name: "Okta" }));
    await user.click(screen.getByLabelText("Trusted Okta Authorization Server"));
    expect(await screen.findByRole("option", { name: issuer })).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("waits for the Okta list before saying no server is available", async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    vi.mocked(networking.apiClient.get)
      .mockReset()
      .mockImplementation(() => new Promise(() => undefined));
    renderForm();
    await user.click(await screen.findByLabelText("Identity Provider"));
    await user.click(await screen.findByRole("option", { name: "Okta" }));
    await waitFor(() =>
      expect(networking.apiClient.get).toHaveBeenCalledWith("/v1/agents/identity/providers/okta", {
        accessToken: "tok",
      }),
    );
    expect(screen.getByLabelText("Trusted Okta Authorization Server")).toBeInTheDocument();
    expect(screen.queryByText(/agent_identity_provider: okta and okta_org/)).not.toBeInTheDocument();
  });

  it("keeps the loaded Entra tenants while reselecting Entra", async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    const tenant = "11111111-1111-4111-8111-111111111111";
    vi.mocked(networking.apiClient.get)
      .mockReset()
      .mockResolvedValueOnce([`https://login.microsoftonline.com/${tenant}/v2.0`])
      .mockImplementation(() => new Promise(() => undefined));
    renderForm();
    await user.click(await screen.findByLabelText("Identity Provider"));
    await user.click(await screen.findByRole("option", { name: "Microsoft Entra ID" }));
    await user.click(screen.getByLabelText("Trusted Entra Tenant"));
    await user.click(await screen.findByRole("option", { name: tenant }));
    await user.click(screen.getByLabelText("Identity Provider"));
    await user.click(await screen.findByRole("option", { name: "No explicit identity binding" }));
    await user.click(screen.getByLabelText("Identity Provider"));
    await user.click(await screen.findByRole("option", { name: "Microsoft Entra ID" }));
    await waitFor(() => expect(networking.apiClient.get).toHaveBeenCalledTimes(2));
    await user.click(screen.getByLabelText("Trusted Entra Tenant"));
    expect(await screen.findByRole("option", { name: tenant })).toBeInTheDocument();
  });

  it("registers a readable agent with an explicit Entra identity and no virtual key", async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    const tenant = "11111111-1111-4111-8111-111111111111";
    const clientId = "22222222-2222-4222-8222-222222222222";
    vi.mocked(networking.apiClient.get).mockResolvedValue([`https://login.microsoftonline.com/${tenant}/v2.0`]);
    renderForm();
    fireEvent.change(await screen.findByLabelText("Agent Name"), { target: { value: "Readable agent" } });
    fireEvent.change(screen.getByLabelText("URL"), { target: { value: "https://runtime.example/a2a" } });
    fireEvent.change(screen.getByLabelText("Display Name"), { target: { value: "Readable agent" } });
    fireEvent.change(screen.getByPlaceholderText("Describe what this agent does..."), {
      target: { value: "Test agent" },
    });
    await user.click(screen.getByLabelText("Identity Provider"));
    await user.click(await screen.findByRole("option", { name: "Microsoft Entra ID" }));
    await user.click(screen.getByLabelText("Trusted Entra Tenant"));
    await user.click(await screen.findByRole("option", { name: tenant }));
    fireEvent.change(screen.getByLabelText("Application (Client) ID"), { target: { value: clientId } });
    fireEvent.change(screen.getByLabelText("Enterprise Application Object ID"), {
      target: { value: "33333333-3333-4333-8333-333333333333" },
    });
    await user.click(screen.getByRole("combobox", { name: "Execution Mode" }));
    await user.click(await screen.findByRole("option", { name: "Both" }));
    await user.click(screen.getByRole("combobox", { name: "Execution" }));
    await user.click(await screen.findByRole("option", { name: "Disabled" }));
    await user.click(screen.getByRole("button", { name: /^Next/ }));
    await user.click(screen.getByRole("button", { name: /^Next/ }));
    await user.click(screen.getByRole("button", { name: /^Next/ }));
    await user.click(screen.getByRole("button", { name: "Use Entra JWT authentication" }));
    await user.click(screen.getByRole("button", { name: /Create Agent/ }));
    await waitFor(() => expect(networking.createAgentCall).toHaveBeenCalledTimes(1));
    expect(createdPayload().agent_name).toBe("Readable agent");
    const expectedIdentity = {
      provider: "microsoft_entra",
      tenant_id: tenant,
      client_id: clientId,
      service_principal_id: "33333333-3333-4333-8333-333333333333",
      required_roles: [],
      required_scopes: ["user_impersonation"],
    };
    expect(createdPayload().execution_mode).toBe("both");
    expect(createdPayload().enabled).toBe(false);
    expect(createdPayload().identity).toEqual(expectedIdentity);
    expect(createdPayload()).not.toHaveProperty("litellm_params.identity");
    expect(networking.keyCreateForAgentCall).not.toHaveBeenCalled();
    expect(
      screen.getByText(
        "Microsoft Entra ID is configured. Send an authenticated agent request to verify the connection.",
      ),
    ).toBeInTheDocument();
  });

  it("registers an Okta-bound agent from an Okta authorization server only", async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    const issuer = "https://example.okta.com/oauth2/aus1agents";
    const trusted = [
      "https://login.microsoftonline.com/11111111-1111-4111-8111-111111111111/v2.0",
      "https://example.okta.com/oauth2/people",
      issuer,
    ];
    vi.mocked(networking.apiClient.get).mockImplementation(async (path) =>
      path === "/v1/agents/identity/providers/okta" ? [issuer] : trusted,
    );
    renderForm();
    fireEvent.change(await screen.findByLabelText("Agent Name"), { target: { value: "Okta agent" } });
    fireEvent.change(screen.getByLabelText("URL"), { target: { value: "https://runtime.example/a2a" } });
    fireEvent.change(screen.getByLabelText("Display Name"), { target: { value: "Okta agent" } });
    fireEvent.change(screen.getByPlaceholderText("Describe what this agent does..."), {
      target: { value: "Test agent" },
    });
    await user.click(screen.getByLabelText("Identity Provider"));
    await user.click(await screen.findByRole("option", { name: "Okta" }));
    await user.click(screen.getByLabelText("Trusted Okta Authorization Server"));
    const options = await screen.findAllByRole("option");
    expect(options.map((option) => option.textContent)).toEqual([issuer]);
    await user.click(options[0]);
    fireEvent.change(screen.getByLabelText("Client ID"), { target: { value: "0oa1AgentClient" } });
    fireEvent.change(screen.getByLabelText("Required Scopes"), { target: { value: "agents:invoke" } });
    await user.click(screen.getByLabelText("Execution Mode"));
    await user.click(await screen.findByRole("option", { name: "On behalf of a user" }));
    await user.click(screen.getByRole("button", { name: /^Next/ }));
    await user.click(screen.getByRole("button", { name: /^Next/ }));
    await user.click(screen.getByRole("button", { name: /^Next/ }));
    expect(
      screen.getByText("This agent will authenticate with Okta. You can skip Virtual Key creation."),
    ).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Use Okta JWT authentication" }));
    await user.click(screen.getByRole("button", { name: /Create Agent/ }));
    await waitFor(() => expect(networking.createAgentCall).toHaveBeenCalledTimes(1));
    const expectedIdentity = {
      provider: "okta",
      issuer,
      client_id: "0oa1AgentClient",
      required_scopes: ["agents:invoke"],
    };
    expect(createdPayload().identity).toEqual(expectedIdentity);
    expect(createdPayload().execution_mode).toBe("delegated");
    expect(networking.keyCreateForAgentCall).not.toHaveBeenCalled();
    expect(
      screen.getByText("Okta is configured. Send an authenticated agent request to verify the connection."),
    ).toBeInTheDocument();
  });

  it("sends every a2a field the user filled across all collapsible panels", async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    renderForm();

    await user.type(await screen.findByLabelText("Agent Name"), "support-agent");
    await user.type(screen.getByLabelText("Display Name"), "Support Agent");
    await user.type(screen.getByPlaceholderText("Describe what this agent does..."), "answers questions");
    await user.type(screen.getByLabelText("URL"), "http://localhost:9999/");
    await user.clear(screen.getByLabelText("Version"));
    await user.type(screen.getByLabelText("Version"), "2.0.0");

    await user.click(await panel(/Skills/));
    await user.click(screen.getByRole("button", { name: /Add Skill/ }));
    await user.type(await screen.findByLabelText("Skill ID"), "hello");
    await user.type(screen.getByLabelText("Skill Name"), "Hello");
    await user.type(screen.getByPlaceholderText("What this skill does"), "greets");
    await user.type(screen.getByLabelText("Tags"), "greeting,polite");
    await user.type(screen.getByLabelText("Examples"), "say hi");
    await user.click(screen.getByLabelText("Agent Name"));

    await user.click(await panel(/Capabilities/));
    await user.click(await screen.findByRole("switch", { name: "Streaming" }));
    await user.click(screen.getByRole("switch", { name: "Push Notifications" }));

    await user.click(await panel(/Optional Settings/));
    await user.type(await screen.findByLabelText("Icon URL"), "https://example.com/icon.png");

    await user.click(await panel(/Cost Configuration/));
    await user.type(await screen.findByLabelText("Cost Per Query ($)"), "0.25");
    await user.type(screen.getByLabelText("Input Cost Per Token ($)"), "0.000002");

    await user.click(await panel(/LiteLLM Parameters/));
    await user.type(await screen.findByLabelText("Model (Optional)"), "gpt-4o");
    await user.click(screen.getByRole("switch", { name: "Make Public" }));

    await user.click(await panel(/Authentication Headers/));
    await user.click(await screen.findByRole("button", { name: /Add Static Header/ }));
    await user.type(await screen.findByPlaceholderText("Header name (e.g. Authorization)"), "X-Tenant");
    await user.type(screen.getByPlaceholderText("Value (e.g. Bearer token123)"), "acme");
    await user.type(screen.getByLabelText("Forward Client Headers"), "x-api-key,");
    await user.click(screen.getByLabelText("Agent Name"));

    await goToLastStepAndCreate(user);

    expect(createdPayload()).toEqual({
      agent_name: "support-agent",
      agent_card_params: {
        protocolVersion: "1.0",
        name: "Support Agent",
        description: "answers questions",
        url: "http://localhost:9999/",
        version: "2.0.0",
        defaultInputModes: ["text"],
        defaultOutputModes: ["text"],
        capabilities: { streaming: true, pushNotifications: true },
        skills: [
          {
            id: "hello",
            name: "Hello",
            description: "greets",
            tags: ["greeting", "polite"],
            examples: ["say hi"],
          },
        ],
        iconUrl: "https://example.com/icon.png",
      },
      litellm_params: {
        model: "gpt-4o",
        make_public: true,
        cost_per_query: 0.25,
        input_cost_per_token: 0.000002,
      },
      static_headers: { "X-Tenant": "acme" },
      extra_headers: ["x-api-key"],
    });
  });

  it("keeps a value typed into a panel the user collapsed again", async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    renderForm();

    await user.type(await screen.findByLabelText("Agent Name"), "collapsed-agent");
    await user.type(screen.getByLabelText("Display Name"), "Collapsed");
    await user.type(screen.getByPlaceholderText("Describe what this agent does..."), "d");

    await user.click(await panel(/Cost Configuration/));
    await user.type(await screen.findByLabelText("Cost Per Query ($)"), "0.75");
    await user.click(await panel(/Cost Configuration/));

    await goToLastStepAndCreate(user);

    expect(createdPayload().litellm_params).toEqual({ cost_per_query: 0.75 });
  });

  it("restores what was typed when a collapsed panel is expanded again", async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    renderForm();

    await user.click(await panel(/Cost Configuration/));
    await user.type(await screen.findByLabelText("Cost Per Query ($)"), "0.75");
    await user.click(await panel(/Cost Configuration/));
    await user.click(await panel(/Cost Configuration/));

    expect(await screen.findByLabelText("Cost Per Query ($)")).toHaveValue(0.75);
  });

  it("blocks the first step until the required agent name is filled", async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    renderForm();

    await screen.findByLabelText("Agent Name");
    await user.click(screen.getByRole("button", { name: /^Next/ }));

    expect(await screen.findByText("Please enter a unique agent name")).toBeInTheDocument();
    expect(screen.getByLabelText("Agent Name")).toBeInTheDocument();
  });

  it("sends the custom agent shape when the custom type is picked", async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    renderForm();

    await screen.findByLabelText("Agent Name");
    await openAgentTypeMenu(user);
    await user.click(await screen.findByText("Custom / Other"));

    await user.type(await screen.findByLabelText("Agent Name"), "my-custom-agent");
    await user.type(screen.getByPlaceholderText("Describe what this agent does\u2026"), "custom thing");

    await goToLastStepAndCreate(user);

    expect(createdPayload()).toEqual({
      agent_name: "my-custom-agent",
      agent_card_params: {
        protocolVersion: "1.0",
        name: "my-custom-agent",
        description: "custom thing",
        url: "",
        version: "1.0.0",
        defaultInputModes: ["text"],
        defaultOutputModes: ["text"],
        capabilities: { streaming: false },
        skills: [],
      },
    });
  });

  it("blocks an Okta client ID that is only whitespace", async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    const issuer = "https://example.okta.com/oauth2/aus1agents";
    vi.mocked(networking.apiClient.get).mockResolvedValue([issuer]);
    renderForm();

    await screen.findByLabelText("Agent Name");
    await openAgentTypeMenu(user);
    await user.click(await screen.findByText("Custom / Other"));
    fireEvent.change(await screen.findByLabelText("Agent Name"), { target: { value: "okta-custom-agent" } });
    await user.click(screen.getByLabelText("Identity Provider"));
    await user.click(await screen.findByRole("option", { name: "Okta" }));
    await user.click(screen.getByLabelText("Trusted Okta Authorization Server"));
    await user.click(await screen.findByRole("option", { name: issuer }));
    fireEvent.change(screen.getByLabelText("Client ID"), { target: { value: "   " } });
    await user.click(screen.getByRole("button", { name: /^Next/ }));

    expect(await screen.findByText("Enter the Okta application client ID")).toBeInTheDocument();
    expect(networking.createAgentCall).not.toHaveBeenCalled();
  });

  it("tells the admin how to opt in when no Okta authorization server is available", async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    vi.mocked(networking.apiClient.get).mockResolvedValue([]);
    renderForm();

    await screen.findByLabelText("Agent Name");
    await user.click(screen.getByLabelText("Identity Provider"));
    await user.click(await screen.findByRole("option", { name: "Okta" }));

    expect(await screen.findByText(/agent_identity_provider: okta and okta_org/)).toBeInTheDocument();
  });

  it("requires a custom authorization server for an autonomous-only Okta agent", async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    const issuer = "https://example.okta.com";
    vi.mocked(networking.apiClient.get).mockResolvedValue([issuer]);
    renderForm();
    await screen.findByLabelText("Agent Name");
    await openAgentTypeMenu(user);
    await user.click(await screen.findByText("Custom / Other"));
    fireEvent.change(await screen.findByLabelText("Agent Name"), { target: { value: "org-agent" } });
    await chooseSelectOption(user, screen.getByLabelText("Identity Provider"), "Okta");
    await chooseSelectOption(user, screen.getByLabelText("Trusted Okta Authorization Server"), issuer);
    fireEvent.change(screen.getByLabelText("Client ID"), { target: { value: "0oa1AgentClient" } });
    await user.click(screen.getByRole("button", { name: /^Next/ }));
    expect(await screen.findByText("Choose a custom authorization server for autonomous execution.")).toBeVisible();
    await chooseSelectOption(user, screen.getByLabelText("Execution Mode"), "On behalf of a user");
    await goToLastStepAndCreate(user);
    expect(createdPayload().identity).toMatchObject({ provider: "okta", issuer });
    expect(createdPayload().execution_mode).toBe("delegated");
  });

  it("sends a custom Okta-bound agent without a synthesized agent card", async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    const issuer = "https://example.okta.com/oauth2/aus1agents";
    vi.mocked(networking.apiClient.get).mockResolvedValue([issuer]);
    renderForm();

    await screen.findByLabelText("Agent Name");
    await openAgentTypeMenu(user);
    await user.click(await screen.findByText("Custom / Other"));
    fireEvent.change(await screen.findByLabelText("Agent Name"), { target: { value: "okta-custom-agent" } });
    await user.click(screen.getByLabelText("Identity Provider"));
    await user.click(await screen.findByRole("option", { name: "Okta" }));
    await user.click(screen.getByLabelText("Trusted Okta Authorization Server"));
    await user.click(await screen.findByRole("option", { name: issuer }));
    fireEvent.change(screen.getByLabelText("Client ID"), { target: { value: "0oa1AgentClient" } });

    await goToLastStepAndCreate(user);

    const expectedPayload = {
      agent_name: "okta-custom-agent",
      identity: { provider: "okta", issuer, client_id: "0oa1AgentClient", required_scopes: [] },
      execution_mode: "autonomous",
      enabled: true,
    };
    expect(createdPayload()).toEqual(expectedPayload);
  });

  it("sends credential fields and the model template for a dynamic agent type", async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    renderForm();

    await screen.findByLabelText("Agent Name");
    await selectAgentType(user, "LangGraph");

    await user.type(await screen.findByLabelText("Agent Name"), "lg-agent");
    await user.type(screen.getByPlaceholderText("Describe what this agent does..."), "graph agent");
    await user.type(screen.getByLabelText("API Base"), "https://lg.example.com");
    await user.type(screen.getByLabelText("Assistant ID"), "asst_1");
    await user.type(screen.getByLabelText("API Key"), "secret-value");

    await goToLastStepAndCreate(user);

    expect(createdPayload()).toEqual({
      agent_name: "lg-agent",
      agent_card_params: {
        protocolVersion: "1.0",
        name: "lg-agent",
        description: "graph agent",
        url: "https://lg.example.com",
        version: "1.0.0",
        defaultInputModes: ["text"],
        defaultOutputModes: ["text"],
        capabilities: { streaming: true },
        skills: [
          {
            id: "chat",
            name: "Chat",
            description: "General chat capability",
            tags: ["chat", "conversation"],
          },
        ],
      },
      litellm_params: {
        custom_llm_provider: "langgraph",
        api_base: "https://lg.example.com",
        assistant_id: "asst_1",
        api_key: "secret-value",
        model: "langgraph/asst_1",
      },
    });
  });

  it("resets to the agent type that was selected before the switch", async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    renderForm();

    await screen.findByLabelText("Agent Name");
    expect(screen.getByLabelText("Version")).toHaveValue("1.0.0");

    await openAgentTypeMenu(user);
    await user.click(await screen.findByText("Custom / Other"));
    await screen.findByPlaceholderText("e.g. my-custom-agent");

    await selectAgentType(user, "A2A Agent");

    expect(await screen.findByLabelText("Version")).toHaveValue("");
  });

  it("sends entitlements and rate limits gathered on the later steps", async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    renderForm();

    await user.type(await screen.findByLabelText("Agent Name"), "entitled-agent");
    await user.type(screen.getByLabelText("Display Name"), "Entitled");
    await user.type(screen.getByPlaceholderText("Describe what this agent does..."), "d");
    await user.click(screen.getByRole("button", { name: /^Next/ }));

    await user.type(await screen.findByLabelText("Allowed Models"), "gpt-4o,");
    await user.keyboard("{Escape}");
    await chooseSelectOption(user, screen.getByLabelText("Allowed Agents (Sub-Agents)"), "Sub Agent One");
    await user.keyboard("{Escape}");
    await user.click(screen.getByText(/Configure which models, agents, and MCP tools/));
    await user.click(screen.getByRole("button", { name: /^Next/ }));

    await user.click((await screen.findAllByRole("switch"))[1]);
    await user.type(screen.getByLabelText("TPM Limit"), "1000");
    await user.type(screen.getByLabelText("Session RPM Limit"), "20");
    await user.click(screen.getByRole("button", { name: /^Next/ }));

    await user.click(await screen.findByRole("button", { name: /Create Agent/ }));
    await waitFor(() => expect(networking.createAgentCall).toHaveBeenCalledTimes(1));

    const payload = createdPayload();
    expect(payload.tpm_limit).toBe(1000);
    expect(payload.session_rpm_limit).toBe(20);
    expect(payload.object_permission).toEqual({ models: ["gpt-4o"], agents: ["sub-1"] });
    expect(payload.litellm_params).toEqual({ require_trace_id_on_calls_by_agent: true });
  });

  it("creates a key named after the agent once the agent is created", async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    renderForm();

    await user.type(await screen.findByLabelText("Agent Name"), "keyed-agent");
    await user.type(screen.getByLabelText("Display Name"), "Keyed");
    await user.type(screen.getByPlaceholderText("Describe what this agent does..."), "d");

    await goToLastStepAndCreate(user);

    expect(networking.keyCreateForAgentCall).toHaveBeenCalledWith(
      "tok",
      "agent-1",
      "keyed-agent-key",
      [],
      undefined,
      null,
    );
    expect(await screen.findByText("Agent Created!")).toBeInTheDocument();
    expect(screen.getByText("http://gw.test:4000")).toBeInTheDocument();
    expect(within(screen.getByText("Agent Created!").parentElement!).getByText("created-agent")).toBeInTheDocument();
  });
  it("blocks creation after clearing the existing key and assigns the reselected key", async () => {
    vi.mocked(networking.keyListCall).mockResolvedValue({
      keys: [{ token: "key-maple", key_alias: "Maple key" }],
    });
    const user = userEvent.setup();
    renderForm();
    await user.type(await screen.findByLabelText("Agent Name"), "key-selection-agent");
    await user.type(screen.getByLabelText("Display Name"), "Key selection");
    await user.type(screen.getByPlaceholderText("Describe what this agent does..."), "d");
    for (let step = 0; step < 3; step++) {
      await user.click(screen.getByRole("button", { name: /^Next/ }));
    }
    await user.click(screen.getByRole("radio", { name: "Assign an existing key" }));
    const keySelector = await screen.findByPlaceholderText("Search by key name…");
    await chooseSelectOption(user, keySelector, "Maple key");
    await user.click(screen.getByRole("button", { name: "Clear" }));
    await user.click(screen.getByRole("button", { name: /Create Agent/ }));
    expect(networking.createAgentCall).not.toHaveBeenCalled();
    expect(networking.keyUpdateCall).not.toHaveBeenCalled();
    await chooseSelectOption(user, keySelector, "Maple key");
    await user.click(screen.getByRole("button", { name: /Create Agent/ }));
    await waitFor(() =>
      expect(networking.keyUpdateCall).toHaveBeenCalledWith("tok", {
        key: "key-maple",
        agent_id: "agent-1",
      }),
    );
    expect(networking.createAgentCall).toHaveBeenCalledTimes(1);
  });

  it("shows an admin all five creation steps", () => {
    renderForm();

    const steps = within(screen.getByRole("list", { name: "Agent creation steps" })).getAllByRole("listitem");
    expect(steps).toHaveLength(5);
    expect(steps[1]).toHaveTextContent("Entitlements");
    expect(steps[3]).toHaveTextContent("Agent Management");
  });

  it("offers an admin the kill switch panel", async () => {
    renderForm();

    await screen.findByLabelText("Agent Name");
    expect(screen.getByText("Kill Switch")).toBeInTheDocument();
  });

  const fillAgent = async () => {
    fireEvent.change(await screen.findByLabelText("Agent Name"), { target: { value: "team-agent" } });
    fireEvent.change(screen.getByLabelText("Display Name"), { target: { value: "Team agent" } });
    fireEvent.change(screen.getByPlaceholderText("Describe what this agent does..."), { target: { value: "d" } });
  };

  it.each(["Propose Agent", "Create Agent"])("stops %s if the dataplane changes during validation", async (action) => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    const propose = action === "Propose Agent";
    vi.mocked(networking.proposeAgentChangeCall).mockClear();
    render(
      <AddAgentForm
        visible
        onClose={vi.fn()}
        accessToken="tok"
        onSuccess={vi.fn()}
        teams={[{ team_id: "team-1", team_alias: "Platform" } as Team]}
        proposeMode={propose}
      />,
    );
    await fillAgent();
    for (let step = 0; step < (propose ? 1 : 3); step++) {
      await user.click(await screen.findByRole("button", { name: /^Next/ }));
    }
    const error = vi.spyOn(toast, "error");
    fireEvent.click(await screen.findByRole("button", { name: new RegExp(action) }));
    const otherDataplane = {
      prefix: "/proxy",
      dataplane: "other",
      token: "test-token",
      canRead: true,
      canWrite: true,
      expire: vi.fn(),
    };
    const unregister = registerControlPlaneProxy(otherDataplane);
    try {
      await waitFor(() => expect(error).toHaveBeenCalledWith(expect.stringContaining("The dataplane changed")));
      expect(networking.proposeAgentChangeCall).not.toHaveBeenCalled();
      expect(networking.createAgentCall).not.toHaveBeenCalled();
      expect(networking.keyCreateForAgentCall).not.toHaveBeenCalled();
      expect(networking.keyUpdateCall).not.toHaveBeenCalled();
    } finally {
      unregister();
      error.mockRestore();
    }
  });

  describe("when the user may only propose", () => {
    const platform = { team_id: "team-1", team_alias: "Platform" } as Team;
    const support = { team_id: "team-2", team_alias: "Support" } as Team;
    const setupProposal = (teams: Team[]) => {
      vi.mocked(networking.proposeAgentChangeCall)
        .mockReset()
        .mockResolvedValue({} as never);
      const onSuccess = vi.fn();
      const onClose = vi.fn();
      const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
      const proposalForm = (availableTeams: Team[]) => (
        <AddAgentForm
          visible={true}
          onClose={onClose}
          accessToken="tok"
          onSuccess={onSuccess}
          teams={availableTeams}
          proposeMode
        />
      );
      const { rerender } = render(proposalForm(teams));
      return { user, onSuccess, onClose, updateTeams: (next: Team[]) => rerender(proposalForm(next)) };
    };

    it("does not offer publishing to AI Hub in a proposal", async () => {
      const { user } = setupProposal([platform]);
      await user.click(screen.getByRole("button", { name: /LiteLLM Parameters/ }));
      expect(await screen.findByLabelText("Model (Optional)")).toBeVisible();
      expect(screen.queryByRole("switch", { name: "Make Public" })).not.toBeInTheDocument();
    });

    it("shows teams in browsers without Object.groupBy", async () => {
      const original = Object.getOwnPropertyDescriptor(Object, "groupBy");
      Object.defineProperty(Object, "groupBy", { configurable: true, value: undefined });
      try {
        const { user } = setupProposal([platform, { ...support, team_alias: "Platform" }]);
        await user.click(screen.getByRole("combobox", { name: "Team" }));
        expect(await screen.findByRole("option", { name: "Platform (team-1)" })).toBeVisible();
        expect(screen.getByRole("option", { name: "Platform (team-2)" })).toBeVisible();
      } finally {
        if (original) Object.defineProperty(Object, "groupBy", original);
        else Reflect.deleteProperty(Object, "groupBy");
      }
    });

    it("distinguishes equal team names in the choices, selection and confirmation", async () => {
      const { user, updateTeams } = setupProposal([platform, { ...support, team_alias: "Platform" }]);
      await fillAgent();
      const team = screen.getByRole("combobox", { name: "Team" });
      await user.click(team);
      expect(await screen.findByRole("option", { name: "Platform (team-1)" })).toBeInTheDocument();
      await user.click(screen.getByRole("option", { name: "Platform (team-2)" }));
      expect(team).toHaveTextContent("Platform (team-2)");
      await user.click(screen.getByRole("button", { name: /^Next/ }));
      expect(await screen.findByText("Platform (team-2)")).toBeInTheDocument();
      await user.click(await screen.findByRole("button", { name: /Propose Agent/ }));
      expect(await screen.findByText("Change Proposed")).toBeInTheDocument();
      expect(vi.mocked(networking.proposeAgentChangeCall).mock.calls[0][1].teamId).toBe("team-2");
      updateTeams([platform]);
      expect(screen.getByText("Platform (team-2)")).toBeInTheDocument();
    });

    it("uses team IDs when a custom ID makes two formatted labels identical", async () => {
      const { user } = setupProposal([
        platform,
        { ...support, team_id: "team-1) (team-3", team_alias: "Platform" },
        { ...support, team_id: "team-3", team_alias: "Platform (team-1)" },
      ]);
      await fillAgent();
      await user.click(screen.getByRole("combobox", { name: "Team" }));
      expect(await screen.findByRole("option", { name: "team-1) (team-3" })).toBeVisible();
      await user.click(screen.getByRole("option", { name: "team-3" }));
      await user.click(screen.getByRole("button", { name: /^Next/ }));
      expect(await screen.findByText("team-3")).toBeVisible();
    });

    it("distinguishes a team named like another team's formatted label through confirmation", async () => {
      const { user } = setupProposal([
        platform,
        { ...support, team_alias: "Platform" },
        { ...support, team_id: "team-3", team_alias: "Platform (team-1)" },
      ]);
      await fillAgent();
      await user.click(screen.getByRole("combobox", { name: "Team" }));
      expect(await screen.findByRole("option", { name: "Platform (team-1)" })).toBeVisible();
      const label = "Platform (team-1) (team-3)";
      await user.click(screen.getByRole("option", { name: label }));
      await user.click(screen.getByRole("button", { name: /^Next/ }));
      expect(await screen.findByText(label)).toBeVisible();
      await user.click(screen.getByRole("button", { name: /Propose Agent/ }));
      expect(await screen.findByText("Change Proposed")).toBeVisible();
      expect(screen.getByText(label)).toBeVisible();
      expect(vi.mocked(networking.proposeAgentChangeCall).mock.calls[0][1].teamId).toBe("team-3");
    });

    it.each([
      ["Team unavailable", "Failed to propose agent: Team unavailable"],
      ["", "Failed to propose agent"],
    ])("reports a proposal failure and allows retry after '%s'", async (message, expected) => {
      const { user, onSuccess } = setupProposal([platform]);
      vi.mocked(networking.proposeAgentChangeCall).mockRejectedValueOnce(new Error(message));
      await fillAgent();
      await user.click(screen.getByRole("button", { name: /^Next/ }));
      const error = vi.spyOn(toast, "error");
      try {
        await user.click(await screen.findByRole("button", { name: /Propose Agent/ }));
        await waitFor(() => expect(error).toHaveBeenCalledWith(expected));
        expect(onSuccess).not.toHaveBeenCalled();
        await user.click(screen.getByRole("button", { name: /Propose Agent/ }));
        expect(await screen.findByText("Change Proposed")).toBeVisible();
        expect(onSuccess).toHaveBeenCalledTimes(1);
      } finally {
        error.mockRestore();
      }
    });

    it("does not submit when the second click on Next lands on Propose Agent", async () => {
      const { user } = setupProposal([platform]);
      await fillAgent();
      await user.click(screen.getByRole("button", { name: /^Next/ }));
      const submit = await screen.findByRole("button", { name: /Propose Agent/ });
      await act(async () => {
        fireEvent.click(submit, { detail: 2 });
      });
      expect(networking.proposeAgentChangeCall).not.toHaveBeenCalled();
      await user.click(submit);
      expect(await screen.findByText("Change Proposed")).toBeVisible();
      expect(networking.proposeAgentChangeCall).toHaveBeenCalledOnce();
    });

    it("prevents dismissal and team changes while the proposal is pending", async () => {
      const { user, onClose } = setupProposal([platform, support]);
      const pending = Promise.withResolvers<networking.ChangeRequest>();
      vi.mocked(networking.proposeAgentChangeCall).mockReturnValueOnce(pending.promise);
      await fillAgent();
      await chooseSelectOption(user, screen.getByRole("combobox", { name: "Team" }), "Support");
      await user.click(screen.getByRole("button", { name: /^Next/ }));
      await user.click(await screen.findByRole("button", { name: /Propose Agent/ }));
      await waitFor(() => expect(networking.proposeAgentChangeCall).toHaveBeenCalledTimes(1));
      const back = screen.getByRole("button", { name: /Back/ });
      const cancel = screen.getByRole("button", { name: "Cancel" });
      expect(back).toBeDisabled();
      expect(cancel).toBeDisabled();
      await user.keyboard("{Escape}");
      expect(onClose).not.toHaveBeenCalled();
      pending.reject(new Error("Team unavailable"));
      await waitFor(() => expect(back).toBeEnabled());
      expect(cancel).toBeEnabled();
      await user.click(back);
      expect(await screen.findByRole("combobox", { name: "Team" })).toHaveTextContent("Support");
    });

    it.each([0, 7])("revises the existing agent at reviewed version %i", async (madeFrom) => {
      vi.mocked(networking.proposeAgentChangeCall)
        .mockReset()
        .mockResolvedValue({} as never);
      const revision: networking.ChangeRequest = {
        id: "cr-1",
        resource_type: "agent",
        resource_id: "agent-1",
        made_from: madeFrom,
        is_create: false,
        out_of_date: false,
        status: "rejected",
        version: null,
        config: { agent_name: "old-name" },
        live_config: { agent_name: "old-name", litellm_params: { model: "untouched" } },
        team_id: "team-1",
        created_by: "alice",
        decided_by: "reviewer",
        note: null,
        created_at: "2026-12-01T10:00:00Z",
        decided_at: "2026-12-01T11:00:00Z",
      };
      const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
      render(
        <AddAgentForm
          visible
          onClose={vi.fn()}
          accessToken="tok"
          revision={revision}
          onSuccess={vi.fn()}
          teams={[platform]}
          proposeMode
        />,
      );
      await fillAgent();
      await user.click(screen.getByRole("button", { name: /^Next/ }));
      await user.click(await screen.findByRole("button", { name: /Propose Agent/ }));

      await waitFor(() => expect(networking.proposeAgentChangeCall).toHaveBeenCalledTimes(1));
      const expected = {
        resourceId: "agent-1",
        expectedVersion: madeFrom,
        teamId: "team-1",
        change: { agent_name: "team-agent", agent_card_patch: { name: "Team agent", description: "d" } },
      };
      expect(vi.mocked(networking.proposeAgentChangeCall).mock.calls[0][1]).toEqual(expected);
    });

    it("keeps the only team selected when switching agent types", async () => {
      const { user } = setupProposal([platform]);
      const team = await screen.findByRole("combobox", { name: "Team" });
      expect(team).toHaveTextContent("Platform");
      await selectAgentType(user, "Custom / Other");
      expect(screen.getByRole("combobox", { name: "Team" })).toHaveTextContent("Platform");
      fireEvent.change(screen.getByLabelText("Agent Name"), { target: { value: "custom-agent" } });
      fireEvent.change(screen.getByLabelText("Description"), { target: { value: "Custom assistant" } });
      await user.click(screen.getByRole("button", { name: /^Next/ }));
      await user.click(await screen.findByRole("button", { name: /Propose Agent/ }));
      expect(await screen.findByText("Change Proposed")).toBeInTheDocument();
      expect(vi.mocked(networking.proposeAgentChangeCall).mock.calls[0][1].teamId).toBe("team-1");
    });

    it("clears a missing team error when a refresh leaves one team", async () => {
      const { user, updateTeams } = setupProposal([platform, support]);
      await fillAgent();
      await user.click(screen.getByRole("button", { name: /^Next/ }));
      const team = screen.getByRole("combobox", { name: "Team" });
      await waitFor(() => expect(team).toBeInvalid());
      updateTeams([support]);
      await waitFor(() => expect(team).toBeValid());
      expect(team).toHaveTextContent("Support");
    });

    it("returns to Configure if the selected team disappears during Governance", async () => {
      const { user, updateTeams } = setupProposal([platform]);
      await fillAgent();
      await user.click(screen.getByRole("button", { name: /^Next/ }));
      updateTeams([support]);
      await user.click(await screen.findByRole("button", { name: /Propose Agent/ }));
      expect(await screen.findByRole("combobox", { name: "Team" })).toHaveTextContent("Support");
      expect(networking.proposeAgentChangeCall).not.toHaveBeenCalled();
      await user.click(screen.getByRole("button", { name: /^Next/ }));
      expect(await screen.findByText("Support")).toBeInTheDocument();
      await user.click(await screen.findByRole("button", { name: /Propose Agent/ }));
      await waitFor(() => expect(networking.proposeAgentChangeCall).toHaveBeenCalledTimes(1));
      expect(vi.mocked(networking.proposeAgentChangeCall).mock.calls[0][1].teamId).toBe("team-2");
      expect(screen.getByText("Support")).toBeInTheDocument();
    });

    it("numbers only the steps a member visits and tracks the current step in both directions", async () => {
      const { user } = setupProposal([platform]);
      await fillAgent();
      const steps = screen.getByRole("list", { name: /Agent .* steps/ });
      const getCurrentStep = () => within(steps).getByRole("listitem", { current: "step" });
      expect(within(steps).getAllByRole("listitem")).toHaveLength(3);
      expect(steps).toHaveAccessibleName("Agent proposal steps");
      expect(getCurrentStep()).toHaveTextContent(/^1\s*Configure$/);

      await user.click(screen.getByRole("button", { name: /^Next/ }));
      expect(getCurrentStep()).toHaveTextContent(/^2\s*Governance$/);
      await user.click(screen.getByRole("button", { name: /Back/ }));
      expect(getCurrentStep()).toHaveTextContent(/^1\s*Configure$/);
      await user.click(screen.getByRole("button", { name: /^Next/ }));
      await user.click(screen.getByRole("button", { name: /Propose Agent/ }));
      expect(getCurrentStep()).toHaveTextContent(/^3\s*Ready$/);
    });

    it("proposes the agent for the team they belong to, without the entitlement and key steps", async () => {
      const { user, onSuccess } = setupProposal([platform]);

      await fillAgent();
      expect(screen.queryByText("Discover from agent URL")).not.toBeInTheDocument();
      expect(screen.queryByLabelText("Identity Provider")).not.toBeInTheDocument();
      await user.click(await panel(/Capabilities/));
      expect(screen.getByRole("switch", { name: "Streaming" })).toBeInTheDocument();
      expect(screen.queryByRole("switch", { name: "Push Notifications" })).not.toBeInTheDocument();
      expect(screen.queryByRole("switch", { name: "State Transition History" })).not.toBeInTheDocument();
      await user.click(screen.getByRole("button", { name: /^Next/ }));
      await user.click(await screen.findByRole("button", { name: /Propose Agent/ }));

      await waitFor(() => expect(networking.proposeAgentChangeCall).toHaveBeenCalledTimes(1));
      const [token, proposal] = vi.mocked(networking.proposeAgentChangeCall).mock.calls[0];
      expect(token).toBe("tok");
      expect(proposal.teamId).toBe("team-1");
      expect(proposal.resourceId).toBeUndefined();
      if (proposal.change === null) throw new Error("Expected a new agent proposal");
      expect(proposal.change.agent_name).toBe("team-agent");
      expect(Object.keys(proposal.change).filter((key) => !PROPOSABLE_FIELDS.some((field) => field === key))).toEqual(
        [],
      );
      expect(networking.createAgentCall).not.toHaveBeenCalled();
      expect(networking.keyCreateForAgentCall).not.toHaveBeenCalled();
      expect(await screen.findByText("Change Proposed")).toBeInTheDocument();
      expect(screen.getByText("Platform")).toBeInTheDocument();
      expect(
        screen.getByText(
          "An admin will review it before it goes live. Your team or API key may still need an access grant.",
        ),
      ).toBeInTheDocument();
      expect(onSuccess).toHaveBeenCalledTimes(1);
    });

    it("makes a member of several teams choose the team before the proposal can go", async () => {
      const { user } = setupProposal([platform, support]);

      await fillAgent();
      await user.click(screen.getByRole("button", { name: /^Next/ }));
      expect(await screen.findByText("Choose the team you are proposing for")).toBeInTheDocument();
      expect(screen.queryByRole("button", { name: /Propose Agent/ })).not.toBeInTheDocument();

      const team = screen.getByRole("combobox", { name: "Team" });
      expect(team).toBeInvalid();
      await chooseSelectOption(user, team, "Support");
      await waitFor(() => expect(team).toBeValid());
      expect(screen.queryByText("Choose the team you are proposing for")).not.toBeInTheDocument();
      await user.click(screen.getByRole("button", { name: /^Next/ }));
      await user.click(await screen.findByRole("button", { name: /Propose Agent/ }));

      await waitFor(() => expect(networking.proposeAgentChangeCall).toHaveBeenCalledTimes(1));
      expect(vi.mocked(networking.proposeAgentChangeCall).mock.calls[0][1].teamId).toBe("team-2");
      expect(await screen.findByText("Support")).toBeInTheDocument();
    });

    it("offers a team member only the agent types a team may propose", async () => {
      const { user } = setupProposal([platform]);
      await screen.findByLabelText("Agent Name");

      await openAgentTypeMenu(user);

      expect(await screen.findByRole("option", { name: /A2A Agent/ })).toBeInTheDocument();
      expect(screen.getByRole("option", { name: /Custom \/ Other/ })).toBeInTheDocument();
      expect(screen.queryByRole("option", { name: /LangGraph/ })).not.toBeInTheDocument();
    });

    it("shows a team member no rate limits on the governance step", async () => {
      const { user } = setupProposal([platform]);

      await fillAgent();
      await user.click(screen.getByRole("button", { name: /^Next/ }));

      expect(await screen.findByRole("button", { name: /Propose Agent/ })).toBeInTheDocument();
      expect(screen.getByLabelText("Max Iterations")).toBeInTheDocument();
      expect(screen.queryByText("Agent Rate Limits")).not.toBeInTheDocument();
      expect(screen.queryByText("Per-Session Rate Limits")).not.toBeInTheDocument();
      expect(screen.queryByLabelText("TPM Limit")).not.toBeInTheDocument();
    });

    it("hides the kill switch panel, which only an admin sets", async () => {
      setupProposal([platform]);

      await screen.findByLabelText("Agent Name");
      expect(screen.queryByText("Kill Switch")).not.toBeInTheDocument();
    });
  });
});
