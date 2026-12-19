import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import type { DiscoverableMCPServer } from "@/components/mcp_tools/types";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import * as networking from "@/components/networking";
import { setToken } from "@/utils/mcpTokenStore";
import CreateMCPServer from "./CreateMCPServer";
import { selectOption } from "./testUtils";

vi.mock("@/components/networking", () => ({
  createMCPServer: vi.fn(),
  fetchOpenAPIRegistry: vi.fn().mockResolvedValue({ apis: [] }),
  registerMCPServer: vi.fn(),
  storeMCPOAuthUserCredential: vi.fn().mockResolvedValue({}),
  testMCPToolsListRequest: vi.fn().mockResolvedValue({ tools: [], error: null }),
}));

vi.mock("@/utils/mcpTokenStore", () => ({
  setToken: vi.fn(),
}));

vi.mock("./OpenAPIQuickPicker", () => ({
  default: () => null,
}));

// Mutable holder so individual tests can simulate "Authorize & Fetch" having
// produced a token before submit, and inspect the reset wiring.
const oauthHook = vi.hoisted(() => ({
  tokenResponse: null as Record<string, unknown> | null,
  reset: vi.fn(),
  start: vi.fn(),
  onTokenReceived: null as
    | ((
        token: Record<string, unknown> | null,
        registeredClient?: { client_id: string; client_secret?: string },
      ) => void)
    | null,
  getCredentials: null as (() => Record<string, unknown> | undefined) | null,
  getTemporaryPayload: null as (() => Record<string, unknown> | null) | null,
}));
vi.mock("@/hooks/useMcpOAuthFlow", () => ({
  useMcpOAuthFlow: (opts: {
    onTokenReceived: (
      token: Record<string, unknown> | null,
      registeredClient?: { client_id: string; client_secret?: string },
    ) => void;
    getCredentials?: () => Record<string, unknown> | undefined;
    getTemporaryPayload?: () => Record<string, unknown> | null;
  }) => {
    oauthHook.onTokenReceived = opts.onTokenReceived;
    oauthHook.getCredentials = opts.getCredentials ?? null;
    oauthHook.getTemporaryPayload = opts.getTemporaryPayload ?? null;
    return {
      startOAuthFlow: oauthHook.start,
      status: "idle",
      error: null,
      tokenResponse: oauthHook.tokenResponse,
      reset: oauthHook.reset,
    };
  },
}));

vi.mock("./mcp_server_cost_config", () => ({
  default: () => <div data-testid="mcp-cost-config" />,
}));

vi.mock("./MCPPermissionManagement", () => ({
  default: () => <div data-testid="mcp-permissions" />,
}));

vi.mock("./mcp_tool_configuration", () => ({
  default: ({
    onAllowedToolsChange,
    onToolAllowlistInteraction,
  }: {
    onAllowedToolsChange?: (tools: string[]) => void;
    onToolAllowlistInteraction?: () => void;
  }) => (
    <div data-testid="mcp-tool-config">
      <button
        type="button"
        onClick={() => {
          onToolAllowlistInteraction?.();
          onAllowedToolsChange?.([]);
        }}
      >
        Disable all tools
      </button>
    </div>
  ),
}));

vi.mock("./mcp_connection_status", () => ({
  default: ({ tools }: { tools?: any[] }) => (
    <div data-testid="mcp-connection-status" data-tool-count={tools?.length ?? 0} />
  ),
}));

const defaultProps = {
  userRole: "Admin",
  accessToken: "test-token",
  onCreateSuccess: vi.fn(),
  isModalVisible: true,
  setModalVisible: vi.fn(),
  availableAccessGroups: ["group-a", "group-b"],
};

/** Helper: get the server_name input by its Ant Form id */
const getServerNameInput = () => document.getElementById("server_name") as HTMLInputElement;

describe("CreateMCPServer", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    oauthHook.tokenResponse = null;
    oauthHook.onTokenReceived = null;
  });

  it("should render the modal with title when visible", () => {
    render(<CreateMCPServer {...defaultProps} />);

    expect(screen.getByText("Add New MCP Server")).toBeInTheDocument();
  });

  // The modal DOES render for a non-admin; it retitles and routes the submit to the review endpoint.
  // The assertion this replaced only checked that the admin title was absent, which passed for the
  // wrong reason and left the whole non-admin submission path uncovered.
  it("routes a non-admin submission to the review endpoint instead of creating the server", async () => {
    render(<CreateMCPServer {...defaultProps} userRole="Internal User" />);

    expect(screen.getByText("Submit MCP Server for Review")).toBeInTheDocument();
    expect(screen.queryByText("Add New MCP Server")).not.toBeInTheDocument();

    await selectOption("Transport Type", "Streamable HTTP");
    await waitFor(() => {
      expect(screen.getByPlaceholderText("https://your-mcp-server.com")).toBeInTheDocument();
    });
    await act(async () => {
      fireEvent.change(getServerNameInput(), { target: { value: "Submitted_Server" } });
    });
    await act(async () => {
      fireEvent.change(screen.getByPlaceholderText("https://your-mcp-server.com"), {
        target: { value: "https://example.com/mcp" },
      });
    });
    await selectOption("Authentication", "None");

    vi.mocked(networking.registerMCPServer).mockResolvedValue({
      server_id: "submitted-1",
      server_name: "Submitted_Server",
      alias: "Submitted_Server",
      url: "https://example.com/mcp",
      transport: "http",
      auth_type: "none",
      created_at: "2024-01-01T00:00:00Z",
      created_by: "user-1",
      updated_at: "2024-01-01T00:00:00Z",
      updated_by: "user-1",
    });

    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: /Submit MCP Server$/ }));
    });

    await waitFor(() => expect(networking.registerMCPServer).toHaveBeenCalledTimes(1));
    expect(networking.createMCPServer).not.toHaveBeenCalled();
  });

  it("should show transport type options", async () => {
    render(<CreateMCPServer {...defaultProps} />);

    await selectOption("Transport Type", "Streamable HTTP");

    // Verify the option was applied by checking the URL field appears
    await waitFor(() => {
      expect(screen.getByPlaceholderText("https://your-mcp-server.com")).toBeInTheDocument();
    });
  });

  describe("when HTTP transport is selected", () => {
    async function selectHttpTransport() {
      render(<CreateMCPServer {...defaultProps} />);
      await selectOption("Transport Type", "Streamable HTTP");

      // Wait for URL field to appear (confirms transport was set)
      await waitFor(() => {
        expect(screen.getByPlaceholderText("https://your-mcp-server.com")).toBeInTheDocument();
      });
    }

    it("should show URL field after selecting HTTP transport", async () => {
      await selectHttpTransport();

      expect(screen.getByPlaceholderText("https://your-mcp-server.com")).toBeInTheDocument();
    });

    it("should show auth type dropdown after selecting HTTP transport", async () => {
      await selectHttpTransport();

      expect(screen.getByText("Authentication")).toBeInTheDocument();
    });

    it("should show auth value field when API Key auth type is selected", async () => {
      await selectHttpTransport();

      await selectOption("Authentication", "API Key");

      await waitFor(() => {
        expect(screen.getByText("Authentication Value")).toBeInTheDocument();
      });
    });

    it("should warn that LiteLLM auth is disabled when True Passthrough is selected", async () => {
      await selectHttpTransport();

      await selectOption("Authentication", "True Pass-Through (no LiteLLM auth)");

      await waitFor(() => {
        expect(
          screen.getByText("True Pass-Through disables LiteLLM authentication for this server"),
        ).toBeInTheDocument();
      });
    });

    it("should not show the True Passthrough warning when OAuth Delegate is selected", async () => {
      await selectHttpTransport();

      await selectOption("Authentication", "OAuth Delegate (client-supplied upstream token)");

      await waitFor(() => {
        expect(screen.getAllByText("OAuth Delegate (client-supplied upstream token)").length).toBeGreaterThan(0);
      });
      expect(
        screen.queryByText("True Pass-Through disables LiteLLM authentication for this server"),
      ).not.toBeInTheDocument();
    });

    it.each([["True Pass-Through (no LiteLLM auth)"], ["OAuth Delegate (client-supplied upstream token)"]])(
      "should show the browser-only authorize section when %s is selected",
      async (optionLabel) => {
        await selectHttpTransport();

        await selectOption("Authentication", optionLabel);

        await waitFor(() => {
          expect(screen.getByRole("button", { name: "Authorize & Fetch Tools (browser-only)" })).toBeInTheDocument();
        });
        expect(screen.getByText("OAuth Client ID (optional)")).toBeInTheDocument();
        expect(screen.getByText("OAuth Client Secret (optional)")).toBeInTheDocument();
      },
    );

    it("should not show the browser-only authorize section for API Key auth", async () => {
      await selectHttpTransport();

      await selectOption("Authentication", "API Key");

      await waitFor(() => {
        expect(screen.getByText("Authentication Value")).toBeInTheDocument();
      });
      expect(screen.queryByRole("button", { name: "Authorize & Fetch Tools (browser-only)" })).not.toBeInTheDocument();
    });

    it("should not require auth value when creating a server with API Key auth type", async () => {
      await selectHttpTransport();

      const user = userEvent.setup({ delay: null });

      // Fill in server name (use id to avoid duplicate placeholder)
      const nameInput = getServerNameInput();
      fireEvent.change(nameInput, { target: { value: "Test_Server" } });

      // Fill in URL
      const urlInput = screen.getByPlaceholderText("https://your-mcp-server.com");
      fireEvent.change(urlInput, { target: { value: "https://example.com/mcp" } });

      // Select API Key auth type
      await selectOption("Authentication", "API Key");

      await waitFor(() => {
        expect(screen.getByText("Authentication Value")).toBeInTheDocument();
      });

      // Leave auth value empty and submit
      vi.mocked(networking.createMCPServer).mockResolvedValue({
        server_id: "new-server-1",
        server_name: "Test_Server",
        alias: "Test_Server",
        url: "https://example.com/mcp",
        transport: "http",
        auth_type: "api_key",
        created_at: "2024-01-01T00:00:00Z",
        created_by: "user-1",
        updated_at: "2024-01-01T00:00:00Z",
        updated_by: "user-1",
      });

      const submitButton = screen.getByRole("button", { name: "Add MCP Server" });
      await act(async () => {
        fireEvent.click(submitButton);
      });

      // The form should submit without validation error on auth_value
      await waitFor(() => {
        expect(networking.createMCPServer).toHaveBeenCalledTimes(1);
      });
    });

    it("should not require auth value when creating a server with Bearer Token auth type", async () => {
      await selectHttpTransport();

      const user = userEvent.setup({ delay: null });

      const nameInput = getServerNameInput();
      fireEvent.change(nameInput, { target: { value: "Test_Server" } });

      const urlInput = screen.getByPlaceholderText("https://your-mcp-server.com");
      fireEvent.change(urlInput, { target: { value: "https://example.com/mcp" } });

      await selectOption("Authentication", "Bearer Token");

      await waitFor(() => {
        expect(screen.getByText("Authentication Value")).toBeInTheDocument();
      });

      // Leave auth value empty and submit
      vi.mocked(networking.createMCPServer).mockResolvedValue({
        server_id: "new-server-1",
        server_name: "Test_Server",
        alias: "Test_Server",
        url: "https://example.com/mcp",
        transport: "http",
        auth_type: "bearer_token",
        created_at: "2024-01-01T00:00:00Z",
        created_by: "user-1",
        updated_at: "2024-01-01T00:00:00Z",
        updated_by: "user-1",
      });

      const submitButton = screen.getByRole("button", { name: "Add MCP Server" });
      await act(async () => {
        fireEvent.click(submitButton);
      });

      await waitFor(() => {
        expect(networking.createMCPServer).toHaveBeenCalledTimes(1);
      });
    });

    it("should successfully create a server when auth value is provided", async () => {
      await selectHttpTransport();

      const user = userEvent.setup({ delay: null });

      const nameInput = getServerNameInput();
      fireEvent.change(nameInput, { target: { value: "My_Server" } });

      const urlInput = screen.getByPlaceholderText("https://your-mcp-server.com");
      fireEvent.change(urlInput, { target: { value: "https://example.com/mcp" } });

      await selectOption("Authentication", "API Key");

      await waitFor(() => {
        expect(screen.getByText("Authentication Value")).toBeInTheDocument();
      });

      // Fill in auth value
      const authInput = screen.getByPlaceholderText("Enter token or secret");
      fireEvent.change(authInput, { target: { value: "my-secret-key" } });

      vi.mocked(networking.createMCPServer).mockResolvedValue({
        server_id: "new-server-1",
        server_name: "My_Server",
        alias: "My_Server",
        url: "https://example.com/mcp",
        transport: "http",
        auth_type: "api_key",
        created_at: "2024-01-01T00:00:00Z",
        created_by: "user-1",
        updated_at: "2024-01-01T00:00:00Z",
        updated_by: "user-1",
      });

      const submitButton = screen.getByRole("button", { name: "Add MCP Server" });
      await act(async () => {
        fireEvent.click(submitButton);
      });

      await waitFor(() => {
        expect(networking.createMCPServer).toHaveBeenCalledTimes(1);
      });

      const [token, payload] = vi.mocked(networking.createMCPServer).mock.calls[0];
      expect(token).toBe("test-token");
      expect(payload.credentials).toEqual({ auth_value: "my-secret-key" });
    });

    it("creates an Authorization (raw header) server with the header value sent verbatim", async () => {
      await selectHttpTransport();

      fireEvent.change(getServerNameInput(), { target: { value: "Raw_Auth_Server" } });
      fireEvent.change(screen.getByPlaceholderText("https://your-mcp-server.com"), {
        target: { value: "https://example.com/mcp" },
      });

      await selectOption("Authentication", "Authorization (raw header)");

      fireEvent.change(await screen.findByPlaceholderText("Enter token or secret"), {
        target: { value: "ApiKey raw-key-123" },
      });

      vi.mocked(networking.createMCPServer).mockResolvedValue({
        server_id: "new-server-2",
        server_name: "Raw_Auth_Server",
        alias: "Raw_Auth_Server",
        url: "https://example.com/mcp",
        transport: "http",
        auth_type: "authorization",
        created_at: "2024-01-01T00:00:00Z",
        created_by: "user-1",
        updated_at: "2024-01-01T00:00:00Z",
        updated_by: "user-1",
      });

      await act(async () => {
        fireEvent.click(screen.getByRole("button", { name: "Add MCP Server" }));
      });

      await waitFor(() => {
        expect(networking.createMCPServer).toHaveBeenCalledTimes(1);
      });

      const [, payload] = vi.mocked(networking.createMCPServer).mock.calls[0];
      expect(payload.auth_type).toBe("authorization");
      expect(payload.credentials).toEqual({ auth_value: "ApiKey raw-key-123" });
    });

    it("does not write the browser-authorized token into form.credentials for true_passthrough", async () => {
      await selectHttpTransport();

      const user = userEvent.setup({ delay: null });
      fireEvent.change(getServerNameInput(), { target: { value: "PT_Server" } });
      fireEvent.change(screen.getByPlaceholderText("https://your-mcp-server.com"), {
        target: { value: "https://example.com/mcp" },
      });

      await selectOption("Authentication", "True Pass-Through (no LiteLLM auth)");

      // Simulate the browser Authorize & Fetch flow handing back an upstream token.
      await waitFor(() => expect(oauthHook.onTokenReceived).toBeTruthy());
      await act(async () => {
        oauthHook.onTokenReceived!({ access_token: "upstream-tok", token_type: "Bearer" }, undefined);
      });

      // For a browser-only mode the token must never land in form.credentials, which the OAuth flow's
      // getCredentials reads for preview requests and the redirect-persist cache serializes. Without
      // the guard, onTokenReceived writes it here and this returns { access_token: "upstream-tok" }.
      const credentials = oauthHook.getCredentials?.() ?? {};
      expect(credentials.access_token).toBeUndefined();
    });

    it.each([
      ["true_passthrough", "True Pass-Through (no LiteLLM auth)"],
      ["oauth_delegate", "OAuth Delegate (client-supplied upstream token)"],
    ])("persists only tool config on create for %s; the token stays browser-held", async (_authType, optionLabel) => {
      oauthHook.tokenResponse = { access_token: "upstream-tok", token_type: "Bearer" };
      await selectHttpTransport();

      const user = userEvent.setup({ delay: null });
      fireEvent.change(getServerNameInput(), { target: { value: "CF_Server" } });
      fireEvent.change(screen.getByPlaceholderText("https://your-mcp-server.com"), {
        target: { value: "https://example.com/mcp" },
      });

      await selectOption("Authentication", optionLabel);

      await waitFor(() => expect(oauthHook.onTokenReceived).toBeTruthy());
      await act(async () => {
        oauthHook.onTokenReceived!({ access_token: "upstream-tok", token_type: "Bearer" }, undefined);
      });

      fireEvent.click(screen.getByRole("button", { name: "Disable all tools" }));

      // Previewing and configuring must stay stateless: nothing is persisted anywhere (server row,
      // per-user DB credential, sessionStorage) until the admin submits.
      expect(networking.createMCPServer).not.toHaveBeenCalled();
      expect(networking.storeMCPOAuthUserCredential).not.toHaveBeenCalled();
      expect(setToken).not.toHaveBeenCalled();

      const createdServer = {
        server_id: "new-cf-server",
        server_name: "CF_Server",
        alias: "CF_Server",
        url: "https://example.com/mcp",
        transport: "http",
        auth_type: _authType,
        created_at: "2024-01-01T00:00:00Z",
        created_by: "user-1",
        updated_at: "2024-01-01T00:00:00Z",
        updated_by: "user-1",
      };
      vi.mocked(networking.createMCPServer).mockResolvedValue(createdServer);

      const submitButton = screen.getByRole("button", { name: "Add MCP Server" });
      await act(async () => {
        fireEvent.click(submitButton);
      });

      await waitFor(() => expect(networking.createMCPServer).toHaveBeenCalledTimes(1));
      const [, payload] = vi.mocked(networking.createMCPServer).mock.calls[0];

      // Only the tool configuration persists on the server row; the upstream token appears nowhere
      // in the create payload and no per-user DB credential is written. The token is committed to
      // sessionStorage only, keyed to the created server.
      expect(payload.allowed_tools).toEqual([]);
      expect(payload.credentials).toBeUndefined();
      expect(JSON.stringify(payload)).not.toContain("upstream-tok");
      expect(networking.storeMCPOAuthUserCredential).not.toHaveBeenCalled();
      expect(setToken).toHaveBeenCalledWith(
        "new-cf-server",
        expect.objectContaining({ access_token: "upstream-tok" }),
        undefined,
      );
    });

    it.each([
      ["true_passthrough", "True Pass-Through (no LiteLLM auth)"],
      ["oauth_delegate", "OAuth Delegate (client-supplied upstream token)"],
    ])(
      "persists admin-entered OAuth app credentials on create for %s while the token stays browser-held",
      async (_authType, optionLabel) => {
        oauthHook.tokenResponse = { access_token: "upstream-tok", token_type: "Bearer" };
        await selectHttpTransport();

        const user = userEvent.setup({ delay: null });
        fireEvent.change(getServerNameInput(), { target: { value: "CF_App_Server" } });
        fireEvent.change(screen.getByPlaceholderText("https://your-mcp-server.com"), {
          target: { value: "https://example.com/mcp" },
        });

        await selectOption("Authentication", optionLabel);

        // Admin declares the org's pre-registered upstream app; unlike the browser-authorized
        // token, this is config and must survive onto the server row so internal users'
        // Tools-page Authorize relays through it (required for non-DCR upstreams like Slack).
        fireEvent.change(screen.getByPlaceholderText("Leave blank to use dynamic client registration"), {
          target: { value: "org-app-client-id" },
        });
        fireEvent.change(screen.getByPlaceholderText("Leave blank for public clients / PKCE"), {
          target: { value: "org-app-secret" },
        });

        await waitFor(() => expect(oauthHook.onTokenReceived).toBeTruthy());
        await act(async () => {
          oauthHook.onTokenReceived!({ access_token: "upstream-tok", token_type: "Bearer" }, undefined);
        });

        const createdServer = {
          server_id: "new-cf-app-server",
          server_name: "CF_App_Server",
          alias: "CF_App_Server",
          url: "https://example.com/mcp",
          transport: "http",
          auth_type: _authType,
          created_at: "2024-01-01T00:00:00Z",
          created_by: "user-1",
          updated_at: "2024-01-01T00:00:00Z",
          updated_by: "user-1",
        };
        vi.mocked(networking.createMCPServer).mockResolvedValue(createdServer);

        const submitButton = screen.getByRole("button", { name: "Add MCP Server" });
        await act(async () => {
          fireEvent.click(submitButton);
        });

        await waitFor(() => expect(networking.createMCPServer).toHaveBeenCalledTimes(1));
        const [, payload] = vi.mocked(networking.createMCPServer).mock.calls[0];

        // The declared app persists; the browser-authorized token still appears nowhere in the
        // payload and no per-user DB credential is written.
        expect(payload.credentials).toEqual({
          client_id: "org-app-client-id",
          client_secret: "org-app-secret",
        });
        expect(JSON.stringify(payload)).not.toContain("upstream-tok");
        expect(networking.storeMCPOAuthUserCredential).not.toHaveBeenCalled();
        expect(setToken).toHaveBeenCalledWith(
          "new-cf-app-server",
          expect.objectContaining({ access_token: "upstream-tok" }),
          undefined,
        );
      },
    );

    it("preserves admin-entered app credentials when the URL changes after authorize for true_passthrough", async () => {
      await selectHttpTransport();

      const user = userEvent.setup({ delay: null });
      fireEvent.change(getServerNameInput(), { target: { value: "CF_Keep_Server" } });
      fireEvent.change(screen.getByPlaceholderText("https://your-mcp-server.com"), {
        target: { value: "https://example.com/mcp" },
      });

      await selectOption("Authentication", "True Pass-Through (no LiteLLM auth)");

      fireEvent.change(screen.getByPlaceholderText("Leave blank to use dynamic client registration"), {
        target: { value: "org-app-client-id" },
      });
      fireEvent.change(screen.getByPlaceholderText("Leave blank for public clients / PKCE"), {
        target: { value: "org-app-secret" },
      });

      await waitFor(() => expect(oauthHook.onTokenReceived).toBeTruthy());
      await act(async () => {
        oauthHook.onTokenReceived!({ access_token: "upstream-tok", token_type: "Bearer" }, undefined);
      });

      // Editing the URL after authorize invalidates the held token (identity change), but the
      // declared app is config, not minted material: it must survive the invalidation instead of
      // being silently reset, or the server would persist without the configured app.
      await act(async () => {
        fireEvent.change(screen.getByPlaceholderText("https://your-mcp-server.com"), {
          target: { value: "https://other.example.com/mcp" },
        });
      });

      const keptAppServer = {
        server_id: "kept-app-server",
        server_name: "CF_Keep_Server",
        alias: "CF_Keep_Server",
        url: "https://other.example.com/mcp",
        transport: "http",
        auth_type: "true_passthrough",
        created_at: "2024-01-01T00:00:00Z",
        created_by: "user-1",
        updated_at: "2024-01-01T00:00:00Z",
        updated_by: "user-1",
      };
      vi.mocked(networking.createMCPServer).mockResolvedValue(keptAppServer);

      await act(async () => {
        fireEvent.click(screen.getByRole("button", { name: "Add MCP Server" }));
      });

      await waitFor(() => expect(networking.createMCPServer).toHaveBeenCalledTimes(1));
      const [, payload] = vi.mocked(networking.createMCPServer).mock.calls[0];
      expect(payload.url).toBe("https://other.example.com/mcp");
      expect(payload.credentials).toEqual({
        client_id: "org-app-client-id",
        client_secret: "org-app-secret",
      });
      expect(JSON.stringify(payload)).not.toContain("upstream-tok");
    });

    it("wipes oauth2-minted credentials when the auth type switches to a client-forwarded mode", async () => {
      await selectHttpTransport();

      const user = userEvent.setup({ delay: null });
      fireEvent.change(getServerNameInput(), { target: { value: "Switch_Server" } });
      fireEvent.change(screen.getByPlaceholderText("https://your-mcp-server.com"), {
        target: { value: "https://example.com/mcp" },
      });

      await selectOption("Authentication", "OAuth");

      // The oauth2 onTokenReceived branch writes the fetched token AND the DCR client into
      // form.credentials; both are minted for the oauth2 identity.
      await waitFor(() => expect(oauthHook.onTokenReceived).toBeTruthy());
      await act(async () => {
        oauthHook.onTokenReceived!(
          { access_token: "oauth2-minted-tok", refresh_token: "oauth2-minted-refresh", token_type: "Bearer" },
          { client_id: "dcr-minted-client", client_secret: "dcr-minted-secret" },
        );
      });

      // Switching into a client-forwarded mode changes the identity with auth_type in the changed
      // values, so the preserve carve-out must NOT apply: the minted material would otherwise ride
      // into a mode that now persists credentials onto the server row.
      await selectOption("Authentication", "True Pass-Through (no LiteLLM auth)");

      const switchedServer = {
        server_id: "switched-server",
        server_name: "Switch_Server",
        alias: "Switch_Server",
        url: "https://example.com/mcp",
        transport: "http",
        auth_type: "true_passthrough",
        created_at: "2024-01-01T00:00:00Z",
        created_by: "user-1",
        updated_at: "2024-01-01T00:00:00Z",
        updated_by: "user-1",
      };
      vi.mocked(networking.createMCPServer).mockResolvedValue(switchedServer);

      await act(async () => {
        fireEvent.click(screen.getByRole("button", { name: "Add MCP Server" }));
      });

      await waitFor(() => expect(networking.createMCPServer).toHaveBeenCalledTimes(1));
      const [, payload] = vi.mocked(networking.createMCPServer).mock.calls[0];
      expect(payload.credentials).toBeUndefined();
      expect(JSON.stringify(payload)).not.toContain("dcr-minted-client");
      expect(JSON.stringify(payload)).not.toContain("oauth2-minted-tok");
    });

    it("keeps the DCR-minted client out of form.credentials but reuses it via getCredentials", async () => {
      await selectHttpTransport();
      const user = userEvent.setup({ delay: null });
      fireEvent.change(getServerNameInput(), { target: { value: "DCR_Server" } });
      fireEvent.change(screen.getByPlaceholderText("https://your-mcp-server.com"), {
        target: { value: "https://example.com/mcp" },
      });
      await selectOption("Authentication", "OAuth");

      await waitFor(() => expect(oauthHook.onTokenReceived).toBeTruthy());
      await act(async () => {
        oauthHook.onTokenReceived!(
          { access_token: "oauth2-tok", token_type: "Bearer" },
          { client_id: "dcr-client", client_secret: "dcr-secret" },
        );
      });

      // The DCR client must NOT be in the form store (or it could be collected as a CF server's app),
      // but getCredentials merges it so a re-authorize reuses the registered client instead of re-DCRing.
      expect(oauthHook.getCredentials?.()?.client_id).toBe("dcr-client");
      // getTemporaryPayload must mirror getCredentials for oauth2, or a re-authorize's temp session omits
      // the registered client and useMcpOAuthFlow re-registers instead of reusing it.
      expect(oauthHook.getTemporaryPayload?.()?.credentials).toMatchObject({ client_id: "dcr-client" });
    });

    it("clears the DCR ref and the upstream warning when the modal closes so nothing leaks to the next session", async () => {
      const { rerender } = render(<CreateMCPServer {...defaultProps} />);
      await selectOption("Transport Type", "Streamable HTTP");
      expect(await screen.findByPlaceholderText("https://your-mcp-server.com")).toBeInTheDocument();
      const user = userEvent.setup({ delay: null });
      fireEvent.change(getServerNameInput(), { target: { value: "Leak_Server" } });
      fireEvent.change(screen.getByPlaceholderText("https://your-mcp-server.com"), {
        target: { value: "https://example.com/mcp" },
      });
      await selectOption("Authentication", "OAuth");

      await waitFor(() => expect(oauthHook.onTokenReceived).toBeTruthy());
      await act(async () => {
        oauthHook.onTokenReceived!(
          { access_token: "oauth2-tok", token_type: "Bearer" },
          { client_id: "leak-client", client_secret: "leak-secret" },
        );
      });
      // Ref is held while the modal is open.
      expect(oauthHook.getCredentials?.()?.client_id).toBe("leak-client");

      // A parent dismiss (isModalVisible -> false) that does not route through Cancel/Create must still
      // clear the DCR ref, or the next server's oauth2 submit would carry this server's registered client.
      await act(async () => {
        rerender(<CreateMCPServer {...defaultProps} isModalVisible={false} />);
      });

      expect(oauthHook.getCredentials?.()?.client_id).toBeUndefined();
      expect(oauthHook.getTemporaryPayload?.()?.credentials ?? {}).not.toMatchObject({ client_id: "leak-client" });
    });

    it("persists the DCR client on an oauth2 submit via the ref", async () => {
      await selectHttpTransport();
      const user = userEvent.setup({ delay: null });
      fireEvent.change(getServerNameInput(), { target: { value: "DCR_Submit_Server" } });
      fireEvent.change(screen.getByPlaceholderText("https://your-mcp-server.com"), {
        target: { value: "https://example.com/mcp" },
      });
      await selectOption("Authentication", "OAuth");

      await waitFor(() => expect(oauthHook.onTokenReceived).toBeTruthy());
      await act(async () => {
        oauthHook.onTokenReceived!(
          { access_token: "oauth2-tok", token_type: "Bearer" },
          { client_id: "dcr-client", client_secret: "dcr-secret" },
        );
      });

      const dcrSubmitServer = {
        server_id: "dcr-submit",
        server_name: "DCR_Submit_Server",
        alias: "DCR_Submit_Server",
        url: "https://example.com/mcp",
        transport: "http",
        auth_type: "oauth2",
        created_at: "2024-01-01T00:00:00Z",
        created_by: "user-1",
        updated_at: "2024-01-01T00:00:00Z",
        updated_by: "user-1",
      };
      vi.mocked(networking.createMCPServer).mockResolvedValue(dcrSubmitServer);
      await act(async () => {
        fireEvent.click(screen.getByRole("button", { name: "Add MCP Server" }));
      });

      await waitFor(() => expect(networking.createMCPServer).toHaveBeenCalledTimes(1));
      const [, payload] = vi.mocked(networking.createMCPServer).mock.calls[0];
      expect(payload.credentials.client_id).toBe("dcr-client");
      expect(payload.credentials.client_secret).toBe("dcr-secret");
    });

    // These two tests drive multiple antd auth-type switches; use single-shot fireEvent.change for the
    // text fields (not per-keystroke userEvent.type) and a wider timeout so they do not flake under CI
    // resource contention. The behavior under test is the credential preserve across the switches.
    const fillText = (el: HTMLElement, value: string) => fireEvent.change(el, { target: { value } });

    it("preserves the typed app across a switch between the two client-forwarded modes", async () => {
      await selectHttpTransport();
      fillText(getServerNameInput(), "CF_Switch_Keep");
      fillText(screen.getByPlaceholderText("https://your-mcp-server.com"), "https://example.com/mcp");
      await selectOption("Authentication", "True Pass-Through (no LiteLLM auth)");
      fillText(screen.getByPlaceholderText("Leave blank to use dynamic client registration"), "app-id");
      fillText(screen.getByPlaceholderText("Leave blank for public clients / PKCE"), "app-secret");

      await waitFor(() => expect(oauthHook.onTokenReceived).toBeTruthy());
      await act(async () => {
        oauthHook.onTokenReceived!({ access_token: "cf-tok", token_type: "Bearer" }, undefined);
      });

      await selectOption("Authentication", "OAuth Delegate (client-supplied upstream token)");

      const switched = {
        server_id: "cf-switch-keep",
        server_name: "CF_Switch_Keep",
        alias: "CF_Switch_Keep",
        url: "https://example.com/mcp",
        transport: "http",
        auth_type: "oauth_delegate",
        created_at: "2024-01-01T00:00:00Z",
        created_by: "user-1",
        updated_at: "2024-01-01T00:00:00Z",
        updated_by: "user-1",
      };
      vi.mocked(networking.createMCPServer).mockResolvedValue(switched);
      await act(async () => {
        fireEvent.click(screen.getByRole("button", { name: "Add MCP Server" }));
      });

      await waitFor(() => expect(networking.createMCPServer).toHaveBeenCalledTimes(1));
      const [, payload] = vi.mocked(networking.createMCPServer).mock.calls[0];
      expect(payload.credentials).toEqual({ client_id: "app-id", client_secret: "app-secret" });
    }, 60_000);

    it("preserves the typed app across a client-forwarded -> oauth2 -> client-forwarded round trip", async () => {
      await selectHttpTransport();
      fillText(getServerNameInput(), "CF_Round");
      fillText(screen.getByPlaceholderText("https://your-mcp-server.com"), "https://example.com/mcp");
      await selectOption("Authentication", "True Pass-Through (no LiteLLM auth)");
      fillText(screen.getByPlaceholderText("Leave blank to use dynamic client registration"), "app-id");
      fillText(screen.getByPlaceholderText("Leave blank for public clients / PKCE"), "app-secret");

      await waitFor(() => expect(oauthHook.onTokenReceived).toBeTruthy());
      await act(async () => {
        oauthHook.onTokenReceived!({ access_token: "cf-tok", token_type: "Bearer" }, undefined);
      });

      await selectOption("Authentication", "OAuth");
      await selectOption("Authentication", "True Pass-Through (no LiteLLM auth)");

      const cfRoundServer = {
        server_id: "cf-round",
        server_name: "CF_Round",
        alias: "CF_Round",
        url: "https://example.com/mcp",
        transport: "http",
        auth_type: "true_passthrough",
        created_at: "2024-01-01T00:00:00Z",
        created_by: "user-1",
        updated_at: "2024-01-01T00:00:00Z",
        updated_by: "user-1",
      };
      vi.mocked(networking.createMCPServer).mockResolvedValue(cfRoundServer);
      await act(async () => {
        fireEvent.click(screen.getByRole("button", { name: "Add MCP Server" }));
      });

      await waitFor(() => expect(networking.createMCPServer).toHaveBeenCalledTimes(1));
      const [, payload] = vi.mocked(networking.createMCPServer).mock.calls[0];
      expect(payload.credentials).toEqual({ client_id: "app-id", client_secret: "app-secret" });
    }, 60_000);

    it("keeps the typed app but warns when the URL changes after a client-forwarded authorize", async () => {
      await selectHttpTransport();
      const user = userEvent.setup({ delay: null });
      fireEvent.change(getServerNameInput(), { target: { value: "CF_Warn" } });
      fireEvent.change(screen.getByPlaceholderText("https://your-mcp-server.com"), {
        target: { value: "https://example.com/mcp" },
      });
      await selectOption("Authentication", "True Pass-Through (no LiteLLM auth)");
      fireEvent.change(screen.getByPlaceholderText("Leave blank to use dynamic client registration"), {
        target: { value: "app-id" },
      });

      await waitFor(() => expect(oauthHook.onTokenReceived).toBeTruthy());
      await act(async () => {
        oauthHook.onTokenReceived!({ access_token: "cf-tok", token_type: "Bearer" }, undefined);
      });

      await act(async () => {
        fireEvent.change(screen.getByPlaceholderText("https://your-mcp-server.com"), {
          target: { value: "https://other.example.com/mcp" },
        });
      });

      // Keep + warn: the app stays in the field, and a non-blocking warning appears.
      expect(screen.getByText(/OAuth app entered here was registered for the previous upstream/)).toBeInTheDocument();
    });

    it("keeps client_secret when only client_id is edited after a client-forwarded authorize", async () => {
      await selectHttpTransport();
      fireEvent.change(getServerNameInput(), { target: { value: "CF_Keystroke" } });
      fireEvent.change(screen.getByPlaceholderText("https://your-mcp-server.com"), {
        target: { value: "https://example.com/mcp" },
      });
      await selectOption("Authentication", "True Pass-Through (no LiteLLM auth)");
      fireEvent.change(screen.getByPlaceholderText("Leave blank to use dynamic client registration"), {
        target: { value: "app-id" },
      });
      fireEvent.change(screen.getByPlaceholderText("Leave blank for public clients / PKCE"), {
        target: { value: "app-secret" },
      });

      await waitFor(() => expect(oauthHook.onTokenReceived).toBeTruthy());
      await act(async () => {
        oauthHook.onTokenReceived!({ access_token: "cf-tok", token_type: "Bearer" }, undefined);
      });

      // Editing only client_id fires an invalidation whose changedValues carries only the client_id
      // sub-field; the preserve + deep-merge re-apply must keep client_secret from being dropped.
      fireEvent.change(screen.getByPlaceholderText("Leave blank to use dynamic client registration"), {
        target: { value: "app-id2" },
      });

      const cfKeystrokeServer = {
        server_id: "cf-keystroke",
        server_name: "CF_Keystroke",
        alias: "CF_Keystroke",
        url: "https://example.com/mcp",
        transport: "http",
        auth_type: "true_passthrough",
        created_at: "2024-01-01T00:00:00Z",
        created_by: "user-1",
        updated_at: "2024-01-01T00:00:00Z",
        updated_by: "user-1",
      };
      vi.mocked(networking.createMCPServer).mockResolvedValue(cfKeystrokeServer);
      await act(async () => {
        fireEvent.click(screen.getByRole("button", { name: "Add MCP Server" }));
      });

      await waitFor(() => expect(networking.createMCPServer).toHaveBeenCalledTimes(1));
      const [, payload] = vi.mocked(networking.createMCPServer).mock.calls[0];
      expect(payload.credentials).toEqual({ client_id: "app-id2", client_secret: "app-secret" });
    });

    it("replaces the token set on re-authorize instead of leaving stale siblings", async () => {
      await selectHttpTransport();
      const user = userEvent.setup({ delay: null });
      fireEvent.change(getServerNameInput(), { target: { value: "Reauth_Server" } });
      fireEvent.change(screen.getByPlaceholderText("https://your-mcp-server.com"), {
        target: { value: "https://example.com/mcp" },
      });
      await selectOption("Authentication", "OAuth");

      await waitFor(() => expect(oauthHook.onTokenReceived).toBeTruthy());
      const firstToken = { access_token: "T1", refresh_token: "R1", scope: "read", token_type: "Bearer" };
      await act(async () => {
        oauthHook.onTokenReceived!(firstToken, undefined);
      });
      await act(async () => {
        oauthHook.onTokenReceived!({ access_token: "T2", token_type: "Bearer" }, undefined);
      });

      const creds = oauthHook.getCredentials?.() ?? {};
      expect(creds.access_token).toBe("T2");
      expect(creds.refresh_token).toBeUndefined();
      expect(creds.scope).toBeUndefined();
    });

    it("should not show auth value field when None auth type is selected", async () => {
      await selectHttpTransport();

      await selectOption("Authentication", "None");

      // Auth value field should not appear for "None"
      await waitFor(() => {
        expect(screen.queryByText("Authentication Value")).not.toBeInTheDocument();
      });
    });

    it("should successfully create a server with no auth", async () => {
      await selectHttpTransport();

      const user = userEvent.setup({ delay: null });

      const nameInput = getServerNameInput();
      fireEvent.change(nameInput, { target: { value: "No_Auth_Server" } });

      const urlInput = screen.getByPlaceholderText("https://your-mcp-server.com");
      fireEvent.change(urlInput, { target: { value: "https://example.com/mcp" } });

      await selectOption("Authentication", "None");

      vi.mocked(networking.createMCPServer).mockResolvedValue({
        server_id: "new-server-1",
        server_name: "No_Auth_Server",
        alias: "No_Auth_Server",
        url: "https://example.com/mcp",
        transport: "http",
        auth_type: "none",
        created_at: "2024-01-01T00:00:00Z",
        created_by: "user-1",
        updated_at: "2024-01-01T00:00:00Z",
        updated_by: "user-1",
      });

      const submitButton = screen.getByRole("button", { name: "Add MCP Server" });
      await act(async () => {
        fireEvent.click(submitButton);
      });

      await waitFor(() => {
        expect(networking.createMCPServer).toHaveBeenCalledTimes(1);
      });

      const [, payload] = vi.mocked(networking.createMCPServer).mock.calls[0];
      expect(payload.auth_type).toBe("none");
      // No credentials should be sent for "none" auth
      expect(payload.credentials).toBeUndefined();
    });

    it("shows the token-exchange fields only for the OAuth Token Exchange (OBO) auth type", async () => {
      await selectHttpTransport();

      // Plain OAuth must not render the token-exchange section.
      await selectOption("Authentication", "OAuth");
      await waitFor(() => {
        expect(screen.queryByText("Token Exchange Endpoint (optional)")).not.toBeInTheDocument();
      });
      expect(screen.queryByText("Subject Token Type (optional)")).not.toBeInTheDocument();

      await selectOption("Authentication", "OAuth Token Exchange (OBO)");
      await waitFor(() => {
        expect(screen.getByText("Token Exchange Endpoint (optional)")).toBeInTheDocument();
      });
      expect(screen.getByText("Subject Token Type (optional)")).toBeInTheDocument();

      // Switching away hides the section again.
      await selectOption("Authentication", "API Key");
      await waitFor(() => {
        expect(screen.queryByText("Token Exchange Endpoint (optional)")).not.toBeInTheDocument();
      });
      expect(screen.queryByText("Subject Token Type (optional)")).not.toBeInTheDocument();

      // Selecting token exchange and then switching transport to stdio unmounts the
      // whole Authentication section (the section-level transport gate), taking the
      // token-exchange fields with it — their required client_id/client_secret rules
      // cannot block a stdio submit because antd does not validate unmounted fields.
      await selectOption("Authentication", "OAuth Token Exchange (OBO)");
      await waitFor(() => {
        expect(screen.getByText("Token Exchange Endpoint (optional)")).toBeInTheDocument();
      });
      await selectOption("Transport Type", "Standard Input/Output");
      await waitFor(() => {
        expect(screen.queryByText("Token Exchange Endpoint (optional)")).not.toBeInTheDocument();
      });
      expect(screen.queryByText("Subject Token Type (optional)")).not.toBeInTheDocument();
    });

    it("sends max_concurrent_requests in the create payload when set", async () => {
      await selectHttpTransport();

      const user = userEvent.setup({ delay: null });

      const nameInput = getServerNameInput();
      fireEvent.change(nameInput, { target: { value: "Limited_Server" } });

      const urlInput = screen.getByPlaceholderText("https://your-mcp-server.com");
      fireEvent.change(urlInput, { target: { value: "https://example.com/mcp" } });

      await selectOption("Authentication", "None");

      const limitInput = screen.getByPlaceholderText("e.g. 10");
      fireEvent.change(limitInput, { target: { value: "5" } });
      const rpmInput = screen.getByPlaceholderText("e.g. 60");
      fireEvent.change(rpmInput, { target: { value: "7" } });

      vi.mocked(networking.createMCPServer).mockResolvedValue({
        server_id: "new-server-1",
        server_name: "Limited_Server",
        alias: "Limited_Server",
        url: "https://example.com/mcp",
        transport: "http",
        auth_type: "none",
        created_at: "2024-01-01T00:00:00Z",
        created_by: "user-1",
        updated_at: "2024-01-01T00:00:00Z",
        updated_by: "user-1",
      });

      const submitButton = screen.getByRole("button", { name: "Add MCP Server" });
      await act(async () => {
        fireEvent.click(submitButton);
      });

      await waitFor(() => {
        expect(networking.createMCPServer).toHaveBeenCalledTimes(1);
      });

      const [, payload] = vi.mocked(networking.createMCPServer).mock.calls[0];
      expect(payload.max_concurrent_requests).toBe(5);
      expect(payload.rpm).toBe(7);
    });

    it("routes OAuth Token Exchange (OBO) config to the backend payload", async () => {
      await selectHttpTransport();

      // fireEvent.change over user.type: this test asserts payload shape, not
      // keystroke behavior, and char-by-char typing re-renders the whole form
      // per character, which pushed this test past the 30s CI timeout.
      fireEvent.change(getServerNameInput(), { target: { value: "TE_Server" } });

      const urlInput = screen.getByPlaceholderText("https://your-mcp-server.com");
      fireEvent.change(urlInput, { target: { value: "https://upstream.example.com/mcp" } });

      await selectOption("Authentication", "OAuth Token Exchange (OBO)");

      await waitFor(() => {
        expect(screen.getByPlaceholderText("https://idp.example.com/oauth2/token")).toBeInTheDocument();
      });

      fireEvent.change(screen.getByPlaceholderText("https://idp.example.com/oauth2/token"), {
        target: { value: "https://idp.example.com/oauth2/token" },
      });
      fireEvent.change(screen.getByPlaceholderText("Enter OAuth client ID"), {
        target: { value: "te-client-id" },
      });
      fireEvent.change(screen.getByPlaceholderText("Enter OAuth client secret"), {
        target: { value: "te-client-secret" },
      });

      vi.mocked(networking.createMCPServer).mockResolvedValue({
        server_id: "new-server-te",
        server_name: "TE_Server",
        alias: "TE_Server",
        url: "https://upstream.example.com/mcp",
        transport: "http",
        auth_type: "oauth2_token_exchange",
        created_at: "2024-01-01T00:00:00Z",
        created_by: "user-1",
        updated_at: "2024-01-01T00:00:00Z",
        updated_by: "user-1",
      });

      const submitButton = screen.getByRole("button", { name: "Add MCP Server" });
      await act(async () => {
        fireEvent.click(submitButton);
      });

      await waitFor(() => {
        expect(networking.createMCPServer).toHaveBeenCalledTimes(1);
      });

      const [, payload] = vi.mocked(networking.createMCPServer).mock.calls[0];
      expect(payload.auth_type).toBe("oauth2_token_exchange");
      expect(payload.token_exchange_endpoint).toBe("https://idp.example.com/oauth2/token");
      expect(payload.token_exchange_profile).toBe("rfc8693");
      expect(payload.credentials).toMatchObject({
        client_id: "te-client-id",
        client_secret: "te-client-secret",
      });
    });

    it("shows the ID-JAG fields only for the ID-JAG auth type", async () => {
      await selectHttpTransport();

      // The sibling OBO mode must not render the ID-JAG section.
      await selectOption("Authentication", "OAuth Token Exchange (OBO)");
      await waitFor(() => {
        expect(screen.queryByText("Org Token Endpoint (leg 1)")).not.toBeInTheDocument();
      });
      expect(screen.queryByText("Resource Token Endpoint (leg 2)")).not.toBeInTheDocument();

      await selectOption("Authentication", "ID-JAG (Okta Cross App Access)");
      await waitFor(() => {
        expect(screen.getByText("Org Token Endpoint (leg 1)")).toBeInTheDocument();
      });
      expect(screen.getByText("Resource Token Endpoint (leg 2)")).toBeInTheDocument();
      expect(screen.getByText("Client Private Key (PEM)")).toBeInTheDocument();

      await selectOption("Authentication", "API Key");
      await waitFor(() => {
        expect(screen.queryByText("Org Token Endpoint (leg 1)")).not.toBeInTheDocument();
      });
      expect(screen.queryByText("Resource Token Endpoint (leg 2)")).not.toBeInTheDocument();
    });

    it("routes ID-JAG config to the backend payload with both legs and the private key", async () => {
      await selectHttpTransport();

      fireEvent.change(getServerNameInput(), { target: { value: "IdJag_Server" } });
      fireEvent.change(screen.getByPlaceholderText("https://your-mcp-server.com"), {
        target: { value: "https://upstream.example.com/mcp" },
      });

      await selectOption("Authentication", "ID-JAG (Okta Cross App Access)");

      await waitFor(() => {
        expect(screen.getByPlaceholderText("https://your-org.okta.com/oauth2/v1/token")).toBeInTheDocument();
      });

      fireEvent.change(screen.getByPlaceholderText("https://your-org.okta.com/oauth2/v1/token"), {
        target: { value: "https://acme.okta.com/oauth2/v1/token" },
      });
      fireEvent.change(screen.getByPlaceholderText("https://upstream.example.com/oauth2/token"), {
        target: { value: "https://jira.example.com/oauth2/token" },
      });
      fireEvent.change(screen.getByPlaceholderText("Enter OAuth client ID"), {
        target: { value: "id-jag-client" },
      });
      fireEvent.change(screen.getByPlaceholderText("-----BEGIN PRIVATE KEY-----"), {
        target: { value: "-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----" },
      });
      fireEvent.change(screen.getByPlaceholderText("my-signing-key-1"), {
        target: { value: "kid-1" },
      });

      vi.mocked(networking.createMCPServer).mockResolvedValue({
        server_id: "new-server-id-jag",
        server_name: "IdJag_Server",
        alias: "IdJag_Server",
        url: "https://upstream.example.com/mcp",
        transport: "http",
        auth_type: "oauth2_id_jag",
        created_at: "2024-01-01T00:00:00Z",
        created_by: "user-1",
        updated_at: "2024-01-01T00:00:00Z",
        updated_by: "user-1",
      });

      await act(async () => {
        fireEvent.click(screen.getByRole("button", { name: "Add MCP Server" }));
      });

      await waitFor(() => {
        expect(networking.createMCPServer).toHaveBeenCalledTimes(1);
      });

      const [, payload] = vi.mocked(networking.createMCPServer).mock.calls[0];
      expect(payload.auth_type).toBe("oauth2_id_jag");
      // Leg 1 rides the shared token_exchange_endpoint column; leg 2 is ID-JAG specific.
      expect(payload.token_exchange_endpoint).toBe("https://acme.okta.com/oauth2/v1/token");
      expect(payload.credentials).toMatchObject({
        client_id: "id-jag-client",
        id_jag_resource_token_endpoint: "https://jira.example.com/oauth2/token",
        client_private_key: "-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----",
        client_private_key_id: "kid-1",
      });
    });

    it("blocks an ID-JAG submit that provides neither a client secret nor a private key", async () => {
      await selectHttpTransport();

      fireEvent.change(getServerNameInput(), { target: { value: "IdJag_NoCreds" } });
      fireEvent.change(screen.getByPlaceholderText("https://your-mcp-server.com"), {
        target: { value: "https://upstream.example.com/mcp" },
      });

      await selectOption("Authentication", "ID-JAG (Okta Cross App Access)");

      await waitFor(() => {
        expect(screen.getByPlaceholderText("https://your-org.okta.com/oauth2/v1/token")).toBeInTheDocument();
      });

      fireEvent.change(screen.getByPlaceholderText("https://your-org.okta.com/oauth2/v1/token"), {
        target: { value: "https://acme.okta.com/oauth2/v1/token" },
      });
      fireEvent.change(screen.getByPlaceholderText("https://upstream.example.com/oauth2/token"), {
        target: { value: "https://jira.example.com/oauth2/token" },
      });
      fireEvent.change(screen.getByPlaceholderText("Enter OAuth client ID"), {
        target: { value: "id-jag-client" },
      });

      await act(async () => {
        fireEvent.click(screen.getByRole("button", { name: "Add MCP Server" }));
      });

      await waitFor(() => {
        expect(screen.getByText("Provide either a client secret or a client private key")).toBeInTheDocument();
      });
      expect(networking.createMCPServer).not.toHaveBeenCalled();
    });

    it("makes scope required when the Entra OBO profile is selected", async () => {
      await selectHttpTransport();

      // fireEvent.change over user.type for the same reason as the payload
      // test above: char-by-char typing re-renders the whole form per
      // character and pushes this test toward the 30s CI timeout.
      fireEvent.change(getServerNameInput(), { target: { value: "Entra_Server" } });
      fireEvent.change(screen.getByPlaceholderText("https://your-mcp-server.com"), {
        target: { value: "https://upstream.example.com/mcp" },
      });

      await selectOption("Authentication", "OAuth Token Exchange (OBO)");
      await waitFor(() => {
        expect(screen.getByPlaceholderText("https://idp.example.com/oauth2/token")).toBeInTheDocument();
      });

      await selectOption("Profile", "Microsoft Entra OBO");

      fireEvent.change(screen.getByPlaceholderText("https://idp.example.com/oauth2/token"), {
        target: { value: "https://login.microsoftonline.com/tenant/oauth2/v2.0/token" },
      });
      fireEvent.change(screen.getByPlaceholderText("Enter OAuth client ID"), {
        target: { value: "entra-client" },
      });
      fireEvent.change(screen.getByPlaceholderText("Enter OAuth client secret"), {
        target: { value: "entra-secret" },
      });

      // Selecting Entra OBO makes the scope required; submitting without one is blocked by validation
      // (rfc8693 would not require it), which confirms the profile selection took effect.
      const submitButton = screen.getByRole("button", { name: "Add MCP Server" });
      await act(async () => {
        fireEvent.click(submitButton);
      });
      await waitFor(() => {
        expect(
          screen.getByText("Microsoft Entra OBO requires a scope, e.g. api://<app-id>/.default"),
        ).toBeInTheDocument();
      });
      expect(networking.createMCPServer).not.toHaveBeenCalled();
    });

    it("enforces the allowlist when the user explicitly deselects every tool", async () => {
      await selectHttpTransport();

      const user = userEvent.setup({ delay: null });

      const nameInput = getServerNameInput();
      fireEvent.change(nameInput, { target: { value: "Locked_Down_Server" } });

      const urlInput = screen.getByPlaceholderText("https://your-mcp-server.com");
      fireEvent.change(urlInput, { target: { value: "https://example.com/mcp" } });

      await selectOption("Authentication", "None");

      await act(async () => {
        fireEvent.click(screen.getByRole("button", { name: "Disable all tools" }));
      });

      vi.mocked(networking.createMCPServer).mockResolvedValue({
        server_id: "new-server-1",
        server_name: "Locked_Down_Server",
        alias: "Locked_Down_Server",
        url: "https://example.com/mcp",
        transport: "http",
        auth_type: "none",
        created_at: "2024-01-01T00:00:00Z",
        created_by: "user-1",
        updated_at: "2024-01-01T00:00:00Z",
        updated_by: "user-1",
      });

      const submitButton = screen.getByRole("button", { name: "Add MCP Server" });
      await act(async () => {
        fireEvent.click(submitButton);
      });

      await waitFor(() => {
        expect(networking.createMCPServer).toHaveBeenCalledTimes(1);
      });

      const [, payload] = vi.mocked(networking.createMCPServer).mock.calls[0];
      expect(payload.mcp_info.tool_allowlist_enforced).toBe(true);
      expect(payload.allowed_tools).toEqual([]);
    });
  });

  describe("when OAuth interactive auth is selected", () => {
    /** Select HTTP transport + OAuth auth, then wait for the OAuth form to appear. */
    async function setupOAuthInteractive() {
      render(<CreateMCPServer {...defaultProps} />);
      await selectOption("Transport Type", "Streamable HTTP");

      await waitFor(() => {
        expect(screen.getByPlaceholderText("https://your-mcp-server.com")).toBeInTheDocument();
      });

      await selectOption("Authentication", "OAuth");

      // Wait for OAuthFormFields to render (OAuth Flow Type selector is the sentinel)
      await waitFor(() => {
        expect(screen.getByText("OAuth Flow Type")).toBeInTheDocument();
      });

      // OAuthFormFields defaults to INTERACTIVE, so the new fields should appear
      await waitFor(() => {
        expect(screen.getByText("Token Validation Rules (optional)")).toBeInTheDocument();
        expect(screen.getByText("Token Storage TTL (seconds, optional)")).toBeInTheDocument();
      });
    }

    it("shows Token Validation Rules and Token Storage TTL fields", async () => {
      await setupOAuthInteractive();
      // Asserted in setupOAuthInteractive
    });

    it("invalidates the held token when the auth mode changes after Authorize & Fetch", async () => {
      await setupOAuthInteractive();
      const urlInput = screen.getByPlaceholderText("https://your-mcp-server.com");
      await act(async () => {
        fireEvent.change(urlInput, { target: { value: "https://a.example.com/mcp" } });
      });
      act(() => {
        oauthHook.onTokenReceived?.({ access_token: "tok-a" }, { clientId: "client-a", clientSecret: "secret-a" });
      });
      oauthHook.reset.mockClear();

      // Switching the Authentication mode changes the OAuth identity, so the held token is discarded.
      await selectOption("Authentication", "True Pass-Through (no LiteLLM auth)");

      await waitFor(() => expect(oauthHook.reset).toHaveBeenCalled());
    });

    it("does NOT invalidate the held token when a non-mint field (server name) changes", async () => {
      await setupOAuthInteractive();
      const urlInput = screen.getByPlaceholderText("https://your-mcp-server.com");
      await act(async () => {
        fireEvent.change(urlInput, { target: { value: "https://a.example.com/mcp" } });
      });
      act(() => {
        oauthHook.onTokenReceived?.({ access_token: "tok-a" }, { clientId: "client-a", clientSecret: "secret-a" });
      });
      oauthHook.reset.mockClear();

      const nameInput = document.getElementById("server_name") as HTMLInputElement;
      await act(async () => {
        fireEvent.change(nameInput, { target: { value: "Renamed_Server" } });
      });

      // server_name is not part of the OAuth identity, so the held token must survive the edit.
      await waitFor(() => expect(screen.getAllByRole("button", { name: "Add MCP Server" }).length).toBeGreaterThan(0));
      expect(oauthHook.reset).not.toHaveBeenCalled();
    });

    it("does not refetch the tool preview with a discarded token after invalidation", async () => {
      // Regression: handleFormValuesChange used to publish the pre-reset antd snapshot into
      // formValues after clearHeldOAuthToken, so useTestMCPConnection kept the discarded OAuth
      // material (the DCR client minted for the old identity) and sent it on the next tool-preview
      // request.
      await setupOAuthInteractive();
      const urlInput = screen.getByPlaceholderText("https://your-mcp-server.com");
      await act(async () => {
        fireEvent.change(urlInput, { target: { value: "https://a.example.com/mcp" } });
      });
      act(() => {
        oauthHook.onTokenReceived?.({ access_token: "stale-tok" }, { clientId: "client-a", clientSecret: "secret-a" });
      });
      const nameInput = document.getElementById("server_name") as HTMLInputElement;
      await act(async () => {
        fireEvent.change(nameInput, { target: { value: "Sync_FormValues" } });
      });
      vi.mocked(networking.testMCPToolsListRequest).mockClear();

      await selectOption("Authentication", "API Key");

      await waitFor(() => expect(vi.mocked(networking.testMCPToolsListRequest)).toHaveBeenCalled());
      for (const call of vi.mocked(networking.testMCPToolsListRequest).mock.calls) {
        expect(call[1]?.credentials?.client_id).not.toBe("client-a");
        expect(call[1]?.credentials?.client_secret).not.toBe("secret-a");
      }
    });

    it("keeps the held token on an http to sse switch with the same url", async () => {
      // Same url means the same resource/audience (RFC 8707): the minted token is still valid, so a
      // pure transport swap between the two MCP wire protocols must not force a re-authorize.
      await setupOAuthInteractive();
      const urlInput = screen.getByPlaceholderText("https://your-mcp-server.com");
      await act(async () => {
        fireEvent.change(urlInput, { target: { value: "https://a.example.com/mcp" } });
      });
      act(() => {
        oauthHook.onTokenReceived?.({ access_token: "tok-a" }, { clientId: "client-a", clientSecret: "secret-a" });
      });
      oauthHook.reset.mockClear();

      await selectOption("Transport Type", "Server-Sent Events (SSE)");

      await waitFor(() => {
        expect(screen.getByPlaceholderText("https://your-mcp-server.com")).toBeInTheDocument();
      });
      expect(oauthHook.reset).not.toHaveBeenCalled();
    });

    it("includes token_validation in payload when token_validation_json is filled with valid JSON", async () => {
      vi.mocked(networking.createMCPServer).mockResolvedValue({
        server_id: "new-server-oauth",
        server_name: "OAuth_Server",
        alias: "OAuth_Server",
        url: "https://example.com/mcp",
        transport: "http",
        auth_type: "oauth2",
        created_at: "2024-01-01T00:00:00Z",
        created_by: "user-1",
        updated_at: "2024-01-01T00:00:00Z",
        updated_by: "user-1",
      });

      await setupOAuthInteractive();

      // Fill required form fields
      const nameInput = document.getElementById("server_name") as HTMLInputElement;
      await act(async () => {
        fireEvent.change(nameInput, { target: { value: "OAuth_Server" } });
      });
      const urlInput = screen.getByPlaceholderText("https://your-mcp-server.com");
      await act(async () => {
        fireEvent.change(urlInput, { target: { value: "https://example.com/mcp" } });
      });

      // Fill in the token_validation_json textarea
      const textarea = document.getElementById("token_validation_json") as HTMLTextAreaElement;
      await act(async () => {
        fireEvent.change(textarea, { target: { value: '{"organization": "my-org", "team.id": "42"}' } });
      });

      const submitButton = screen.getByRole("button", { name: "Add MCP Server" });
      await act(async () => {
        fireEvent.click(submitButton);
      });

      await waitFor(() => {
        expect(networking.createMCPServer).toHaveBeenCalledTimes(1);
      });

      const [, payload] = vi.mocked(networking.createMCPServer).mock.calls[0];
      expect(payload.token_validation).toEqual({ organization: "my-org", "team.id": "42" });
    });

    it("invalidates the DCR client and OAuth flow when the MCP URL changes after Authorize & Fetch", async () => {
      await setupOAuthInteractive();

      const nameInput = document.getElementById("server_name") as HTMLInputElement;
      await act(async () => {
        fireEvent.change(nameInput, { target: { value: "Url_Change_Server" } });
      });
      const urlInput = screen.getByPlaceholderText("https://your-mcp-server.com");
      await act(async () => {
        fireEvent.change(urlInput, { target: { value: "https://a.example.com/mcp" } });
      });

      act(() => {
        oauthHook.onTokenReceived?.({ access_token: "tok-a" }, { clientId: "client-a", clientSecret: "secret-a" });
      });
      oauthHook.reset.mockClear();

      await act(async () => {
        fireEvent.change(urlInput, { target: { value: "https://b.example.com/mcp" } });
      });

      await waitFor(() => expect(oauthHook.reset).toHaveBeenCalled());

      vi.mocked(networking.createMCPServer).mockResolvedValue({
        server_id: "new-server-oauth",
        server_name: "Url_Change_Server",
        alias: "Url_Change_Server",
        url: "https://b.example.com/mcp",
        transport: "http",
        auth_type: "oauth2",
        created_at: "2024-01-01T00:00:00Z",
        created_by: "user-1",
        updated_at: "2024-01-01T00:00:00Z",
        updated_by: "user-1",
      });

      const submitButton = screen.getByRole("button", { name: "Add MCP Server" });
      await act(async () => {
        fireEvent.click(submitButton);
      });

      await waitFor(() => expect(networking.createMCPServer).toHaveBeenCalledTimes(1));
      const [, payload] = vi.mocked(networking.createMCPServer).mock.calls[0];
      expect(payload.credentials?.client_id).toBeUndefined();
      expect(payload.credentials?.client_secret).toBeUndefined();
    });

    it("invalidates the DCR client and OAuth flow when the OpenAPI spec URL changes after Authorize & Fetch", async () => {
      render(<CreateMCPServer {...defaultProps} />);
      await selectOption("Transport Type", "OpenAPI Spec");
      await waitFor(() => {
        expect(screen.getByPlaceholderText("https://petstore3.swagger.io/api/v3/openapi.json")).toBeInTheDocument();
      });
      await selectOption("Authentication", "OAuth");
      await waitFor(() => {
        expect(screen.getByText("OAuth Flow Type")).toBeInTheDocument();
      });

      const nameInput = document.getElementById("server_name") as HTMLInputElement;
      await act(async () => {
        fireEvent.change(nameInput, { target: { value: "OpenAPI_Server" } });
      });
      const specInput = screen.getByPlaceholderText("https://petstore3.swagger.io/api/v3/openapi.json");
      await act(async () => {
        fireEvent.change(specInput, { target: { value: "https://a.example.com/openapi.json" } });
      });

      act(() => {
        oauthHook.onTokenReceived?.({ access_token: "tok-a" }, { clientId: "client-a", clientSecret: "secret-a" });
      });
      oauthHook.reset.mockClear();

      await act(async () => {
        fireEvent.change(specInput, { target: { value: "https://b.example.com/openapi.json" } });
      });

      await waitFor(() => expect(oauthHook.reset).toHaveBeenCalled());

      vi.mocked(networking.createMCPServer).mockResolvedValue({
        server_id: "new-openapi-server",
        server_name: "OpenAPI_Server",
        alias: "OpenAPI_Server",
        url: "https://b.example.com/openapi.json",
        transport: "http",
        auth_type: "oauth2",
        created_at: "2024-01-01T00:00:00Z",
        created_by: "user-1",
        updated_at: "2024-01-01T00:00:00Z",
        updated_by: "user-1",
      });

      const submitButton = screen.getByRole("button", { name: "Add MCP Server" });
      await act(async () => {
        fireEvent.click(submitButton);
      });

      await waitFor(() => expect(networking.createMCPServer).toHaveBeenCalledTimes(1));
      const [, payload] = vi.mocked(networking.createMCPServer).mock.calls[0];
      expect(payload.spec_path).toBe("https://b.example.com/openapi.json");
      expect(payload.credentials?.client_id).toBeUndefined();
      expect(payload.credentials?.client_secret).toBeUndefined();
    });

    it("invalidates the DCR client and OAuth flow when the transport changes after Authorize & Fetch", async () => {
      render(<CreateMCPServer {...defaultProps} />);
      await selectOption("Transport Type", "OpenAPI Spec");
      await waitFor(() => {
        expect(screen.getByPlaceholderText("https://petstore3.swagger.io/api/v3/openapi.json")).toBeInTheDocument();
      });
      await selectOption("Authentication", "OAuth");
      await waitFor(() => {
        expect(screen.getByText("OAuth Flow Type")).toBeInTheDocument();
      });

      const nameInput = document.getElementById("server_name") as HTMLInputElement;
      await act(async () => {
        fireEvent.change(nameInput, { target: { value: "Transport_Change_Server" } });
      });
      const specInput = screen.getByPlaceholderText("https://petstore3.swagger.io/api/v3/openapi.json");
      await act(async () => {
        fireEvent.change(specInput, { target: { value: "https://same.example.com/spec-or-mcp" } });
      });

      act(() => {
        oauthHook.onTokenReceived?.({ access_token: "tok-a" }, { clientId: "client-a", clientSecret: "secret-a" });
      });
      oauthHook.reset.mockClear();

      await selectOption("Transport Type", "Streamable HTTP");
      await waitFor(() => {
        expect(screen.getByPlaceholderText("https://your-mcp-server.com")).toBeInTheDocument();
      });
      const urlInput = screen.getByPlaceholderText("https://your-mcp-server.com");
      await act(async () => {
        fireEvent.change(urlInput, { target: { value: "https://same.example.com/spec-or-mcp" } });
      });

      await waitFor(() => expect(oauthHook.reset).toHaveBeenCalled());

      vi.mocked(networking.createMCPServer).mockResolvedValue({
        server_id: "new-transport-server",
        server_name: "Transport_Change_Server",
        alias: "Transport_Change_Server",
        url: "https://same.example.com/spec-or-mcp",
        transport: "http",
        auth_type: "oauth2",
        created_at: "2024-01-01T00:00:00Z",
        created_by: "user-1",
        updated_at: "2024-01-01T00:00:00Z",
        updated_by: "user-1",
      });

      const submitButton = screen.getByRole("button", { name: "Add MCP Server" });
      await act(async () => {
        fireEvent.click(submitButton);
      });

      await waitFor(() => expect(networking.createMCPServer).toHaveBeenCalledTimes(1));
      const [, payload] = vi.mocked(networking.createMCPServer).mock.calls[0];
      expect(payload.url).toBe("https://same.example.com/spec-or-mcp");
      expect(payload.credentials?.client_id).toBeUndefined();
      expect(payload.credentials?.client_secret).toBeUndefined();
    });

    // Empty/whitespace token_validation is covered in createServerPayload.test.ts; the sibling
    // test above still proves the textarea reaches token_validation_json.

    it.each([["True Pass-Through (no LiteLLM auth)"], ["OAuth Delegate (client-supplied upstream token)"]])(
      "does not send a client method picked for OAuth when signing in with %s",
      async (mode) => {
        await setupOAuthInteractive();
        fireEvent.change(screen.getByPlaceholderText("https://your-mcp-server.com"), {
          target: { value: "https://example.com/mcp" },
        });
        await selectOption("Token Endpoint Auth Method (optional)", "Client Secret Basic");
        expect(oauthHook.getTemporaryPayload?.()?.credentials).toMatchObject({
          token_endpoint_auth_method: "client_secret_basic",
        });

        await selectOption("Authentication", mode);

        const payload = oauthHook.getTemporaryPayload?.();
        expect(payload).toMatchObject({ url: "https://example.com/mcp" });
        expect(payload?.credentials).toBeUndefined();
      },
    );

    it("includes credentials.token_endpoint_auth_method in payload when client_secret_basic is selected", async () => {
      vi.mocked(networking.createMCPServer).mockResolvedValue({
        server_id: "new-server-oauth",
        server_name: "OAuth_Server",
        alias: "OAuth_Server",
        url: "https://example.com/mcp",
        transport: "http",
        auth_type: "oauth2",
        created_at: "2024-01-01T00:00:00Z",
        created_by: "user-1",
        updated_at: "2024-01-01T00:00:00Z",
        updated_by: "user-1",
      });

      await setupOAuthInteractive();

      const nameInput = document.getElementById("server_name") as HTMLInputElement;
      await act(async () => {
        fireEvent.change(nameInput, { target: { value: "OAuth_Server" } });
      });
      const urlInput = screen.getByPlaceholderText("https://your-mcp-server.com");
      await act(async () => {
        fireEvent.change(urlInput, { target: { value: "https://example.com/mcp" } });
      });

      await selectOption("Token Endpoint Auth Method (optional)", "Client Secret Basic");

      const submitButton = screen.getByRole("button", { name: "Add MCP Server" });
      await act(async () => {
        fireEvent.click(submitButton);
      });

      await waitFor(() => {
        expect(networking.createMCPServer).toHaveBeenCalledTimes(1);
      });

      const [, payload] = vi.mocked(networking.createMCPServer).mock.calls[0];
      expect(payload.credentials?.token_endpoint_auth_method).toBe("client_secret_basic");
    });

    // Blank credential keys are dropped by the shared filter, covered in createServerPayload.test.ts;
    // the sibling test above still proves the select reaches credentials.token_endpoint_auth_method.

    it("persists access + refresh token to the DB on submit for OBO mode", async () => {
      // "Authorize & Fetch" produced a token before submit.
      oauthHook.tokenResponse = {
        access_token: "obo-access-token",
        refresh_token: "obo-refresh-token",
        expires_in: 3600,
        token_type: "bearer",
        scope: "channels:read chat:write",
      };
      vi.mocked(networking.createMCPServer).mockResolvedValue({
        server_id: "obo-server-1",
        server_name: "OBO_Server",
        alias: "OBO_Server",
        url: "https://example.com/mcp",
        transport: "http",
        auth_type: "oauth2",
        created_at: "2024-01-01T00:00:00Z",
        created_by: "user-1",
        updated_at: "2024-01-01T00:00:00Z",
        updated_by: "user-1",
      });

      // Interactive OAuth + delegate_auth_to_upstream off (the default) => OBO mode.
      await setupOAuthInteractive();

      const nameInput = document.getElementById("server_name") as HTMLInputElement;
      await act(async () => {
        fireEvent.change(nameInput, { target: { value: "OBO_Server" } });
      });
      const urlInput = screen.getByPlaceholderText("https://your-mcp-server.com");
      await act(async () => {
        fireEvent.change(urlInput, { target: { value: "https://example.com/mcp" } });
      });

      const submitButton = screen.getByRole("button", { name: "Add MCP Server" });
      await act(async () => {
        fireEvent.click(submitButton);
      });

      await waitFor(() => {
        expect(networking.storeMCPOAuthUserCredential).toHaveBeenCalledTimes(1);
      });
      expect(networking.storeMCPOAuthUserCredential).toHaveBeenCalledWith("test-token", "obo-server-1", {
        access_token: "obo-access-token",
        refresh_token: "obo-refresh-token",
        expires_in: 3600,
        scopes: ["channels:read", "chat:write"],
      });
      // OBO persists server-side; it must not fall back to the browser-only cache.
      expect(setToken).not.toHaveBeenCalled();
    });

    it("does not submit and shows validation error for invalid JSON in token_validation_json", async () => {
      await setupOAuthInteractive();

      const textarea = document.getElementById("token_validation_json") as HTMLTextAreaElement;
      await act(async () => {
        fireEvent.change(textarea, { target: { value: "not-valid-json{" } });
      });

      const nameInput = document.getElementById("server_name") as HTMLInputElement;
      await act(async () => {
        fireEvent.change(nameInput, { target: { value: "OAuth_Server" } });
      });

      const submitButton = screen.getByRole("button", { name: "Add MCP Server" });
      await act(async () => {
        fireEvent.click(submitButton);
      });

      // Either the inline form validation message or the notification fires —
      // both indicate the submit was blocked.
      await waitFor(() => {
        const inlineError = screen.queryByText("Must be valid JSON");
        const notCalled = !vi.mocked(networking.createMCPServer).mock.calls.length;
        expect(inlineError !== null || notCalled).toBe(true);
      });
    });
  });

  describe("when modal is cancelled", () => {
    it("discards a pending logo upload when the dialog closes and reopens", async () => {
      const user = userEvent.setup();
      const decode = Promise.withResolvers<ImageBitmap>();
      vi.stubGlobal("createImageBitmap", () => decode.promise);
      try {
        const { rerender } = render(<CreateMCPServer {...defaultProps} />);
        await user.click(screen.getByRole("button", { name: "GitHub" }));
        await user.upload(screen.getByLabelText("Upload image"), new File(["logo"], "icon.png", { type: "image/png" }));
        expect(screen.getByRole("button", { name: "Add MCP Server" })).toBeDisabled();
        rerender(<CreateMCPServer {...defaultProps} isModalVisible={false} />);
        rerender(<CreateMCPServer {...defaultProps} />);
        await act(async () => decode.reject(new Error("Cancelled image")));
        expect(screen.queryByAltText("Selected logo")).not.toBeInTheDocument();
        expect(screen.queryByText(/Couldn’t load this image/)).not.toBeInTheDocument();
        expect(screen.getByRole("button", { name: "Add MCP Server" })).toBeEnabled();
      } finally {
        vi.unstubAllGlobals();
      }
    });

    it("should call setModalVisible(false) when cancel is clicked", async () => {
      render(<CreateMCPServer {...defaultProps} />);

      const cancelButton = screen.getByRole("button", { name: "Cancel" });
      await act(async () => {
        fireEvent.click(cancelButton);
      });

      expect(defaultProps.setModalVisible).toHaveBeenCalledWith(false);
    });

    it("does not leak a previous server's OAuth token into the next add-server session", async () => {
      const usedToken = (token: string) =>
        vi.mocked(networking.testMCPToolsListRequest).mock.calls.some((call) => call[2] === token);

      const { rerender } = render(<CreateMCPServer {...defaultProps} />);

      await selectOption("Transport Type", "Streamable HTTP");
      await waitFor(() => {
        expect(screen.getByPlaceholderText("https://your-mcp-server.com")).toBeInTheDocument();
      });
      await selectOption("Authentication", "OAuth");
      await waitFor(() => {
        expect(screen.getByText("OAuth Flow Type")).toBeInTheDocument();
      });

      const urlInput = screen.getByPlaceholderText("https://your-mcp-server.com");
      await act(async () => {
        fireEvent.change(urlInput, { target: { value: "https://server-a.example.com/mcp" } });
      });

      // Simulate "Authorize & Fetch Token" completing for server A.
      await act(async () => {
        oauthHook.onTokenReceived?.({ access_token: "stale-token-A", expires_in: 3600 });
      });

      // Precondition: the freshly fetched token drives the tool preview for server A.
      await waitFor(() => {
        expect(usedToken("stale-token-A")).toBe(true);
      });

      // Parent hides the modal (Cancel / successful create both flip this prop).
      rerender(<CreateMCPServer {...defaultProps} isModalVisible={false} />);

      // The OAuth flow state (source of the "Token fetched" badge) is reset on close.
      expect(oauthHook.reset).toHaveBeenCalled();

      vi.mocked(networking.testMCPToolsListRequest).mockClear();

      // Reopen for a brand-new server and enter a different URL without re-authorizing.
      rerender(<CreateMCPServer {...defaultProps} isModalVisible={true} />);
      const reopenedUrlInput = screen.getByPlaceholderText("https://your-mcp-server.com");
      oauthHook.reset.mockClear();
      await act(async () => {
        fireEvent.change(reopenedUrlInput, { target: { value: "https://server-b.example.com/mcp" } });
      });

      // The previous server's token must never be replayed for the new session.
      expect(oauthHook.reset).not.toHaveBeenCalled();
      expect(usedToken("stale-token-A")).toBe(false);
    });

    it("clears the tool list and form fields when a parent dismisses the modal", async () => {
      vi.mocked(networking.testMCPToolsListRequest).mockResolvedValue({
        tools: [{ name: "tool_a" }],
        error: null,
      });
      const toolCount = () => screen.getByTestId("mcp-connection-status").getAttribute("data-tool-count");

      const { rerender } = render(<CreateMCPServer {...defaultProps} />);

      await selectOption("Transport Type", "Streamable HTTP");
      await waitFor(() => {
        expect(screen.getByPlaceholderText("https://your-mcp-server.com")).toBeInTheDocument();
      });
      await selectOption("Authentication", "OAuth");
      await waitFor(() => {
        expect(screen.getByText("OAuth Flow Type")).toBeInTheDocument();
      });

      const urlInput = screen.getByPlaceholderText("https://your-mcp-server.com");
      await act(async () => {
        fireEvent.change(urlInput, { target: { value: "https://server-a.example.com/mcp" } });
      });
      await act(async () => {
        oauthHook.onTokenReceived?.({ access_token: "stale-token-A", expires_in: 3600 });
      });

      // Precondition: a tool list is shown for server A.
      await waitFor(() => {
        expect(toolCount()).toBe("1");
      });

      // Parent dismisses the modal without routing through Cancel or create.
      rerender(<CreateMCPServer {...defaultProps} isModalVisible={false} />);

      await waitFor(() => {
        expect(screen.queryByTestId("mcp-connection-status")).not.toBeInTheDocument();
      });

      // Reopening starts clean: neither the prior server's URL nor its tool list survives.
      rerender(<CreateMCPServer {...defaultProps} isModalVisible={true} />);
      const reopenedUrlInput = screen.getByPlaceholderText("https://your-mcp-server.com") as HTMLInputElement;
      expect(reopenedUrlInput.value).toBe("");
      expect(toolCount()).toBe("0");
    });

    it("does not reset an in-flight OAuth resume when mounted with the modal closed (post-redirect restore)", () => {
      // After the "Authorize & Fetch Token" redirect the page reloads and this
      // component mounts with isModalVisible=false while useMcpOAuthFlow is still
      // exchanging the authorization code. Calling reset() during that mount bumps
      // the hook's reset version and the fetched token is silently discarded, so
      // the user sees no Connection Status / Tool Configuration and must authorize
      // again after saving.
      const { rerender } = render(<CreateMCPServer {...defaultProps} isModalVisible={false} />);
      expect(oauthHook.reset).not.toHaveBeenCalled();

      // A real open -> closed transition must still reset (the #30000 leak fix).
      rerender(<CreateMCPServer {...defaultProps} isModalVisible={true} />);
      rerender(<CreateMCPServer {...defaultProps} isModalVisible={false} />);
      expect(oauthHook.reset).toHaveBeenCalled();
    });
  });

  describe("when stdio transport is selected", () => {
    it("should not show auth type or URL fields", async () => {
      render(<CreateMCPServer {...defaultProps} />);

      await selectOption("Transport Type", "Standard Input/Output");

      // Auth and URL fields should not be present for stdio
      await waitFor(() => {
        expect(screen.queryByText("Authentication")).not.toBeInTheDocument();
        expect(screen.queryByPlaceholderText("https://your-mcp-server.com")).not.toBeInTheDocument();
      });
    });
  });

  describe("when prefillData is provided", () => {
    it("saves a bearer-token preset when callers supply their own token", async () => {
      const preset: DiscoverableMCPServer = {
        name: "per_user",
        title: "Per-user service",
        description: "",
        category: "Other",
        transport: "http",
        url: "https://mcp.example.com",
        auth_type: "bearer_token",
      };
      render(<CreateMCPServer {...defaultProps} prefillData={preset} />);
      await userEvent.click(await screen.findByRole("button", { name: "Add MCP Server" }));
      await waitFor(() => expect(networking.createMCPServer).toHaveBeenCalledOnce());
      const [, payload] = vi.mocked(networking.createMCPServer).mock.calls[0];
      expect(payload.auth_type).toBe("bearer_token");
      expect(payload.credentials?.auth_value).toBeUndefined();
    });

    it("opens Slack with its hosted connection and asks for the app credentials before authorizing", async () => {
      const registry = JSON.parse(
        readFileSync(
          resolve(dirname(fileURLToPath(import.meta.url)), "../../../../../../../proxy/mcp_registry.json"),
          "utf8",
        ),
      ) as { servers: DiscoverableMCPServer[] };
      const slack = registry.servers.find((entry) => entry.name === "slack")!;
      render(<CreateMCPServer {...defaultProps} prefillData={slack} />);

      const signIn = await screen.findByRole("button", { name: "Sign in to Slack" });
      const clientId = screen.getByLabelText("Client ID", { exact: true });
      const secret = screen.getByLabelText("Client Secret", { exact: true });
      expect(clientId).toBeVisible();
      expect(screen.getByLabelText("MCP Server URL")).not.toBeVisible();
      await userEvent.click(signIn);
      await waitFor(() => expect(clientId).toHaveFocus());
      expect(oauthHook.start).not.toHaveBeenCalled();
      fireEvent.change(clientId, { target: { value: "example-client" } });
      fireEvent.change(secret, { target: { value: "<CLIENT_SECRET>" } });
      await userEvent.click(signIn);
      expect(oauthHook.start).toHaveBeenCalledOnce();
      expect(oauthHook.getTemporaryPayload?.()?.credentials).not.toMatchObject({
        scopes: expect.arrayContaining([expect.any(String)]),
      });
      const firstScope = slack.oauth_client!.scopes[0];
      const scopes = screen.getByRole("combobox", { name: "Add scopes" });
      await userEvent.type(scopes, firstScope);
      await userEvent.keyboard("{Enter}");
      expect(await screen.findByLabelText(firstScope)).toBeVisible();
      expect(networking.createMCPServer).not.toHaveBeenCalled();
      await userEvent.type(scopes, "example:read");
      await userEvent.keyboard("{Enter}");
      expect(await screen.findByLabelText("example:read")).toBeVisible();
      expect(networking.createMCPServer).not.toHaveBeenCalled();
      await userEvent.keyboard("{Escape}");
      const connection = { url: slack.url, transport: "http", auth_type: "oauth2" };
      expect(oauthHook.getTemporaryPayload?.()).toMatchObject({
        ...connection,
        credentials: { client_id: "example-client", client_secret: "<CLIENT_SECRET>" },
      });
      await userEvent.click(screen.getByRole("button", { name: "Add MCP Server" }));
      const savedServer = {
        ...connection,
        server_name: "slack",
        credentials: expect.objectContaining({ client_id: "example-client", scopes: [firstScope, "example:read"] }),
      };
      await waitFor(() =>
        expect(networking.createMCPServer).toHaveBeenCalledWith(
          defaultProps.accessToken,
          expect.objectContaining(savedServer),
        ),
      );
    });

    it("saves how a vendor wants the client sent after the admin signs in", async () => {
      const preset: DiscoverableMCPServer = {
        name: "zoom",
        title: "Zoom",
        description: "",
        category: "Other",
        transport: "http",
        url: "https://mcp.example.com",
        auth_type: "oauth2",
        oauth_client: {
          vendor: "zoom",
          setup_url: "https://vendor.example.com",
          scopes: [],
          token_endpoint_auth_method: "client_secret_basic",
        },
      };
      render(<CreateMCPServer {...defaultProps} prefillData={preset} />);
      fireEvent.change(await screen.findByLabelText("Client ID", { exact: true }), { target: { value: "app" } });
      fireEvent.change(screen.getByLabelText("Client Secret", { exact: true }), { target: { value: "<SECRET>" } });
      await act(async () => {
        oauthHook.onTokenReceived!({ access_token: "tok", token_type: "Bearer" }, undefined);
      });
      await userEvent.click(screen.getByRole("button", { name: "Add MCP Server" }));
      await waitFor(() => expect(networking.createMCPServer).toHaveBeenCalledOnce());
      const [, payload] = vi.mocked(networking.createMCPServer).mock.calls[0];
      expect(payload.credentials).toMatchObject({
        client_id: "app",
        token_endpoint_auth_method: "client_secret_basic",
      });
    });

    it("reveals and focuses an invalid field after its settings have been collapsed", async () => {
      render(
        <CreateMCPServer
          {...defaultProps}
          prefillData={{
            name: "sample",
            title: "Sample",
            description: "",
            category: "Other",
            transport: "http",
            url: "https://example.com/mcp",
            auth_type: "none",
          }}
        />,
      );
      const settings = screen.getByText("Server settings and permissions");
      await userEvent.click(settings);
      const alias = screen.getByLabelText("Alias");
      fireEvent.change(alias, { target: { value: "invalid alias" } });
      await userEvent.click(settings);
      expect(alias).not.toBeVisible();
      await userEvent.click(screen.getByRole("button", { name: "Add MCP Server" }));
      await waitFor(() => expect(alias).toHaveFocus());
      expect(alias).toBeVisible();
      expect(networking.createMCPServer).not.toHaveBeenCalled();
    });

    it("should populate form fields from discovery data", async () => {
      const prefillData = {
        name: "github-mcp",
        title: "GitHub MCP",
        description: "GitHub integration server",
        category: "Development",
        transport: "http",
        url: "https://github-mcp.example.com",
      };

      render(<CreateMCPServer {...defaultProps} prefillData={prefillData} />);

      await waitFor(() => {
        // Server name should be sanitized (hyphens replaced with underscores)
        const nameInput = getServerNameInput();
        expect(nameInput).toHaveValue("github_mcp");
      });
    });

    it("should preselect the catalog entry's auth type", async () => {
      const prefillData = {
        name: "granola",
        title: "Granola",
        description: "Meeting notes",
        category: "Productivity",
        transport: "http",
        url: "https://mcp.granola.ai/mcp",
        auth_type: "oauth2",
      };

      render(<CreateMCPServer {...defaultProps} prefillData={prefillData} />);

      expect(await screen.findByText("Authorization URL (optional)")).toBeInTheDocument();
    });

    it("should leave the auth type unset when the catalog entry names none", async () => {
      const prefillData = {
        name: "exa",
        title: "Exa",
        description: "Search",
        category: "Search",
        transport: "http",
        url: "https://mcp.exa.ai/mcp",
      };

      render(<CreateMCPServer {...defaultProps} prefillData={prefillData} />);

      await waitFor(() => expect(getServerNameInput()).toHaveValue("exa"));
      expect(screen.getByText("Select auth type")).toBeInTheDocument();
      expect(screen.queryByText("Authorization URL (optional)")).not.toBeInTheDocument();
    });

    it("should clear a preselected auth type when another catalog entry without one is picked", async () => {
      const base = { description: "", category: "Productivity", transport: "http" };
      const granola = {
        ...base,
        name: "granola",
        title: "Granola",
        url: "https://mcp.granola.ai/mcp",
        auth_type: "oauth2",
      };
      const exa = { ...base, name: "exa", title: "Exa", url: "https://mcp.exa.ai/mcp" };

      const { rerender } = render(<CreateMCPServer {...defaultProps} prefillData={granola} />);
      expect(await screen.findByText("Authorization URL (optional)")).toBeInTheDocument();

      rerender(<CreateMCPServer {...defaultProps} prefillData={exa} />);

      await waitFor(() => expect(getServerNameInput()).toHaveValue("exa"));
      expect(await screen.findByText("Select auth type")).toBeInTheDocument();
      expect(screen.queryByText("Authorization URL (optional)")).not.toBeInTheDocument();
    });

    const sqlitePrefill = {
      name: "sqlite",
      title: "SQLite",
      description: "Local database",
      category: "Databases",
      transport: "stdio",
      command: "uvx",
      args: ["mcp-server-sqlite"],
    };

    it("requires startup arguments before submitting an edited local preset", async () => {
      render(<CreateMCPServer {...defaultProps} prefillData={sqlitePrefill} stdioEnabled />);
      const field = await screen.findByRole("textbox", { name: /Stdio Configuration/ });
      const save = screen.getByRole("button", { name: "Add MCP Server" });
      fireEvent.change(field, { target: { value: JSON.stringify({ command: "node", args: [] }) } });
      await userEvent.click(save);
      expect(await screen.findByText("Enter at least one startup argument in the args array.")).toBeVisible();
      expect(networking.createMCPServer).not.toHaveBeenCalled();

      fireEvent.change(field, { target: { value: JSON.stringify({ command: "node", args: ["server.js"] }) } });
      await userEvent.click(save);
      await waitFor(() =>
        expect(networking.createMCPServer).toHaveBeenCalledWith(
          defaultProps.accessToken,
          expect.objectContaining({ command: "node", args: ["server.js"] }),
        ),
      );
    });

    it("explains that a catalog stdio server cannot be added while the proxy has stdio off", async () => {
      render(<CreateMCPServer {...defaultProps} prefillData={sqlitePrefill} stdioEnabled={false} />);

      expect(await screen.findByText("stdio is disabled on this proxy")).toBeInTheDocument();
    });

    it("shows no stdio banner for a catalog stdio server once stdio is enabled", async () => {
      render(<CreateMCPServer {...defaultProps} prefillData={sqlitePrefill} stdioEnabled />);

      await waitFor(() => expect(getServerNameInput()).toHaveValue("sqlite"));
      expect(screen.queryByText("stdio is disabled on this proxy")).not.toBeInTheDocument();
    });
  });

  describe("with back to discovery button", () => {
    it("should show back button and call onBackToDiscovery when clicked", async () => {
      const onBackToDiscovery = vi.fn();
      render(<CreateMCPServer {...defaultProps} onBackToDiscovery={onBackToDiscovery} />);

      // The back arrow button should be visible
      const backButton = screen.getByText("←");
      expect(backButton).toBeInTheDocument();

      await act(async () => {
        fireEvent.click(backButton);
      });

      expect(onBackToDiscovery).toHaveBeenCalledTimes(1);
    });
  });
});

describe("CreateMCPServer oauth2_flow persistence", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  const createdServer = {
    server_id: "new-server-oauth",
    server_name: "OAuth_Server",
    alias: "OAuth_Server",
    url: "https://example.com/mcp",
    transport: "http",
    auth_type: "oauth2",
    created_at: "2024-01-01T00:00:00Z",
    created_by: "user-1",
    updated_at: "2024-01-01T00:00:00Z",
    updated_by: "user-1",
  };

  async function setupHttpServerForm() {
    render(<CreateMCPServer {...defaultProps} />);
    await selectOption("Transport Type", "Streamable HTTP");
    await waitFor(() => {
      expect(screen.getByPlaceholderText("https://your-mcp-server.com")).toBeInTheDocument();
    });
    const nameInput = document.getElementById("server_name") as HTMLInputElement;
    await act(async () => {
      fireEvent.change(nameInput, { target: { value: "OAuth_Server" } });
    });
    const urlInput = screen.getByPlaceholderText("https://your-mcp-server.com");
    await act(async () => {
      fireEvent.change(urlInput, { target: { value: "https://example.com/mcp" } });
    });
  }

  async function submitCreate() {
    const submitButton = screen.getByRole("button", { name: "Add MCP Server" });
    await act(async () => {
      fireEvent.click(submitButton);
    });
    await waitFor(() => {
      expect(networking.createMCPServer).toHaveBeenCalledTimes(1);
    });
    const [, payload] = vi.mocked(networking.createMCPServer).mock.calls[0];
    return payload;
  }

  it("persists authorization_code for an interactive OAuth create", async () => {
    vi.mocked(networking.createMCPServer).mockResolvedValue(createdServer);
    await setupHttpServerForm();
    await selectOption("Authentication", "OAuth");
    await waitFor(() => {
      expect(screen.getByText("OAuth Flow Type")).toBeInTheDocument();
    });

    const payload = await submitCreate();
    expect(payload.auth_type).toBe("oauth2");
    expect(payload.oauth2_flow).toBe("authorization_code");
  });

  it.each(["custom", "catalog"])("persists client_credentials for a %s M2M OAuth server", async (source) => {
    vi.mocked(networking.createMCPServer).mockResolvedValue({ ...createdServer, oauth2_flow: "client_credentials" });
    if (source === "custom") {
      await setupHttpServerForm();
      await selectOption("Authentication", "OAuth");
    } else {
      const preset = {
        name: "oauth",
        title: "OAuth server",
        category: "Other",
        description: "",
        transport: "http",
        auth_type: "oauth2",
        url: "https://example.com/mcp",
      };
      render(<CreateMCPServer {...defaultProps} prefillData={preset} />);
      await userEvent.click(await screen.findByText("OAuth client and advanced settings"));
    }
    await waitFor(() => {
      expect(screen.getByText("OAuth Flow Type")).toBeInTheDocument();
    });
    await selectOption("OAuth Flow Type", "Machine-to-Machine (M2M)");
    await waitFor(() => {
      expect(screen.getByPlaceholderText("Enter OAuth client ID")).toBeInTheDocument();
    });
    await act(async () => {
      fireEvent.change(screen.getByPlaceholderText("Enter OAuth client ID"), { target: { value: "cid" } });
    });
    await act(async () => {
      fireEvent.change(screen.getByPlaceholderText("Enter OAuth client secret"), { target: { value: "csecret" } });
    });
    await act(async () => {
      fireEvent.change(screen.getByPlaceholderText("https://auth.example.com/oauth/token"), {
        target: { value: "https://auth.example.com/oauth/token" },
      });
    });

    const payload = await submitCreate();
    expect(payload.oauth2_flow).toBe("client_credentials");
  });

  // oauth2_flow branch coverage lives in createServerPayload.test.ts; the two cases above keep
  // the dropdown-to-payload wiring they uniquely prove.
});

describe("CreateMCPServer dcr_bridge toggle", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    oauthHook.tokenResponse = null;
    oauthHook.onTokenReceived = null;
  });

  const createdServer = {
    server_id: "new-cf-server",
    server_name: "CF_Server",
    alias: "CF_Server",
    url: "https://example.com/mcp",
    transport: "http",
    auth_type: "true_passthrough",
    created_at: "2024-01-01T00:00:00Z",
    created_by: "user-1",
    updated_at: "2024-01-01T00:00:00Z",
    updated_by: "user-1",
  };

  const getDcrToggle = () => screen.queryByRole("switch", { name: /Gateway-hosted sign-in \(DCR bridge\)/ });

  async function setupHttpServerForm() {
    render(<CreateMCPServer {...defaultProps} />);
    await selectOption("Transport Type", "Streamable HTTP");
    await waitFor(() => {
      expect(screen.getByPlaceholderText("https://your-mcp-server.com")).toBeInTheDocument();
    });
    await act(async () => {
      fireEvent.change(getServerNameInput(), { target: { value: "CF_Server" } });
    });
    await act(async () => {
      fireEvent.change(screen.getByPlaceholderText("https://your-mcp-server.com"), {
        target: { value: "https://example.com/mcp" },
      });
    });
  }

  async function submitCreate() {
    const submitButton = screen.getByRole("button", { name: "Add MCP Server" });
    await act(async () => {
      fireEvent.click(submitButton);
    });
    await waitFor(() => {
      expect(networking.createMCPServer).toHaveBeenCalledTimes(1);
    });
    const [, payload] = vi.mocked(networking.createMCPServer).mock.calls[0];
    return payload;
  }

  it.each([["True Pass-Through (no LiteLLM auth)"], ["OAuth Delegate (client-supplied upstream token)"]])(
    "renders the toggle default-checked when %s is selected",
    async (optionLabel) => {
      await setupHttpServerForm();

      await selectOption("Authentication", optionLabel);

      await waitFor(() => {
        expect(getDcrToggle()).toBeInTheDocument();
      });
      expect(screen.getByText("Gateway-hosted sign-in (DCR bridge)")).toBeInTheDocument();
      expect(getDcrToggle()).toHaveAttribute("aria-checked", "true");
    },
  );

  it.each([["None"], ["API Key"], ["OAuth"]])("does not render the toggle for %s", async (optionLabel) => {
    await setupHttpServerForm();

    await selectOption("Authentication", optionLabel);

    await waitFor(() => {
      expect(screen.queryByText("Gateway-hosted sign-in (DCR bridge)")).not.toBeInTheDocument();
    });
    expect(getDcrToggle()).not.toBeInTheDocument();
  });

  it("renders the toggle between the OAuth client fields and the Authorize button", async () => {
    await setupHttpServerForm();

    await selectOption("Authentication", "True Pass-Through (no LiteLLM auth)");

    await waitFor(() => {
      expect(getDcrToggle()).toBeInTheDocument();
    });
    const toggle = getDcrToggle() as HTMLElement;
    const secretInput = screen.getByPlaceholderText("Leave blank for public clients / PKCE");
    const authorizeButton = screen.getByRole("button", { name: "Authorize & Fetch Tools (browser-only)" });
    expect(secretInput.compareDocumentPosition(toggle) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(toggle.compareDocumentPosition(authorizeButton) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it.each([
    ["true_passthrough", "True Pass-Through (no LiteLLM auth)"],
    ["oauth_delegate", "OAuth Delegate (client-supplied upstream token)"],
  ])("sends dcr_bridge: true by default on create for %s", async (authType, optionLabel) => {
    vi.mocked(networking.createMCPServer).mockResolvedValue({ ...createdServer, auth_type: authType });
    await setupHttpServerForm();
    await selectOption("Authentication", optionLabel);
    await waitFor(() => {
      expect(getDcrToggle()).toBeInTheDocument();
    });

    const payload = await submitCreate();
    expect(payload.dcr_bridge).toBe(true);
  });

  it("sends an explicit dcr_bridge: false when the toggle is unchecked", async () => {
    vi.mocked(networking.createMCPServer).mockResolvedValue({ ...createdServer, auth_type: "oauth_delegate" });
    await setupHttpServerForm();
    await selectOption("Authentication", "OAuth Delegate (client-supplied upstream token)");
    await waitFor(() => {
      expect(getDcrToggle()).toBeInTheDocument();
    });

    await act(async () => {
      fireEvent.click(getDcrToggle()!);
    });
    expect(getDcrToggle()).toHaveAttribute("aria-checked", "false");

    const payload = await submitCreate();
    expect(payload.dcr_bridge).toBe(false);
  });

  // Forcing dcr_bridge false for every non-client-forwarded auth type is covered in
  // createServerPayload.test.ts. The two form-state cases below stay: they prove the field
  // unmounts on a switch away, and that the live value survives a client-forwarded swap.

  it("forces dcr_bridge: false when the auth type is switched away after toggling", async () => {
    vi.mocked(networking.createMCPServer).mockResolvedValue({ ...createdServer, auth_type: "none" });
    await setupHttpServerForm();
    await selectOption("Authentication", "True Pass-Through (no LiteLLM auth)");
    await waitFor(() => {
      expect(getDcrToggle()).toBeInTheDocument();
    });
    await act(async () => {
      fireEvent.click(getDcrToggle()!);
    });

    await selectOption("Authentication", "None");
    await waitFor(() => {
      expect(getDcrToggle()).not.toBeInTheDocument();
    });

    const payload = await submitCreate();
    expect(payload.dcr_bridge).toBe(false);
  });

  it("preserves the toggle value when switching between the two client-forwarded modes", async () => {
    vi.mocked(networking.createMCPServer).mockResolvedValue({ ...createdServer, auth_type: "oauth_delegate" });
    await setupHttpServerForm();
    await selectOption("Authentication", "True Pass-Through (no LiteLLM auth)");
    await waitFor(() => {
      expect(getDcrToggle()).toBeInTheDocument();
    });
    expect(getDcrToggle()).toHaveAttribute("aria-checked", "true");

    // The field is mounted in both client-forwarded modes, so switching between them keeps the
    // live toggle value rather than forcing it back to the default or to false.
    await selectOption("Authentication", "OAuth Delegate (client-supplied upstream token)");
    await waitFor(() => {
      expect(getDcrToggle()).toBeInTheDocument();
    });
    expect(getDcrToggle()).toHaveAttribute("aria-checked", "true");

    const payload = await submitCreate();
    expect(payload.dcr_bridge).toBe(true);
  });
});
