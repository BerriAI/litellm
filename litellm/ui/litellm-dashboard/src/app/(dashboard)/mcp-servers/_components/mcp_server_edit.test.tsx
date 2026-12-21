import React from "react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, waitFor, fireEvent, act } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import MCPServerEdit, { EDIT_OAUTH_UI_STATE_KEY } from "./mcp_server_edit";
import { setSecureItem } from "@/utils/secureStorage";
import * as networking from "@/components/networking";
import { ApiError } from "@/lib/http/client";
import { toast } from "@/lib/toast";
import { selectOption } from "./testUtils";

vi.mock("@/components/networking", () => ({
  updateMCPServer: vi.fn(),
  listMCPTools: vi.fn().mockResolvedValue({ tools: [], error: null }),
  storeMCPOAuthUserCredential: vi.fn().mockResolvedValue({}),
  testMCPToolsListRequest: vi.fn().mockResolvedValue({ tools: [], error: null }),
}));

const mockOauth: {
  status: string;
  tokenResponse: any;
  getTemporaryPayload: (() => Record<string, unknown> | null) | null;
  onTokenReceived:
    | ((
        token: Record<string, unknown> | null,
        registeredClient?: {
          client_id: string;
          client_secret?: string;
          dcr_issuer?: string;
          dcr_server_url?: string;
        },
      ) => void)
    | null;
  reset: ReturnType<typeof vi.fn>;
} = { status: "idle", tokenResponse: null, getTemporaryPayload: null, onTokenReceived: null, reset: vi.fn() };
vi.mock("@/hooks/useMcpOAuthFlow", () => ({
  useMcpOAuthFlow: (opts: {
    getTemporaryPayload?: () => Record<string, unknown> | null;
    onTokenReceived?: (
      token: Record<string, unknown> | null,
      registeredClient?: {
        client_id: string;
        client_secret?: string;
        dcr_issuer?: string;
        dcr_server_url?: string;
      },
    ) => void;
  }) => {
    mockOauth.getTemporaryPayload = opts?.getTemporaryPayload ?? null;
    mockOauth.onTokenReceived = opts?.onTokenReceived ?? null;
    return {
      startOAuthFlow: vi.fn(),
      status: mockOauth.status,
      error: null,
      tokenResponse: mockOauth.tokenResponse,
      reset: mockOauth.reset,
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
    existingAllowedTools,
    externalTools,
    externalError,
    onAllowedToolsChange,
    onToolAllowlistInteraction,
    onToolNameToDisplayNameChange,
    onToolNameToDescriptionChange,
  }: any) => (
    <div
      data-testid="mcp-tool-config"
      data-existing-allowed-tools={JSON.stringify(existingAllowedTools)}
      data-external-tools={JSON.stringify(externalTools)}
      data-external-error={externalError ?? ""}
    >
      <button
        type="button"
        onClick={() => {
          onToolAllowlistInteraction?.();
          onAllowedToolsChange([]);
        }}
      >
        Disable all tools
      </button>
      <button
        type="button"
        onClick={() => {
          onToolNameToDisplayNameChange({ read_user: "ReadUser" });
          onToolNameToDescriptionChange({ read_user: "Reads users" });
        }}
      >
        Set tool overrides
      </button>
      <button type="button" onClick={() => onToolNameToDescriptionChange({})}>
        Clear tool descriptions
      </button>
      <button
        type="button"
        onClick={() => {
          onToolNameToDisplayNameChange({ read_user: "Read User" });
        }}
      >
        Set invalid tool override
      </button>
    </div>
  ),
}));

const mockGetToken = vi.fn();
const mockIsTokenValid = vi.fn();
const mockSetToken = vi.fn();
const mockRemoveToken = vi.fn();
vi.mock("@/utils/mcpTokenStore", () => ({
  getToken: (...args: any[]) => mockGetToken(...args),
  isTokenValid: (...args: any[]) => mockIsTokenValid(...args),
  setToken: (...args: any[]) => mockSetToken(...args),
  removeToken: (...args: unknown[]) => mockRemoveToken(...args),
}));

// ── fixtures ──────────────────────────────────────────────────────────────────

const editRpm = () => fireEvent.change(screen.getByPlaceholderText("e.g. 60"), { target: { value: "7" } });

const interactiveOAuthServer = {
  server_id: "oauth_server_1",
  server_name: "OAuthServer",
  alias: "oauth_server", // underscores: hyphens fail validateMCPServerName
  description: "Interactive OAuth MCP server",
  transport: "http",
  url: "https://example.com/mcp",
  auth_type: "oauth2",
  // No token_url → edit form defaults to INTERACTIVE flow
  token_url: null,
  authorization_url: null,
  registration_url: null,
  created_at: "2024-01-01T00:00:00Z",
  created_by: "user-1",
  updated_at: "2024-01-01T00:00:00Z",
  updated_by: "user-1",
  mcp_access_groups: [],
};

// ── test suites ───────────────────────────────────────────────────────────────

describe("MCPServerEdit (stdio)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("should render without crashing", () => {
    render(
      <MCPServerEdit
        mcpServer={{
          server_id: "server-1",
          server_name: "TestServer",
          alias: "test",
          description: "desc",
          transport: "stdio",
          url: null,
          auth_type: "none",
          command: "npx",
          args: ["-y", "@circleci/mcp-server-circleci"],
          env: { CIRCLECI_TOKEN: "token" },
          created_at: "2024-01-01T00:00:00Z",
          created_by: "user-1",
          updated_at: "2024-01-01T00:00:00Z",
          updated_by: "user-1",
          mcp_access_groups: [],
        }}
        // Avoid triggering async tool fetch side-effects in this smoke test.
        accessToken={null}
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    expect(screen.getByRole("tab", { name: "Server Configuration" })).toBeInTheDocument();
  });

  it("should allow updating stdio transport configuration", async () => {
    const onCancel = vi.fn();
    const onSuccess = vi.fn();

    vi.mocked(networking.updateMCPServer).mockResolvedValue({
      server_id: "server-1",
      server_name: "TestServer",
      alias: "test",
      transport: "stdio",
      url: null,
      command: "npx",
      args: ["-y", "@circleci/mcp-server-circleci"],
      env: { CIRCLECI_TOKEN: "***" },
      created_at: "2024-01-01T00:00:00Z",
      created_by: "user-1",
      updated_at: "2024-01-01T00:00:00Z",
      updated_by: "user-1",
    });

    render(
      <MCPServerEdit
        mcpServer={{
          server_id: "server-1",
          server_name: "TestServer",
          alias: "test",
          description: "desc",
          transport: "stdio",
          url: null,
          auth_type: "none",
          command: "npx",
          args: ["-y", "@circleci/mcp-server-circleci"],
          env: { CIRCLECI_TOKEN: "token" },
          created_at: "2024-01-01T00:00:00Z",
          created_by: "user-1",
          updated_at: "2024-01-01T00:00:00Z",
          updated_by: "user-1",
          mcp_access_groups: [],
        }}
        accessToken="access-token"
        onCancel={onCancel}
        onSuccess={onSuccess}
        availableAccessGroups={[]}
      />,
    );

    // Stdio section should be visible
    expect(screen.getByLabelText("Command")).toBeInTheDocument();

    // URL field should not be visible when transport=stdio
    expect(screen.queryByText("MCP Server URL")).not.toBeInTheDocument();

    // Update env_json
    const envTextarea = screen.getByLabelText("Environment (JSON object)");
    await act(async () => {
      fireEvent.change(envTextarea, {
        target: {
          value: JSON.stringify({ CIRCLECI_TOKEN: "new-token", CIRCLECI_BASE_URL: "https://circleci.com" }, null, 2),
        },
      });
    });

    const saveButtons = screen.getAllByRole("button", { name: "Save Changes" });
    const saveButton = saveButtons[0];
    await act(async () => {
      fireEvent.click(saveButton);
    });

    await waitFor(() => {
      expect(networking.updateMCPServer).toHaveBeenCalledTimes(1);
    });

    const [_token, payload] = vi.mocked(networking.updateMCPServer).mock.calls[0];
    expect(_token).toBe("access-token");
    expect(payload).toEqual({
      server_id: "server-1",
      env: { CIRCLECI_TOKEN: "new-token", CIRCLECI_BASE_URL: "https://circleci.com" },
    });
  });
});

describe("MCPServerEdit (stdio disabled on the proxy)", () => {
  const stdioServer = {
    server_id: "server-1",
    server_name: "TestServer",
    alias: "test",
    transport: "stdio",
    url: null,
    auth_type: "none",
    command: "npx",
    args: ["-y", "@circleci/mcp-server-circleci"],
    created_at: "2024-01-01T00:00:00Z",
    created_by: "user-1",
    updated_at: "2024-01-01T00:00:00Z",
    updated_by: "user-1",
    mcp_access_groups: [],
  };
  const renderEdit = (mcpServer: object, stdioEnabled: boolean) =>
    render(
      <MCPServerEdit
        mcpServer={mcpServer as React.ComponentProps<typeof MCPServerEdit>["mcpServer"]}
        accessToken={null}
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
        stdioEnabled={stdioEnabled}
      />,
    );

  it("explains why an existing stdio server cannot run or be saved as stdio", () => {
    renderEdit(stdioServer, false);

    expect(screen.getByText("stdio is disabled on this proxy")).toBeInTheDocument();
    expect(screen.getByText(/Set LITELLM_ENABLE_MCP_STDIO=true on the proxy and restart/)).toBeInTheDocument();
  });

  it("shows no banner for a stdio server once stdio is enabled", () => {
    renderEdit(stdioServer, true);

    expect(screen.getByLabelText("Command")).toBeInTheDocument();
    expect(screen.queryByText("stdio is disabled on this proxy")).not.toBeInTheDocument();
  });

  it("shows no banner for a non-stdio server while stdio is disabled", () => {
    renderEdit({ ...stdioServer, transport: "http", url: "https://mcp.example.com/mcp" }, false);

    expect(screen.getByRole("tab", { name: "Server Configuration" })).toBeInTheDocument();
    expect(screen.queryByText("stdio is disabled on this proxy")).not.toBeInTheDocument();
  });
});

describe("MCPServerEdit (delegate auth)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("should clear delegate auth flag when switching an oauth2 server to another auth type", async () => {
    vi.mocked(networking.updateMCPServer).mockResolvedValue({
      ...interactiveOAuthServer,
      auth_type: "none",
      delegate_auth_to_upstream: false,
    });

    render(
      <MCPServerEdit
        mcpServer={{
          ...interactiveOAuthServer,
          delegate_auth_to_upstream: true,
        }}
        accessToken="access-token"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    await selectOption("Authentication", "None");

    const saveButtons = screen.getAllByRole("button", { name: "Save Changes" });
    await act(async () => {
      fireEvent.click(saveButtons[0]);
    });

    await waitFor(() => {
      expect(networking.updateMCPServer).toHaveBeenCalledTimes(1);
    });

    const [, payload] = vi.mocked(networking.updateMCPServer).mock.calls[0];
    expect(payload.auth_type).toBe("none");
    expect(payload.delegate_auth_to_upstream).toBe(false);
  });
});

describe("MCPServerEdit (true passthrough warning)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  const renderWithAuthType = (authType: string) =>
    render(
      <MCPServerEdit
        mcpServer={{
          ...interactiveOAuthServer,
          auth_type: authType,
        }}
        accessToken="access-token"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

  it("warns that LiteLLM auth is disabled for a true_passthrough server", async () => {
    renderWithAuthType("true_passthrough");

    await waitFor(() => {
      expect(screen.getByText("True Pass-Through disables LiteLLM authentication for this server")).toBeInTheDocument();
    });
  });

  it("does not warn for an oauth_delegate server", async () => {
    renderWithAuthType("oauth_delegate");

    await waitFor(() => {
      expect(screen.getAllByRole("button", { name: "Save Changes" }).length).toBeGreaterThan(0);
    });
    expect(
      screen.queryByText("True Pass-Through disables LiteLLM authentication for this server"),
    ).not.toBeInTheDocument();
  });

  it("browser-authorize temp payload uses the selected auth_type, not the stored one", async () => {
    // Stored server is oauth2; the admin switches the dropdown to true_passthrough before saving.
    // The temp OAuth-relay payload must reflect the selection so the exchange is treated as
    // browser-held (no DB persistence), matching onTokenReceived and the create form.
    render(
      <MCPServerEdit
        mcpServer={{ ...interactiveOAuthServer, auth_type: "oauth2" }}
        accessToken="access-token"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    await selectOption("Authentication", "True Pass-Through (no LiteLLM auth)");

    await waitFor(() => {
      expect(mockOauth.getTemporaryPayload).toBeTruthy();
    });
    const payload = mockOauth.getTemporaryPayload!();
    expect(payload).toBeTruthy();
    expect(payload?.auth_type).toBe("true_passthrough");
  });
});

describe("MCPServerEdit (OAuth authorize temp payload)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("forwards issuer/authorization_url/token_url/registration_url to the temp OAuth session payload", async () => {
    // Without these fields the ephemeral server the temp OAuth session endpoint builds has no
    // admin-configured OAuth endpoints on it, discovery falls back to (and fails against) the
    // plain server url, and Authorize & Fetch Token 400s with "authorization url is not
    // configured" even though the saved server (and the visible form) has all four fields filled in.
    render(
      <MCPServerEdit
        mcpServer={{
          ...interactiveOAuthServer,
          issuer: "https://github.com/login/oauth",
          authorization_url: "https://github.com/login/oauth/authorize",
          token_url: "https://github.com/login/oauth/access_token",
          registration_url: "https://github.com/login/oauth/register",
        }}
        accessToken="access-token"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    await waitFor(() => {
      expect(mockOauth.getTemporaryPayload).toBeTruthy();
    });
    const payload = mockOauth.getTemporaryPayload!();
    expect(payload).toBeTruthy();
    expect(payload?.issuer).toBe("https://github.com/login/oauth");
    expect(payload?.authorization_url).toBe("https://github.com/login/oauth/authorize");
    expect(payload?.token_url).toBe("https://github.com/login/oauth/access_token");
    expect(payload?.registration_url).toBe("https://github.com/login/oauth/register");
  });
});

describe("MCPServerEdit (auth type switch)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("clears stale oauth2 endpoint overrides when switching to token exchange", async () => {
    vi.mocked(networking.updateMCPServer).mockResolvedValue({
      ...interactiveOAuthServer,
      auth_type: "oauth2_token_exchange",
    });

    render(
      <MCPServerEdit
        mcpServer={{
          ...interactiveOAuthServer,
          token_url: "https://old-idp.example.com/oauth/token",
          authorization_url: "https://old-idp.example.com/oauth/authorize",
          registration_url: "https://old-idp.example.com/oauth/register",
        }}
        accessToken="access-token"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    await selectOption("Authentication", "OAuth Token Exchange (OBO)");

    const saveButtons = screen.getAllByRole("button", { name: "Save Changes" });
    await act(async () => {
      fireEvent.click(saveButtons[0]);
    });

    await waitFor(() => {
      expect(networking.updateMCPServer).toHaveBeenCalledTimes(1);
    });

    const [, payload] = vi.mocked(networking.updateMCPServer).mock.calls[0];
    expect(payload.auth_type).toBe("oauth2_token_exchange");
    expect(payload.token_url).toBeNull();
    expect(payload.authorization_url).toBeNull();
    expect(payload.registration_url).toBeNull();
  });

  it("keeps oauth2 endpoint overrides when the auth type is unchanged", async () => {
    vi.mocked(networking.updateMCPServer).mockResolvedValue({ ...interactiveOAuthServer });

    render(
      <MCPServerEdit
        mcpServer={{
          ...interactiveOAuthServer,
          token_url: "https://idp.example.com/oauth/token",
        }}
        accessToken="access-token"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    editRpm();
    const saveButtons = screen.getAllByRole("button", { name: "Save Changes" });
    await act(async () => {
      fireEvent.click(saveButtons[0]);
    });

    await waitFor(() => {
      expect(networking.updateMCPServer).toHaveBeenCalledTimes(1);
    });

    const [, payload] = vi.mocked(networking.updateMCPServer).mock.calls[0];
    expect(payload).toEqual({ server_id: "oauth_server_1", rpm: 7 });
  });
});

describe("MCPServerEdit OAuth token invalidation", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockOauth.status = "idle";
  });

  const renderOAuthEdit = () =>
    render(
      <MCPServerEdit
        mcpServer={{ ...interactiveOAuthServer }}
        accessToken="access-token"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

  it.each(["authorizing", "exchanging"])("blocks Save while OAuth is %s", async (status) => {
    mockOauth.status = status;
    vi.mocked(networking.updateMCPServer).mockResolvedValue({ ...interactiveOAuthServer });
    const view = renderOAuthEdit();
    const save = screen.getAllByRole("button", { name: "Save Changes" })[0];
    expect(save).toBeDisabled();
    await act(async () => {
      fireEvent.submit(screen.getByRole("form", { name: "Edit MCP server" }));
    });
    expect(networking.updateMCPServer).not.toHaveBeenCalled();
    act(() => {
      mockOauth.onTokenReceived?.(
        { access_token: "new-token" },
        {
          client_id: "new-client",
          dcr_issuer: "https://new.example",
          dcr_server_url: "https://new.example/mcp",
        },
      );
    });
    mockOauth.status = "success";
    view.rerender(
      <MCPServerEdit
        mcpServer={{ ...interactiveOAuthServer }}
        accessToken="access-token"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );
    expect(screen.getAllByRole("button", { name: "Save Changes" })[0]).toBeEnabled();
    await act(async () => {
      fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
    });
    await waitFor(() => expect(networking.updateMCPServer).toHaveBeenCalledTimes(1));
    expect(vi.mocked(networking.updateMCPServer).mock.calls[0][1].credentials).toMatchObject({
      client_id: "new-client",
      dcr_issuer: "https://new.example",
    });
  });

  it.each(["Save Changes", "Cancel"])("keeps a newly registered client isolated until %s", async (action) => {
    vi.mocked(networking.updateMCPServer).mockResolvedValue({ ...interactiveOAuthServer });
    renderOAuthEdit();
    act(() => {
      mockOauth.onTokenReceived?.(
        { access_token: "new-token" },
        {
          client_id: "new-client",
          client_secret: "new-secret",
          dcr_issuer: "https://new.example",
          dcr_server_url: "https://new.example/mcp",
        },
      );
    });
    expect(networking.updateMCPServer).not.toHaveBeenCalled();
    await act(async () => {
      fireEvent.click(screen.getAllByRole("button", { name: action })[0]);
    });
    if (action === "Cancel") {
      expect(networking.updateMCPServer).not.toHaveBeenCalled();
      return;
    }
    await waitFor(() => expect(networking.updateMCPServer).toHaveBeenCalledTimes(1));
    expect(vi.mocked(networking.updateMCPServer).mock.calls[0][1].credentials).toMatchObject({
      client_id: "new-client",
      client_secret: "new-secret",
      dcr_issuer: "https://new.example",
    });
  });

  it("invalidates a session-authorized token when the transport switches to stdio", async () => {
    // Switching to stdio clears url/auth_type via programmatic form.setFieldsValue, which antd does
    // not report through onValuesChange; the explicit recheck in handleTransportChange must catch it.
    // Regression: the token used to survive this switch (sessionStorage + hook state kept the old
    // token minted for the http url).
    renderOAuthEdit();

    act(() => {
      mockOauth.onTokenReceived?.({ access_token: "tok-1" });
    });
    mockOauth.reset.mockClear();

    await selectOption("Transport Type", "Standard Input/Output (stdio)");

    await waitFor(() => expect(mockOauth.reset).toHaveBeenCalled());
    expect(mockRemoveToken).toHaveBeenCalledWith("oauth_server_1", undefined);
  });

  it("invalidates a session-authorized token when the server URL changes", async () => {
    renderOAuthEdit();

    act(() => {
      mockOauth.onTokenReceived?.({ access_token: "tok-1" });
    });
    mockOauth.reset.mockClear();

    const urlInput = screen.getByPlaceholderText("https://your-mcp-server.com");
    await act(async () => {
      fireEvent.change(urlInput, { target: { value: "https://other.example.com/mcp" } });
    });

    await waitFor(() => expect(mockOauth.reset).toHaveBeenCalled());
    expect(mockRemoveToken).toHaveBeenCalledWith("oauth_server_1", undefined);
  });

  it("previews tools with a staged interactive OAuth token before it is saved", async () => {
    // Regression: for authorization_code the fetch went by server_id only, relying on the stored DB
    // credential, so a token authorized in this edit session gave an empty preview until the admin
    // saved; the create form previews the identical state via the config-based preview endpoint.
    mockOauth.tokenResponse = { access_token: "staged-obo-tok" };

    renderOAuthEdit();

    await waitFor(() => {
      expect(vi.mocked(networking.testMCPToolsListRequest)).toHaveBeenCalledWith(
        "access-token",
        // oauth2_flow must be explicit: the preview endpoint infers client_credentials from
        // inherited client_id/client_secret/token_url and would strip the staged bearer.
        expect.objectContaining({
          server_id: "oauth_server_1",
          url: "https://example.com/mcp",
          oauth2_flow: "authorization_code",
        }),
        "staged-obo-tok",
      );
    });
    expect(networking.listMCPTools).not.toHaveBeenCalled();
    // Previewing must stay stateless: the staged token is committed only by an explicit Save
    // (storeMCPOAuthUserCredential for authorization_code, setToken for the client-forwarded modes).
    expect(networking.storeMCPOAuthUserCredential).not.toHaveBeenCalled();
    expect(mockSetToken).not.toHaveBeenCalled();
    expect(networking.updateMCPServer).not.toHaveBeenCalled();
    mockOauth.tokenResponse = null;
  });

  it("previews an OpenAPI server's staged token against its spec_path", async () => {
    mockOauth.tokenResponse = { access_token: "staged-obo-tok" };

    render(
      <MCPServerEdit
        mcpServer={{
          ...interactiveOAuthServer,
          transport: "openapi",
          url: null,
          spec_path: "https://example.com/openapi.json",
        }}
        accessToken="access-token"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    await waitFor(() => {
      expect(vi.mocked(networking.testMCPToolsListRequest)).toHaveBeenCalledWith(
        "access-token",
        expect.objectContaining({ spec_path: "https://example.com/openapi.json" }),
        "staged-obo-tok",
      );
    });
    mockOauth.tokenResponse = null;
  });

  it("keeps the admin's in-flight endpoint edits when the token is invalidated", async () => {
    // Regression: invalidation used to form.resetFields the endpoint fields; with the edit Form's
    // initialValues that silently reverted an admin-corrected token_url back to the saved (wrong)
    // value while still looking plausible. Only credentials (the minted material) may be wiped.
    renderOAuthEdit();

    const tokenUrlInput = screen.getByPlaceholderText("https://example.com/oauth/token");
    await act(async () => {
      fireEvent.change(tokenUrlInput, { target: { value: "https://corrected.example.com/token" } });
    });

    act(() => {
      mockOauth.onTokenReceived?.({ access_token: "tok-1" });
    });
    mockOauth.reset.mockClear();

    const urlInput = screen.getByPlaceholderText("https://your-mcp-server.com");
    await act(async () => {
      fireEvent.change(urlInput, { target: { value: "https://moved.example.com/mcp" } });
    });

    await waitFor(() => expect(mockOauth.reset).toHaveBeenCalled());
    expect((screen.getByPlaceholderText("https://example.com/oauth/token") as HTMLInputElement).value).toBe(
      "https://corrected.example.com/token",
    );
  });

  it("keeps a session-authorized token on an http to sse switch with the same url", async () => {
    // Same url means the same resource/audience (RFC 8707): the minted token is still valid, so a
    // pure transport swap between the two MCP wire protocols must not force a re-authorize.
    renderOAuthEdit();

    act(() => {
      mockOauth.onTokenReceived?.({ access_token: "tok-1" });
    });
    mockOauth.reset.mockClear();

    await selectOption("Transport Type", "Server-Sent Events (SSE)");

    expect(mockOauth.reset).not.toHaveBeenCalled();
    expect(mockRemoveToken).not.toHaveBeenCalled();
  });
});

describe("MCPServerEdit (tool allowlist)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("treats legacy empty allowed_tools as unrestricted", () => {
    render(
      <MCPServerEdit
        mcpServer={{
          ...interactiveOAuthServer,
          allowed_tools: [],
          mcp_info: { server_name: "OAuthServer" },
        }}
        accessToken={null}
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    expect(screen.getByTestId("mcp-tool-config")).toHaveAttribute("data-existing-allowed-tools", "null");
  });

  it("honors enforced empty allowed_tools", () => {
    render(
      <MCPServerEdit
        mcpServer={{
          ...interactiveOAuthServer,
          allowed_tools: [],
          mcp_info: { server_name: "OAuthServer", tool_allowlist_enforced: true },
        }}
        accessToken={null}
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    expect(screen.getByTestId("mcp-tool-config")).toHaveAttribute("data-existing-allowed-tools", "[]");
  });

  it.each([{ tools: [] }, { tools: ["alpha"] }])(
    "enforces an empty allowlist after disabling legacy tools %j",
    async ({ tools }) => {
      vi.mocked(networking.updateMCPServer).mockResolvedValue({
        ...interactiveOAuthServer,
        allowed_tools: [],
        mcp_info: { server_name: "OAuthServer", tool_allowlist_enforced: true },
      });

      render(
        <MCPServerEdit
          mcpServer={{
            ...interactiveOAuthServer,
            allowed_tools: tools,
            mcp_info: { server_name: "OAuthServer" },
          }}
          accessToken="access-token"
          onCancel={vi.fn()}
          onSuccess={vi.fn()}
          availableAccessGroups={[]}
        />,
      );

      await act(async () => {
        fireEvent.click(screen.getByRole("button", { name: "Disable all tools" }));
      });

      const saveButtons = screen.getAllByRole("button", { name: "Save Changes" });
      await act(async () => {
        fireEvent.click(saveButtons[0]);
      });

      await waitFor(() => {
        expect(networking.updateMCPServer).toHaveBeenCalledTimes(1);
      });

      const [, payload] = vi.mocked(networking.updateMCPServer).mock.calls[0];
      expect(payload.mcp_info.tool_allowlist_enforced).toBe(true);
      expect(payload.allowed_tools).toEqual([]);
    },
  );

  it("saves tool overrides for legacy unrestricted servers", async () => {
    vi.mocked(networking.updateMCPServer).mockResolvedValue({
      ...interactiveOAuthServer,
      tool_name_to_display_name: { read_user: "ReadUser" },
      tool_name_to_description: { read_user: "Reads users" },
    });

    render(
      <MCPServerEdit
        mcpServer={{
          ...interactiveOAuthServer,
          allowed_tools: [],
          mcp_info: { server_name: "OAuthServer" },
        }}
        accessToken="access-token"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Set tool overrides" }));
    });

    const saveButtons = screen.getAllByRole("button", { name: "Save Changes" });
    await act(async () => {
      fireEvent.click(saveButtons[0]);
    });

    await waitFor(() => {
      expect(networking.updateMCPServer).toHaveBeenCalledTimes(1);
    });

    const [, payload] = vi.mocked(networking.updateMCPServer).mock.calls[0];
    expect(payload).not.toHaveProperty("mcp_info");
    expect(payload.allowed_tools).toBeUndefined();
    expect(payload.tool_name_to_display_name).toEqual({ read_user: "ReadUser" });
    expect(payload.tool_name_to_description).toEqual({ read_user: "Reads users" });
  });

  it("blocks save and does not call the API when a tool display name contains a space", async () => {
    render(
      <MCPServerEdit
        mcpServer={{
          ...interactiveOAuthServer,
          allowed_tools: [],
          mcp_info: { server_name: "OAuthServer" },
        }}
        accessToken="access-token"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Set invalid tool override" }));
    });

    const saveButtons = screen.getAllByRole("button", { name: "Save Changes" });
    await act(async () => {
      fireEvent.click(saveButtons[0]);
    });

    expect(networking.updateMCPServer).not.toHaveBeenCalled();
  });
});

describe("MCPServerEdit (interactive OAuth)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("renders Token Validation Rules and Token Storage TTL fields for interactive OAuth server", async () => {
    render(
      <MCPServerEdit
        mcpServer={interactiveOAuthServer}
        accessToken={null}
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    await waitFor(() => {
      expect(screen.getByText("Token Validation Rules (optional)")).toBeInTheDocument();
      expect(screen.getByText("Token Storage TTL (seconds, optional)")).toBeInTheDocument();
    });
  });

  // Note: The M2M flow hiding logic is tested via OAuthFormFields.test.tsx (isM2M prop directly),
  // since a mounted-values read doesn't synchronously reflect the seeded defaults in jsdom.

  it("pre-populates token_validation_json from existing server token_validation", async () => {
    const tokenValidation = { organization: "my-org", "team.id": "123" };

    render(
      <MCPServerEdit
        mcpServer={{ ...interactiveOAuthServer, token_validation: tokenValidation }}
        accessToken={null}
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    await waitFor(() => {
      const textarea = document.getElementById("token_validation_json") as HTMLTextAreaElement;
      expect(textarea).not.toBeNull();
      const parsed = JSON.parse(textarea.value);
      expect(parsed).toEqual(tokenValidation);
    });
  });

  it("includes token_validation in update payload when token_validation_json is filled", async () => {
    const onSuccess = vi.fn();
    vi.mocked(networking.updateMCPServer).mockResolvedValue({
      ...interactiveOAuthServer,
      token_validation: { organization: "my-org" },
    });

    render(
      <MCPServerEdit
        mcpServer={interactiveOAuthServer}
        accessToken="access-token"
        onCancel={vi.fn()}
        onSuccess={onSuccess}
        availableAccessGroups={[]}
      />,
    );

    // Wait for the form to mount and the token_validation_json field to appear
    await waitFor(() => {
      expect(screen.getByText("Token Validation Rules (optional)")).toBeInTheDocument();
    });

    const textarea = document.getElementById("token_validation_json") as HTMLTextAreaElement;
    await act(async () => {
      fireEvent.change(textarea, { target: { value: '{"organization": "my-org"}' } });
    });

    const saveButtons = screen.getAllByRole("button", { name: "Save Changes" });
    await act(async () => {
      fireEvent.click(saveButtons[0]);
    });

    await waitFor(() => {
      expect(networking.updateMCPServer).toHaveBeenCalledTimes(1);
    });

    const [, payload] = vi.mocked(networking.updateMCPServer).mock.calls[0];
    expect(payload.token_validation).toEqual({ organization: "my-org" });
  });

  it("includes credentials.token_endpoint_auth_method in update payload when client_secret_basic is selected", async () => {
    vi.mocked(networking.updateMCPServer).mockResolvedValue(interactiveOAuthServer);

    render(
      <MCPServerEdit
        mcpServer={interactiveOAuthServer}
        accessToken="access-token"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    await waitFor(() => {
      expect(screen.getByText("Token Endpoint Auth Method (optional)")).toBeInTheDocument();
    });

    await selectOption("Token Endpoint Auth Method (optional)", "Client Secret Basic");

    const saveButtons = screen.getAllByRole("button", { name: "Save Changes" });
    await act(async () => {
      fireEvent.click(saveButtons[0]);
    });

    await waitFor(() => {
      expect(networking.updateMCPServer).toHaveBeenCalledTimes(1);
    });

    const [, payload] = vi.mocked(networking.updateMCPServer).mock.calls[0];
    expect(payload.credentials?.token_endpoint_auth_method).toBe("client_secret_basic");
  });

  it("omits token_endpoint_auth_method from the update payload when the selector is left blank", async () => {
    vi.mocked(networking.updateMCPServer).mockResolvedValue(interactiveOAuthServer);

    render(
      <MCPServerEdit
        mcpServer={interactiveOAuthServer}
        accessToken="access-token"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    await waitFor(() => {
      expect(screen.getByText("Token Endpoint Auth Method (optional)")).toBeInTheDocument();
    });

    editRpm();
    const saveButtons = screen.getAllByRole("button", { name: "Save Changes" });
    await act(async () => {
      fireEvent.click(saveButtons[0]);
    });

    await waitFor(() => {
      expect(networking.updateMCPServer).toHaveBeenCalledTimes(1);
    });

    const [, payload] = vi.mocked(networking.updateMCPServer).mock.calls[0];
    expect(payload.credentials?.token_endpoint_auth_method).toBeUndefined();
  });

  it("does not include token_validation in payload when field is empty and server had none", async () => {
    vi.mocked(networking.updateMCPServer).mockResolvedValue(interactiveOAuthServer);

    render(
      <MCPServerEdit
        mcpServer={interactiveOAuthServer}
        accessToken="access-token"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    await waitFor(() => {
      expect(screen.getByText("Token Validation Rules (optional)")).toBeInTheDocument();
    });

    // Leave token_validation_json empty
    editRpm();
    const saveButtons = screen.getAllByRole("button", { name: "Save Changes" });
    await act(async () => {
      fireEvent.click(saveButtons[0]);
    });

    await waitFor(() => {
      expect(networking.updateMCPServer).toHaveBeenCalledTimes(1);
    });

    const [, payload] = vi.mocked(networking.updateMCPServer).mock.calls[0];
    expect(payload.token_validation).toBeUndefined();
  });

  it("sends token_validation: null to clear an existing value when textarea is cleared", async () => {
    vi.mocked(networking.updateMCPServer).mockResolvedValue({
      ...interactiveOAuthServer,
      token_validation: null,
    });

    render(
      <MCPServerEdit
        mcpServer={{ ...interactiveOAuthServer, token_validation: { organization: "old-org" } }}
        accessToken="access-token"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    await waitFor(() => {
      const textarea = document.getElementById("token_validation_json") as HTMLTextAreaElement;
      expect(textarea?.value).toContain("old-org");
    });

    // Clear the textarea
    const textarea = document.getElementById("token_validation_json") as HTMLTextAreaElement;
    await act(async () => {
      fireEvent.change(textarea, { target: { value: "" } });
    });

    const saveButtons = screen.getAllByRole("button", { name: "Save Changes" });
    await act(async () => {
      fireEvent.click(saveButtons[0]);
    });

    await waitFor(() => {
      expect(networking.updateMCPServer).toHaveBeenCalledTimes(1);
    });

    const [, payload] = vi.mocked(networking.updateMCPServer).mock.calls[0];
    // null signals the backend to clear the existing validation rules
    expect(payload.token_validation).toBeNull();
  });

  it("shows inline validation error and does not submit on invalid JSON in token_validation_json", async () => {
    render(
      <MCPServerEdit
        mcpServer={interactiveOAuthServer}
        accessToken="access-token"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    await waitFor(() => {
      expect(screen.getByText("Token Validation Rules (optional)")).toBeInTheDocument();
    });

    const textarea = document.getElementById("token_validation_json") as HTMLTextAreaElement;
    await act(async () => {
      fireEvent.change(textarea, { target: { value: "{ bad json" } });
    });

    const saveButtons = screen.getAllByRole("button", { name: "Save Changes" });
    await act(async () => {
      fireEvent.click(saveButtons[0]);
    });

    // The field's inline validator intercepts invalid JSON before handleSave runs,
    // so the inline error message appears and updateMCPServer is never called.
    await waitFor(() => {
      expect(screen.getByText("Must be valid JSON")).toBeInTheDocument();
    });
    expect(networking.updateMCPServer).not.toHaveBeenCalled();
  });

  it("includes token_storage_ttl_seconds in payload when set", async () => {
    vi.mocked(networking.updateMCPServer).mockResolvedValue({
      ...interactiveOAuthServer,
      token_storage_ttl_seconds: 7200,
    });

    render(
      <MCPServerEdit
        mcpServer={{ ...interactiveOAuthServer, token_storage_ttl_seconds: 7200 }}
        accessToken="access-token"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    await waitFor(() => {
      expect(screen.getByText("Token Storage TTL (seconds, optional)")).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText(/^Token Storage TTL/), { target: { value: "3600" } });
    const saveButtons = screen.getAllByRole("button", { name: "Save Changes" });
    await act(async () => {
      fireEvent.click(saveButtons[0]);
    });

    await waitFor(() => {
      expect(networking.updateMCPServer).toHaveBeenCalledTimes(1);
    });

    const [, payload] = vi.mocked(networking.updateMCPServer).mock.calls[0];
    expect(payload.token_storage_ttl_seconds).toBe(3600);
  });
});

describe("MCPServerEdit (resource indicator)", () => {
  const RESOURCE_PLACEHOLDER = "auto, or https://mcp.example.com/mcp";
  const serverWithResource = {
    ...interactiveOAuthServer,
    credentials: { upstream_resource: "api://finance-api/.default" },
  };

  beforeEach(() => {
    vi.clearAllMocks();
    mockOauth.tokenResponse = null;
    vi.mocked(networking.updateMCPServer).mockResolvedValue({ ...serverWithResource });
  });

  async function renderAndSave() {
    render(
      <MCPServerEdit
        mcpServer={serverWithResource}
        accessToken="access-token"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );
    const input = await screen.findByPlaceholderText(RESOURCE_PLACEHOLDER);
    await waitFor(() => expect(input).toHaveValue("api://finance-api/.default"));
    return async () => {
      await act(async () => {
        fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
      });
      await waitFor(() => {
        expect(networking.updateMCPServer).toHaveBeenCalledTimes(1);
      });
      const [, payload] = vi.mocked(networking.updateMCPServer).mock.calls[0];
      return payload;
    };
  }

  // Regression: the edit form hand-rolled its own OAuth fields and never mounted this one, while the
  // submit path re-added every missing admin-config key as an explicit null. Saving any unrelated
  // change therefore wiped a configured resource indicator.
  it("leaves an untouched resource indicator alone instead of clearing it", async () => {
    const save = await renderAndSave();
    editRpm();
    const payload = await save();
    expect(payload).not.toHaveProperty("credentials");
  });

  it("sends an explicit null when the admin empties the field, so the backend merge clears it", async () => {
    const save = await renderAndSave();
    await act(async () => {
      fireEvent.change(screen.getByPlaceholderText(RESOURCE_PLACEHOLDER), { target: { value: "" } });
    });
    const payload = await save();
    expect(payload.credentials?.upstream_resource).toBeNull();
  });
});

describe("MCPServerEdit (tool list fetch)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(networking.listMCPTools).mockResolvedValue({ tools: [], error: null });
    mockOauth.tokenResponse = null;
  });

  it("loads an OBO server's tools via GET listMCPTools with no passthrough headers", async () => {
    vi.mocked(networking.listMCPTools).mockResolvedValue({
      tools: [{ name: "read_user" }],
      error: null,
    });

    render(
      <MCPServerEdit
        mcpServer={interactiveOAuthServer}
        accessToken="access-token"
        userID="user-1"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    await waitFor(() => {
      // includeDisabledTools=true so the config screen gets the full catalog.
      expect(networking.listMCPTools).toHaveBeenCalledWith("access-token", "oauth_server_1", undefined, true);
    });
    // OBO uses the backend-stored token; the browser passthrough store is never consulted.
    expect(mockIsTokenValid).not.toHaveBeenCalled();

    await waitFor(() => {
      expect(screen.getByTestId("mcp-tool-config")).toHaveAttribute(
        "data-external-tools",
        JSON.stringify([{ name: "read_user" }]),
      );
    });
  });

  it("forwards the sessionStorage token as the x-mcp passthrough header for a passthrough server", async () => {
    mockIsTokenValid.mockReturnValue(true);
    mockGetToken.mockReturnValue({ access_token: "browser-token" });

    render(
      <MCPServerEdit
        mcpServer={{ ...interactiveOAuthServer, delegate_auth_to_upstream: true }}
        accessToken="access-token"
        userID="user-1"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    await waitFor(() => {
      expect(networking.listMCPTools).toHaveBeenCalledWith(
        "access-token",
        "oauth_server_1",
        { "x-mcp-oauth_server-authorization": "Bearer browser-token" },
        true,
      );
    });
    expect(mockGetToken).toHaveBeenCalledWith("oauth_server_1", "user-1");
  });

  it("forwards the sessionStorage token as the x-mcp header for an oauth_delegate server", async () => {
    mockIsTokenValid.mockReturnValue(true);
    mockGetToken.mockReturnValue({ access_token: "browser-token" });

    render(
      <MCPServerEdit
        mcpServer={{ ...interactiveOAuthServer, auth_type: "oauth_delegate" }}
        accessToken="access-token"
        userID="user-1"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    await waitFor(() => {
      expect(networking.listMCPTools).toHaveBeenCalledWith(
        "access-token",
        "oauth_server_1",
        { "x-mcp-oauth_server-authorization": "Bearer browser-token" },
        true,
      );
    });
    expect(mockGetToken).toHaveBeenCalledWith("oauth_server_1", "user-1");
  });

  it("prompts for the browser-only authorize when a true_passthrough server has no token", async () => {
    mockIsTokenValid.mockReturnValue(false);

    render(
      <MCPServerEdit
        mcpServer={{ ...interactiveOAuthServer, auth_type: "true_passthrough" }}
        accessToken="access-token"
        userID="user-1"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    await waitFor(() => {
      expect(screen.getByTestId("mcp-tool-config")).toHaveAttribute(
        "data-external-error",
        expect.stringContaining("Authorize with the upstream (browser-only"),
      );
    });
    expect(networking.listMCPTools).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Authorize & Fetch Tools (browser-only)" })).toBeInTheDocument();
  });

  it("uses the staged OAuth token to load passthrough tools after authorize", async () => {
    const passthroughServer = { ...interactiveOAuthServer, delegate_auth_to_upstream: true };
    mockIsTokenValid.mockReturnValue(false);
    vi.mocked(networking.listMCPTools).mockResolvedValue({
      tools: [{ name: "read_user" }],
      error: null,
    });

    const props = {
      mcpServer: passthroughServer,
      accessToken: "access-token",
      userID: "user-1",
      onCancel: vi.fn(),
      onSuccess: vi.fn(),
      availableAccessGroups: [],
    };

    const { rerender } = render(<MCPServerEdit {...props} />);

    await waitFor(() => {
      expect(screen.getByTestId("mcp-tool-config")).toHaveAttribute(
        "data-external-error",
        expect.stringContaining("Authenticate with this server in the Tools tab"),
      );
    });
    expect(networking.listMCPTools).not.toHaveBeenCalled();

    mockOauth.tokenResponse = { access_token: "staged-token", expires_in: 1800 };
    rerender(<MCPServerEdit {...props} />);

    await waitFor(() => {
      expect(networking.listMCPTools).toHaveBeenCalledWith(
        "access-token",
        "oauth_server_1",
        { "x-mcp-oauth_server-authorization": "Bearer staged-token" },
        true,
      );
    });
    expect(mockGetToken).not.toHaveBeenCalled();
  });

  it("prompts to authenticate and does not fetch when a passthrough server has no session token", async () => {
    mockIsTokenValid.mockReturnValue(false);

    render(
      <MCPServerEdit
        mcpServer={{ ...interactiveOAuthServer, delegate_auth_to_upstream: true }}
        accessToken="access-token"
        userID="user-1"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    await waitFor(() => {
      expect(screen.getByTestId("mcp-tool-config")).toHaveAttribute(
        "data-external-error",
        expect.stringContaining("Authenticate with this server in the Tools tab"),
      );
    });
    expect(networking.listMCPTools).not.toHaveBeenCalled();
  });
});

describe("MCPServerEdit (form resync)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(networking.listMCPTools).mockResolvedValue({ tools: [], error: null });
  });

  it("repopulates the form when the server data arrives after mount", async () => {
    const props = {
      accessToken: "access-token",
      onCancel: vi.fn(),
      onSuccess: vi.fn(),
      availableAccessGroups: [],
    };

    // Mount before the server is loaded (mirrors landing on the page mid OAuth return).
    const { rerender } = render(<MCPServerEdit mcpServer={{ server_id: "" } as any} {...props} />);
    expect(screen.queryByDisplayValue("https://example.com/mcp")).not.toBeInTheDocument();

    // Server data arrives; the form must repopulate rather than staying blank.
    rerender(<MCPServerEdit mcpServer={interactiveOAuthServer} {...props} />);

    await waitFor(() => {
      expect(screen.getByDisplayValue("https://example.com/mcp")).toBeInTheDocument();
    });
  });
});

describe("MCPServerEdit (OAuth token persistence on save)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(networking.listMCPTools).mockResolvedValue({ tools: [], error: null });
    mockOauth.tokenResponse = null;
  });

  it("persists the OBO token to the DB on save after authorize", async () => {
    mockOauth.tokenResponse = {
      access_token: "obo-tok",
      refresh_token: "obo-refresh",
      expires_in: 3600,
      scope: "read write",
    };
    vi.mocked(networking.updateMCPServer).mockResolvedValue({ ...interactiveOAuthServer });

    render(
      <MCPServerEdit
        mcpServer={interactiveOAuthServer}
        accessToken="access-token"
        userID="user-1"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    await act(async () => {
      fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
    });

    await waitFor(() => {
      expect(networking.storeMCPOAuthUserCredential).toHaveBeenCalledWith(
        "access-token",
        "oauth_server_1",
        expect.objectContaining({
          access_token: "obo-tok",
          refresh_token: "obo-refresh",
          expires_in: 3600,
          scopes: ["read", "write"],
        }),
      );
    });
    expect(mockSetToken).not.toHaveBeenCalled();
  });

  it.each([
    { url: "https://moved.example.com/mcp" },
    { issuer: "https://changed.example.com" },
    { url: null },
    { delegate_auth_to_upstream: true },
    { token_url: "https://changed.example.com/token" },
    { credentials: { scopes: ["changed"] } },
  ])("does not store a staged token when the saved identity changes by %j", async (change) => {
    mockOauth.tokenResponse = { access_token: "obo-tok", expires_in: 3600, token_type: "Bearer" };
    const server = { ...interactiveOAuthServer, rpm: 10 };
    const moved = { ...server, ...change, rpm: 7 };
    vi.mocked(networking.updateMCPServer).mockResolvedValueOnce(moved);
    const props = { accessToken: "access-token", userID: "user-1", onCancel: vi.fn(), onSuccess: vi.fn() };
    render(<MCPServerEdit {...props} mcpServer={server} availableAccessGroups={[]} />);
    editRpm();
    fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
    await waitFor(() => expect(toast.fromError).toHaveBeenCalledWith(expect.stringContaining("Reopen the server")));
    fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith(expect.stringContaining("Reopen the server")));
    expect(networking.updateMCPServer).toHaveBeenCalledTimes(1);
    expect(networking.storeMCPOAuthUserCredential).not.toHaveBeenCalled();
    expect(props.onSuccess).not.toHaveBeenCalled();
  });

  it("requires reopening instead of retrying a staged token for a different upstream", async () => {
    mockOauth.tokenResponse = { access_token: "obo-tok", expires_in: 3600, token_type: "Bearer" };
    const server = { ...interactiveOAuthServer, rpm: 10 };
    const moved = { ...server, url: "https://moved.example.com/mcp", rpm: 7 };
    vi.mocked(networking.updateMCPServer).mockResolvedValueOnce({ ...server, rpm: 7 });
    vi.mocked(networking.storeMCPOAuthUserCredential).mockRejectedValueOnce(new Error("write failed"));
    const props = { accessToken: "access-token", userID: "user-1", onCancel: vi.fn(), onSuccess: vi.fn() };
    const editor = (row: typeof server) => <MCPServerEdit {...props} mcpServer={row} availableAccessGroups={[]} />;
    const { rerender } = render(editor(server));
    editRpm();
    fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
    await waitFor(() => expect(toast.fromError).toHaveBeenCalledWith(expect.stringContaining("write failed")));
    rerender(editor(moved));
    fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith(expect.stringContaining("Reopen the server")));
    expect(networking.updateMCPServer).toHaveBeenCalledTimes(1);
    expect(networking.storeMCPOAuthUserCredential).toHaveBeenCalledTimes(1);
    expect(props.onSuccess).not.toHaveBeenCalled();
  });

  it("keeps the draft open if a lost reply makes the original rate limit uncertain", async () => {
    const server = { ...interactiveOAuthServer, rpm: 30 };
    vi.mocked(networking.updateMCPServer).mockRejectedValueOnce(new TypeError("Failed to fetch"));
    const props = { accessToken: "access-token", userID: "user-1", onCancel: vi.fn(), onSuccess: vi.fn() };
    render(<MCPServerEdit {...props} mcpServer={server} availableAccessGroups={[]} />);
    editRpm();
    const save = screen.getAllByRole("button", { name: "Save Changes" })[0];
    fireEvent.click(save);
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith(expect.stringContaining("reload the page")));
    fireEvent.change(screen.getByPlaceholderText("e.g. 60"), { target: { value: "30" } });
    fireEvent.click(save);
    await waitFor(() => expect(toast.error).toHaveBeenCalledTimes(2));
    expect(networking.updateMCPServer).toHaveBeenCalledTimes(1);
    expect(props.onSuccess).not.toHaveBeenCalled();
    expect(toast.info).not.toHaveBeenCalled();
  });

  it("accepts a correction after the proxy rejected the first update", async () => {
    const server = { ...interactiveOAuthServer, rpm: 30 };
    vi.mocked(networking.updateMCPServer)
      .mockRejectedValueOnce(new ApiError("Invalid limit", 422, { detail: "Invalid limit" }))
      .mockResolvedValueOnce({ ...server, rpm: 20 });
    const props = { accessToken: "access-token", userID: "user-1", onCancel: vi.fn(), onSuccess: vi.fn() };
    render(<MCPServerEdit {...props} mcpServer={server} availableAccessGroups={[]} />);
    editRpm();
    const save = screen.getAllByRole("button", { name: "Save Changes" })[0];
    fireEvent.click(save);
    await waitFor(() => expect(toast.fromError).toHaveBeenCalled());
    fireEvent.change(screen.getByPlaceholderText("e.g. 60"), { target: { value: "20" } });
    fireEvent.click(save);
    await waitFor(() => expect(props.onSuccess).toHaveBeenCalledTimes(1));
    expect(vi.mocked(networking.updateMCPServer).mock.calls[1][1]).toMatchObject({ rpm: 20 });
  });

  it("locks both save paths until the first response arrives", async () => {
    const server = { ...interactiveOAuthServer, rpm: 10 };
    const saved = { ...server, rpm: 7 };
    let finish!: (response: typeof saved) => void;
    const pending = new Promise<typeof saved>((resolve) => {
      finish = resolve;
    });
    vi.mocked(networking.updateMCPServer).mockReturnValueOnce(pending);
    const props = { accessToken: "access-token", userID: "user-1", onCancel: vi.fn(), onSuccess: vi.fn() };
    render(<MCPServerEdit {...props} mcpServer={server} availableAccessGroups={[]} />);
    editRpm();
    const buttons = screen.getAllByText("Save Changes").map((node) => node.closest("button"));
    expect(buttons).toHaveLength(2);
    fireEvent.click(buttons[0]!);
    await waitFor(() => expect(networking.updateMCPServer).toHaveBeenCalledTimes(1));
    for (const button of buttons) expect(button).toBeDisabled();
    expect(screen.getByPlaceholderText("e.g. 60").closest("[inert]")).toHaveAttribute("aria-busy", "true");
    fireEvent.submit(screen.getByPlaceholderText("e.g. 60").closest("form")!);
    expect(props.onSuccess).not.toHaveBeenCalled();
    await act(async () => finish(saved));
    await waitFor(() => expect(props.onSuccess).toHaveBeenCalledTimes(1));
    expect(networking.updateMCPServer).toHaveBeenCalledTimes(1);
    for (const button of buttons) expect(button).toBeEnabled();
  });

  it("accepts the proxy default alias after a partial save", async () => {
    mockOauth.tokenResponse = { access_token: "obo-tok", expires_in: 3600, token_type: "Bearer" };
    const server = { ...interactiveOAuthServer, alias: "find" };
    const saved = { ...server, alias: server.server_name };
    vi.mocked(networking.updateMCPServer)
      .mockResolvedValueOnce(saved)
      .mockResolvedValueOnce({ ...saved, alias: "next_alias" });
    vi.mocked(networking.storeMCPOAuthUserCredential).mockRejectedValueOnce(new Error("write failed"));
    const props = { accessToken: "access-token", userID: "user-1", onCancel: vi.fn(), onSuccess: vi.fn() };
    render(<MCPServerEdit {...props} mcpServer={server} availableAccessGroups={[]} />);
    const alias = screen.getByDisplayValue("find");
    fireEvent.change(alias, { target: { value: "" } });
    fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
    await waitFor(() => expect(toast.fromError).toHaveBeenCalledWith(expect.stringContaining("write failed")));
    fireEvent.change(alias, { target: { value: "next_alias" } });
    fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
    await waitFor(() => expect(props.onSuccess).toHaveBeenCalledTimes(1));
    expect(vi.mocked(networking.updateMCPServer).mock.calls[1][1]).toMatchObject({ alias: "next_alias" });
    expect(networking.storeMCPOAuthUserCredential).toHaveBeenCalledTimes(2);
  });

  it("allows a first tool restriction on retry when the saved server has an empty tool list", async () => {
    mockOauth.tokenResponse = { access_token: "obo-tok", expires_in: 3600, token_type: "Bearer" };
    const info = { server_name: "OAuthServer", tool_allowlist_enforced: false };
    const server = { ...interactiveOAuthServer, rpm: 10, allowed_tools: [], mcp_info: info };
    const saved = { ...server, rpm: 7 };
    vi.mocked(networking.updateMCPServer)
      .mockResolvedValueOnce(saved)
      .mockResolvedValueOnce({ ...saved, mcp_info: { ...info, tool_allowlist_enforced: true } });
    vi.mocked(networking.storeMCPOAuthUserCredential).mockRejectedValueOnce(new Error("write failed"));
    const props = { accessToken: "access-token", userID: "user-1", onCancel: vi.fn(), onSuccess: vi.fn() };
    render(<MCPServerEdit {...props} mcpServer={server} availableAccessGroups={[]} />);
    editRpm();
    fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
    await waitFor(() => expect(toast.fromError).toHaveBeenCalledWith(expect.stringContaining("write failed")));
    fireEvent.click(screen.getByRole("button", { name: "Disable all tools" }));
    fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
    await waitFor(() => expect(props.onSuccess).toHaveBeenCalledTimes(1));
    expect(networking.storeMCPOAuthUserCredential).toHaveBeenCalledTimes(2);
    const update = vi.mocked(networking.updateMCPServer).mock.calls[1][1];
    expect(update).toMatchObject({ allowed_tools: [], mcp_info: { tool_allowlist_enforced: true } });
    expect(update).not.toHaveProperty("rpm");
  });

  it("preserves an absent enforcement flag after a description save and permits disabling all tools on retry", async () => {
    mockOauth.tokenResponse = { access_token: "obo-tok", expires_in: 3600, token_type: "Bearer" };
    const info = { server_name: "OAuthServer" };
    const server = { ...interactiveOAuthServer, rpm: 10, allowed_tools: [], mcp_info: info };
    const saved = { ...server, description: "new text", mcp_info: { ...info, description: "new text" } };
    vi.mocked(networking.updateMCPServer)
      .mockResolvedValueOnce(saved)
      .mockResolvedValueOnce({ ...saved, mcp_info: { ...saved.mcp_info, tool_allowlist_enforced: true } });
    vi.mocked(networking.storeMCPOAuthUserCredential).mockRejectedValueOnce(new Error("write failed"));
    const props = { accessToken: "access-token", userID: "user-1", onCancel: vi.fn(), onSuccess: vi.fn() };
    render(<MCPServerEdit {...props} mcpServer={server} availableAccessGroups={[]} />);
    fireEvent.change(screen.getByDisplayValue(server.description), { target: { value: "new text" } });
    fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
    await waitFor(() => expect(toast.fromError).toHaveBeenCalledWith(expect.stringContaining("write failed")));
    fireEvent.click(screen.getByRole("button", { name: "Disable all tools" }));
    fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
    await waitFor(() => expect(props.onSuccess).toHaveBeenCalledTimes(1));
    expect(networking.storeMCPOAuthUserCredential).toHaveBeenCalledTimes(2);
    const update = vi.mocked(networking.updateMCPServer).mock.calls[1][1];
    expect(update).toMatchObject({ allowed_tools: [], mcp_info: { tool_allowlist_enforced: true } });
    expect(update).not.toHaveProperty("description");
  });

  it("allows restoring an override after the proxy normalizes a cleared map", async () => {
    mockOauth.tokenResponse = { access_token: "obo-tok", expires_in: 3600, token_type: "Bearer" };
    const server = { ...interactiveOAuthServer, tool_name_to_description: { read_user: "previous" } };
    const saved = { ...server, tool_name_to_description: {} };
    vi.mocked(networking.updateMCPServer)
      .mockResolvedValueOnce(saved)
      .mockResolvedValueOnce({ ...saved, tool_name_to_description: { read_user: "Reads users" } });
    vi.mocked(networking.storeMCPOAuthUserCredential).mockRejectedValueOnce(new Error("write failed"));
    const props = { accessToken: "access-token", userID: "user-1", onCancel: vi.fn(), onSuccess: vi.fn() };
    render(<MCPServerEdit {...props} mcpServer={server} availableAccessGroups={[]} />);
    fireEvent.click(screen.getByRole("button", { name: "Clear tool descriptions" }));
    fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
    await waitFor(() => expect(toast.fromError).toHaveBeenCalledWith(expect.stringContaining("write failed")));
    fireEvent.click(screen.getByRole("button", { name: "Set tool overrides" }));
    fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
    await waitFor(() => expect(props.onSuccess).toHaveBeenCalledTimes(1));
    expect(networking.storeMCPOAuthUserCredential).toHaveBeenCalledTimes(2);
    const update = vi.mocked(networking.updateMCPServer).mock.calls[1][1];
    expect(vi.mocked(networking.updateMCPServer).mock.calls[0][1].tool_name_to_description).toBeNull();
    expect(update.tool_name_to_description).toEqual({ read_user: "Reads users" });
    expect(update).not.toHaveProperty("rpm");
  });

  it("omits refreshed tool overrides when changing RPM on a token retry", async () => {
    mockOauth.tokenResponse = { access_token: "obo-tok", expires_in: 3600, token_type: "Bearer" };
    const server = { ...interactiveOAuthServer, rpm: 10, tool_name_to_description: { alpha: "initial" } };
    const latest = { ...server, tool_name_to_description: { alpha: "initial", beta: "new" } };
    const healthy = { ...latest, status: "healthy" as const };
    vi.mocked(networking.updateMCPServer)
      .mockResolvedValueOnce({ ...latest, rpm: 7 })
      .mockResolvedValueOnce(latest);
    vi.mocked(networking.storeMCPOAuthUserCredential).mockRejectedValueOnce(new Error("write failed"));
    const props = { accessToken: "access-token", userID: "user-1", onCancel: vi.fn(), onSuccess: vi.fn() };
    const editor = (row: typeof server) => <MCPServerEdit {...props} mcpServer={row} availableAccessGroups={[]} />;
    const { rerender } = render(editor(server));
    editRpm();
    rerender(editor(latest));
    fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
    await waitFor(() => expect(toast.fromError).toHaveBeenCalledWith(expect.stringContaining("write failed")));
    rerender(editor(healthy));
    fireEvent.change(screen.getByPlaceholderText("e.g. 60"), { target: { value: "10" } });
    fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
    await waitFor(() => expect(props.onSuccess).toHaveBeenCalledTimes(1));
    expect(networking.storeMCPOAuthUserCredential).toHaveBeenCalledTimes(2);
    expect(vi.mocked(networking.updateMCPServer).mock.calls[1][1]).toEqual({ server_id: server.server_id, rpm: 10 });
  });

  it("keeps the price returned by the save through a delayed refetch when retrying a description edit", async () => {
    mockOauth.tokenResponse = { access_token: "obo-tok", expires_in: 3600, token_type: "Bearer" };
    const costs = (rate: number) => ({
      server_name: "OAuthServer",
      description: interactiveOAuthServer.description,
      mcp_server_cost_info: { default_cost_per_query: rate },
    });
    const server = { ...interactiveOAuthServer, mcp_info: costs(1) };
    const healthy = { ...server, status: "healthy" as const, updated_at: "2026-01-01T00:00:01Z" };
    const response = { ...server, rpm: 7, mcp_info: costs(3), updated_at: "2026-01-01T00:00:02Z" };
    vi.mocked(networking.updateMCPServer)
      .mockResolvedValueOnce(response)
      .mockResolvedValueOnce({ ...response, description: "new text" });
    vi.mocked(networking.storeMCPOAuthUserCredential).mockRejectedValueOnce(new Error("write failed"));
    const props = { accessToken: "access-token", userID: "user-1", onCancel: vi.fn(), onSuccess: vi.fn() };
    const editor = (row: typeof server) => <MCPServerEdit {...props} mcpServer={row} availableAccessGroups={[]} />;
    const { rerender } = render(editor(server));
    editRpm();
    fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
    await waitFor(() => expect(toast.fromError).toHaveBeenCalledWith(expect.stringContaining("write failed")));
    rerender(editor(healthy));
    fireEvent.change(screen.getByDisplayValue(server.description), { target: { value: "new text" } });
    fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
    await waitFor(() => expect(props.onSuccess).toHaveBeenCalledTimes(1));
    expect(networking.storeMCPOAuthUserCredential).toHaveBeenCalledTimes(2);
    expect(vi.mocked(networking.updateMCPServer).mock.calls[1][1]).toMatchObject({
      mcp_info: { ...costs(3), description: "new text" },
    });
  });

  it("retries only token storage after a refetch and a successful settings update", async () => {
    mockOauth.tokenResponse = { access_token: "obo-tok", expires_in: 3600, token_type: "Bearer" };
    const latest = { ...interactiveOAuthServer, description: "edited elsewhere" };
    vi.mocked(networking.updateMCPServer).mockResolvedValueOnce({ ...latest, rpm: 7 });
    vi.mocked(networking.storeMCPOAuthUserCredential).mockRejectedValueOnce(new Error("write failed"));
    const onSuccess = vi.fn();
    const props = { accessToken: "access-token", userID: "user-1", onCancel: vi.fn(), onSuccess };
    const editor = (server: typeof interactiveOAuthServer) => (
      <MCPServerEdit {...props} mcpServer={server} availableAccessGroups={[]} />
    );
    const { rerender } = render(editor(interactiveOAuthServer));
    editRpm();
    rerender(editor(latest));
    fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
    await waitFor(() => expect(toast.fromError).toHaveBeenCalledWith(expect.stringContaining("write failed")));
    const refetched = { ...latest, updated_at: "2026-01-01T00:00:01Z", rpm: 7 };
    rerender(editor(refetched));
    fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
    await waitFor(() => expect(onSuccess).toHaveBeenCalledTimes(1));
    expect(networking.storeMCPOAuthUserCredential).toHaveBeenCalledTimes(2);
    expect(networking.updateMCPServer).toHaveBeenCalledTimes(1);
  });

  it("compares a retry with the saved configuration after OAuth token storage fails", async () => {
    mockOauth.tokenResponse = { access_token: "obo-tok", expires_in: 3600, token_type: "Bearer" };
    const server = { ...interactiveOAuthServer, rpm: 10 };
    vi.mocked(networking.updateMCPServer)
      .mockResolvedValueOnce({ ...server, rpm: 7 })
      .mockResolvedValueOnce(server);
    vi.mocked(networking.storeMCPOAuthUserCredential).mockRejectedValueOnce(new Error("write failed"));
    const onSuccess = vi.fn();
    render(
      <MCPServerEdit
        mcpServer={server}
        accessToken="access-token"
        userID="user-1"
        onCancel={vi.fn()}
        onSuccess={onSuccess}
        availableAccessGroups={[]}
      />,
    );

    editRpm();
    fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
    await waitFor(() => expect(toast.fromError).toHaveBeenCalledWith(expect.stringContaining("write failed")));
    expect(onSuccess).not.toHaveBeenCalled();
    expect(vi.mocked(networking.updateMCPServer).mock.calls[0][1]).toMatchObject({ rpm: 7 });

    fireEvent.change(screen.getByPlaceholderText("e.g. 60"), { target: { value: "10" } });
    fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
    await waitFor(() => expect(onSuccess).toHaveBeenCalledTimes(1));
    expect(vi.mocked(networking.updateMCPServer).mock.calls[1][1]).toMatchObject({ rpm: 10 });
    expect(networking.storeMCPOAuthUserCredential).toHaveBeenCalledTimes(2);
  });

  it("does not show success when OBO token persistence fails after update", async () => {
    mockOauth.tokenResponse = {
      access_token: "obo-tok",
      refresh_token: "obo-refresh",
      expires_in: 3600,
      scope: "read write",
    };
    vi.mocked(networking.updateMCPServer).mockResolvedValue({ ...interactiveOAuthServer });
    vi.mocked(networking.storeMCPOAuthUserCredential).mockRejectedValueOnce(new Error("write failed"));
    const onSuccess = vi.fn();

    render(
      <MCPServerEdit
        mcpServer={interactiveOAuthServer}
        accessToken="access-token"
        userID="user-1"
        onCancel={vi.fn()}
        onSuccess={onSuccess}
        availableAccessGroups={[]}
      />,
    );

    await act(async () => {
      fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
    });

    await waitFor(() => {
      expect(networking.storeMCPOAuthUserCredential).toHaveBeenCalled();
    });
    expect(toast.fromError).toHaveBeenCalledWith("MCP Server updated, but failed to persist OAuth token: write failed");
    expect(toast.success).not.toHaveBeenCalledWith("MCP Server updated successfully");
    expect(onSuccess).not.toHaveBeenCalled();
  });

  it.each([["true_passthrough"], ["oauth_delegate"]])(
    "persists the staged token to sessionStorage on save for the %s mode",
    async (authType) => {
      // Regression: the save path classified the staged token with getMcpOAuthMode, which returns
      // null for the client-forwarded modes, so setToken was never called and the browser-held
      // token was dropped on save; the create form's submit path already committed it.
      mockOauth.tokenResponse = { access_token: "cf-tok", expires_in: 1800, token_type: "bearer" };
      vi.mocked(networking.updateMCPServer).mockResolvedValue({
        ...interactiveOAuthServer,
        auth_type: authType,
      });

      render(
        <MCPServerEdit
          mcpServer={{ ...interactiveOAuthServer, auth_type: authType }}
          accessToken="access-token"
          userID="user-1"
          onCancel={vi.fn()}
          onSuccess={vi.fn()}
          availableAccessGroups={[]}
        />,
      );

      await act(async () => {
        fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
      });

      await waitFor(() => {
        expect(mockSetToken).toHaveBeenCalledWith(
          "oauth_server_1",
          expect.objectContaining({ access_token: "cf-tok" }),
          "user-1",
        );
      });
      expect(networking.storeMCPOAuthUserCredential).not.toHaveBeenCalled();
      expect(networking.updateMCPServer).not.toHaveBeenCalled();
    },
  );

  it.each([["true_passthrough"], ["oauth_delegate"]])(
    "persists admin-entered OAuth app credentials in the update payload for the %s mode",
    async (authType) => {
      mockOauth.tokenResponse = { access_token: "cf-tok", expires_in: 1800, token_type: "bearer" };
      vi.mocked(networking.updateMCPServer).mockResolvedValue({
        ...interactiveOAuthServer,
        auth_type: authType,
      });

      render(
        <MCPServerEdit
          mcpServer={{ ...interactiveOAuthServer, auth_type: authType }}
          accessToken="access-token"
          userID="user-1"
          onCancel={vi.fn()}
          onSuccess={vi.fn()}
          availableAccessGroups={[]}
        />,
      );

      const user = userEvent.setup({ delay: null });
      await user.type(
        screen.getByPlaceholderText("Leave blank to keep the currently saved app (if any)"),
        "org-app-client-id",
      );
      await user.type(
        screen.getByPlaceholderText("Leave blank to keep the currently saved secret (if any)"),
        "org-app-secret",
      );

      await act(async () => {
        fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
      });

      await waitFor(() => expect(networking.updateMCPServer).toHaveBeenCalledTimes(1));
      const [, payload] = vi.mocked(networking.updateMCPServer).mock.calls[0];

      // The declared app is config and persists onto the row; the browser-held token still never
      // reaches the payload or the per-user credential store.
      expect(payload.credentials).toMatchObject({
        client_id: "org-app-client-id",
        client_secret: "org-app-secret",
      });
      expect(JSON.stringify(payload)).not.toContain("cf-tok");
      expect(networking.storeMCPOAuthUserCredential).not.toHaveBeenCalled();
    },
  );

  it.each([["true_passthrough"], ["oauth_delegate"]])(
    "preserves admin-entered app credentials when the URL changes after authorize for the %s mode",
    async (authType) => {
      vi.mocked(networking.updateMCPServer).mockResolvedValue({
        ...interactiveOAuthServer,
        auth_type: authType,
      });

      render(
        <MCPServerEdit
          mcpServer={{ ...interactiveOAuthServer, auth_type: authType }}
          accessToken="access-token"
          userID="user-1"
          onCancel={vi.fn()}
          onSuccess={vi.fn()}
          availableAccessGroups={[]}
        />,
      );

      const user = userEvent.setup({ delay: null });
      await user.type(
        screen.getByPlaceholderText("Leave blank to keep the currently saved app (if any)"),
        "org-app-client-id",
      );
      await user.type(
        screen.getByPlaceholderText("Leave blank to keep the currently saved secret (if any)"),
        "org-app-secret",
      );

      act(() => {
        mockOauth.onTokenReceived?.({ access_token: "cf-tok", token_type: "bearer" });
      });

      // The URL edit invalidates the held browser token (removeToken fires), but the declared app
      // is config and must survive the invalidation into the update payload.
      await act(async () => {
        fireEvent.change(screen.getByPlaceholderText("https://your-mcp-server.com"), {
          target: { value: "https://other.example.com/mcp" },
        });
      });
      expect(mockRemoveToken).toHaveBeenCalledWith("oauth_server_1", "user-1");

      await act(async () => {
        fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
      });

      await waitFor(() => expect(networking.updateMCPServer).toHaveBeenCalledTimes(1));
      const [, payload] = vi.mocked(networking.updateMCPServer).mock.calls[0];
      expect(payload.url).toBe("https://other.example.com/mcp");
      expect(payload.credentials).toMatchObject({
        client_id: "org-app-client-id",
        client_secret: "org-app-secret",
      });
      expect(JSON.stringify(payload)).not.toContain("cf-tok");
    },
  );

  it("sends an explicit-null credential write when removing the saved app for true_passthrough", async () => {
    vi.mocked(networking.updateMCPServer).mockResolvedValue({
      ...interactiveOAuthServer,
      auth_type: "true_passthrough",
    });

    render(
      <MCPServerEdit
        mcpServer={{ ...interactiveOAuthServer, auth_type: "true_passthrough" }}
        accessToken="access-token"
        userID="user-1"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    // Blank fields keep the stored app (the backend merges partial credential updates), so the
    // edit form states that convention and removal is an explicit checkbox that saves nulls.
    expect(screen.getByPlaceholderText("Leave blank to keep the currently saved app (if any)")).toBeInTheDocument();

    fireEvent.click(
      screen.getByRole("checkbox", {
        name: /Remove the saved OAuth app on save/,
      }),
    );

    await act(async () => {
      fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
    });

    await waitFor(() => expect(networking.updateMCPServer).toHaveBeenCalledTimes(1));
    const [, payload] = vi.mocked(networking.updateMCPServer).mock.calls[0];
    expect(payload.credentials).toEqual({ client_id: null, client_secret: null });
  });

  it("warns that the saved app may not match after a URL change on a client-forwarded server", async () => {
    render(
      <MCPServerEdit
        mcpServer={{
          ...interactiveOAuthServer,
          auth_type: "true_passthrough",
          credentials: { client_id: "stored-client" },
        }}
        accessToken="access-token"
        userID="user-1"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    // No warning until the upstream changes.
    expect(screen.queryByText(/registered for the previous upstream/)).not.toBeInTheDocument();

    await act(async () => {
      fireEvent.change(screen.getByPlaceholderText("https://your-mcp-server.com"), {
        target: { value: "https://different.example.com/mcp" },
      });
    });

    // Keep + warn parity with the create form: the stored app is kept, and the banner appears.
    expect(screen.getByText(/registered for the previous upstream/)).toBeInTheDocument();
  });

  it("discards a canceled OAuth snapshot before saved server data loads", async () => {
    setSecureItem(
      EDIT_OAUTH_UI_STATE_KEY,
      JSON.stringify({
        serverId: interactiveOAuthServer.server_id,
        formValues: { ...interactiveOAuthServer, url: "https://new.example/mcp" },
      }),
    );
    const props = { accessToken: "access-token", onCancel: vi.fn(), onSuccess: vi.fn(), availableAccessGroups: [] };
    const view = render(<MCPServerEdit {...props} mcpServer={{ ...interactiveOAuthServer, server_id: "", url: "" }} />);
    await act(async () => {
      fireEvent.click(screen.getAllByRole("button", { name: "Cancel" })[0]);
    });
    expect(props.onCancel).toHaveBeenCalledOnce();
    expect(window.sessionStorage.getItem(EDIT_OAUTH_UI_STATE_KEY)).toBeNull();
    expect(mockOauth.reset).toHaveBeenCalled();
    view.unmount();
    render(<MCPServerEdit {...props} mcpServer={interactiveOAuthServer} />);
    await waitFor(() => expect(screen.getByLabelText("MCP Server URL")).toHaveValue(interactiveOAuthServer.url));
    expect(networking.updateMCPServer).not.toHaveBeenCalled();
  });

  it("restores the edited upstream after OAuth when saved server data loads later", async () => {
    setSecureItem(
      EDIT_OAUTH_UI_STATE_KEY,
      JSON.stringify({
        serverId: interactiveOAuthServer.server_id,
        formValues: { ...interactiveOAuthServer, url: "https://new.example/mcp", issuer: "https://new.example" },
      }),
    );
    const props = {
      accessToken: "access-token",
      userID: "user-1",
      onCancel: vi.fn(),
      onSuccess: vi.fn(),
      availableAccessGroups: [],
    };
    const { rerender } = render(
      <MCPServerEdit {...props} mcpServer={{ ...interactiveOAuthServer, server_id: "", url: "" }} />,
    );
    rerender(<MCPServerEdit {...props} mcpServer={interactiveOAuthServer} />);
    await waitFor(() => expect(screen.getByLabelText("MCP Server URL")).toHaveValue("https://new.example/mcp"));
    expect(screen.getByLabelText("Issuer (optional)")).toHaveValue("https://new.example");
  });

  it("preserves a stored client_id on OAuth-resume restore even when the saved snapshot is token-only", async () => {
    // Post-redirect restore: the sessionStorage snapshot carries only a minted token (no client keys),
    // while the loaded server has a stored client_id. The restore must merge the server's declared app
    // under the snapshot before stripping tokens, so the stored client_id is never cleared to blank.
    setSecureItem(
      EDIT_OAUTH_UI_STATE_KEY,
      JSON.stringify({
        serverId: "oauth_server_1",
        formValues: { auth_type: "true_passthrough", credentials: { access_token: "leftover-token" } },
      }),
    );

    render(
      <MCPServerEdit
        mcpServer={{
          ...interactiveOAuthServer,
          auth_type: "true_passthrough",
          credentials: { client_id: "stored-client" },
        }}
        accessToken="access-token"
        userID="user-1"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    const clientIdField = await screen.findByPlaceholderText("Leave blank to keep the currently saved app (if any)");
    await waitFor(() => expect((clientIdField as HTMLInputElement).value).toBe("stored-client"));
    // The leftover minted token must not have rehydrated anywhere.
    expect(document.body.innerHTML).not.toContain("leftover-token");
  });

  it("resets the remove-app checkbox on a server switch so it never deletes the next server's stored app", async () => {
    vi.mocked(networking.updateMCPServer).mockResolvedValue({
      ...interactiveOAuthServer,
      auth_type: "true_passthrough",
    });

    const { rerender } = render(
      <MCPServerEdit
        mcpServer={{ ...interactiveOAuthServer, server_id: "server-A", auth_type: "true_passthrough" }}
        accessToken="access-token"
        userID="user-1"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    // Check "remove saved app" on server A.
    fireEvent.click(screen.getByRole("checkbox", { name: /Remove the saved OAuth app on save/ }));
    expect(screen.getByRole("checkbox", { name: /Remove the saved OAuth app on save/ })).toBeChecked();

    // Switch the panel to server B without unmounting.
    rerender(
      <MCPServerEdit
        mcpServer={{ ...interactiveOAuthServer, server_id: "server-B", auth_type: "true_passthrough" }}
        accessToken="access-token"
        userID="user-1"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    // The checkbox must have reset, so saving server B does not send the explicit-null delete write.
    expect(screen.getByRole("checkbox", { name: /Remove the saved OAuth app on save/ })).not.toBeChecked();

    editRpm();
    await act(async () => {
      fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
    });

    await waitFor(() => expect(networking.updateMCPServer).toHaveBeenCalledTimes(1));
    const [, payload] = vi.mocked(networking.updateMCPServer).mock.calls[0];
    expect(payload).toEqual({ server_id: "server-B", rpm: 7 });
  });

  it("forwards a newly authorized browser-held token for tool loading before the form is saved", async () => {
    // Regression: fetchTools keyed the browser-held decision off the saved mcpServer.auth_type, so
    // after switching the form to true_passthrough and authorizing, the fresh token was not sent as
    // the x-mcp header until the server was saved.
    vi.mocked(networking.listMCPTools).mockResolvedValue({ tools: [], error: null });
    mockIsTokenValid.mockReturnValue(false);

    render(
      <MCPServerEdit
        mcpServer={{ ...interactiveOAuthServer, auth_type: "api_key" }}
        accessToken="access-token"
        userID="user-1"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    await selectOption("Authentication", "OAuth Delegate (client-supplied upstream token)");
    mockOauth.tokenResponse = { access_token: "fresh-tok", token_type: "bearer" };
    await selectOption("Authentication", "True Pass-Through (no LiteLLM auth)");

    await waitFor(() => {
      const withHeaders = vi
        .mocked(networking.listMCPTools)
        .mock.calls.find(([, , headers]) => headers && JSON.stringify(headers).includes("fresh-tok"));
      expect(withHeaders).toBeTruthy();
    });
  });

  it("persists the passthrough token to sessionStorage on save after authorize", async () => {
    mockOauth.tokenResponse = { access_token: "pt-tok", expires_in: 1800, token_type: "bearer" };
    vi.mocked(networking.updateMCPServer).mockResolvedValue({
      ...interactiveOAuthServer,
      delegate_auth_to_upstream: true,
    });

    render(
      <MCPServerEdit
        mcpServer={{ ...interactiveOAuthServer, delegate_auth_to_upstream: true }}
        accessToken="access-token"
        userID="user-1"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    await act(async () => {
      fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
    });

    await waitFor(() => {
      expect(mockSetToken).toHaveBeenCalledWith(
        "oauth_server_1",
        expect.objectContaining({ access_token: "pt-tok", expires_in: 1800, token_type: "bearer" }),
        "user-1",
      );
    });
    expect(networking.storeMCPOAuthUserCredential).not.toHaveBeenCalled();
  });

  it("persists nothing on save when no token was fetched", async () => {
    mockOauth.tokenResponse = null;
    vi.mocked(networking.updateMCPServer).mockResolvedValue({ ...interactiveOAuthServer });

    render(
      <MCPServerEdit
        mcpServer={interactiveOAuthServer}
        accessToken="access-token"
        userID="user-1"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    editRpm();
    await act(async () => {
      fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
    });

    await waitFor(() => {
      expect(networking.updateMCPServer).toHaveBeenCalled();
    });
    expect(networking.storeMCPOAuthUserCredential).not.toHaveBeenCalled();
    expect(mockSetToken).not.toHaveBeenCalled();
  });
});

describe("MCPServerEdit oauth2_flow selector", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  async function saveAndGetPayload(server: Record<string, unknown>) {
    vi.mocked(networking.updateMCPServer).mockResolvedValue({ ...interactiveOAuthServer });

    render(
      <MCPServerEdit
        mcpServer={{ ...interactiveOAuthServer, ...server }}
        accessToken="access-token"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    editRpm();
    const saveButtons = screen.getAllByRole("button", { name: "Save Changes" });
    await act(async () => {
      fireEvent.click(saveButtons[0]);
    });

    await waitFor(() => {
      expect(networking.updateMCPServer).toHaveBeenCalledTimes(1);
    });

    const [, payload] = vi.mocked(networking.updateMCPServer).mock.calls[0];
    return payload;
  }

  it("never writes oauth2_flow for a legacy null-flow server with a token_url", async () => {
    const payload = await saveAndGetPayload({
      token_url: "https://idp.example.com/oauth/token",
      oauth2_flow: null,
    });
    expect(payload).not.toHaveProperty("oauth2_flow");
  });

  it("leaves a stored client_credentials flow alone when something else is edited", async () => {
    const payload = await saveAndGetPayload({
      oauth2_flow: "client_credentials",
      token_url: "https://idp.example.com/oauth/token",
    });
    expect(payload).not.toHaveProperty("oauth2_flow");
  });

  it("leaves a stored authorization_code flow alone when something else is edited", async () => {
    const payload = await saveAndGetPayload({
      oauth2_flow: "authorization_code",
      token_url: "https://idp.example.com/oauth/token",
    });
    expect(payload).not.toHaveProperty("oauth2_flow");
  });

  it("persists client_credentials when the admin selects M2M on a legacy null-flow row", async () => {
    vi.mocked(networking.updateMCPServer).mockResolvedValue({ ...interactiveOAuthServer });

    render(
      <MCPServerEdit
        mcpServer={{
          ...interactiveOAuthServer,
          token_url: "https://idp.example.com/oauth/token",
          oauth2_flow: null,
        }}
        accessToken="access-token"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    await selectOption("OAuth Flow Type", "Machine-to-Machine (M2M)");

    const saveButtons = screen.getAllByRole("button", { name: "Save Changes" });
    await act(async () => {
      fireEvent.click(saveButtons[0]);
    });

    await waitFor(() => {
      expect(networking.updateMCPServer).toHaveBeenCalledTimes(1);
    });

    const [, payload] = vi.mocked(networking.updateMCPServer).mock.calls[0];
    expect(payload.oauth2_flow).toBe("client_credentials");
  });

  it("persists authorization_code when the admin selects Interactive on a legacy null-flow row", async () => {
    vi.mocked(networking.updateMCPServer).mockResolvedValue({ ...interactiveOAuthServer });

    render(
      <MCPServerEdit
        mcpServer={{
          ...interactiveOAuthServer,
          token_url: "https://idp.example.com/oauth/token",
          oauth2_flow: null,
        }}
        accessToken="access-token"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    await selectOption("OAuth Flow Type", "Interactive (PKCE)");

    const saveButtons = screen.getAllByRole("button", { name: "Save Changes" });
    await act(async () => {
      fireEvent.click(saveButtons[0]);
    });

    await waitFor(() => {
      expect(networking.updateMCPServer).toHaveBeenCalledTimes(1);
    });

    const [, payload] = vi.mocked(networking.updateMCPServer).mock.calls[0];
    expect(payload.oauth2_flow).toBe("authorization_code");
  });
});

describe("MCPServerEdit OAuth flow prefill display", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  function renderEdit(server: Record<string, unknown>) {
    render(
      <MCPServerEdit
        mcpServer={{ ...interactiveOAuthServer, ...server }}
        accessToken="access-token"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );
  }

  it("shows the placeholder and preselects nothing for a null-flow server (prompts the user to define it)", () => {
    renderEdit({ oauth2_flow: null, token_url: "https://idp.example.com/oauth/token" });

    // The select renders its placeholder (undefined value), not a guessed option.
    expect(screen.getByText("Select OAuth flow")).toBeInTheDocument();
    // Neither flow is preselected as the current value.
    expect(screen.queryByText("Machine-to-Machine (M2M)")).not.toBeInTheDocument();
    expect(screen.queryByText("Interactive (PKCE)")).not.toBeInTheDocument();
  });

  it("prefills Machine-to-Machine (M2M) for a stored client_credentials server", () => {
    renderEdit({ oauth2_flow: "client_credentials" });

    expect(screen.getByText("Machine-to-Machine (M2M)")).toBeInTheDocument();
    expect(screen.queryByText("Select OAuth flow")).not.toBeInTheDocument();
  });

  it("prefills Interactive (PKCE) for a stored authorization_code server", () => {
    renderEdit({ oauth2_flow: "authorization_code" });

    expect(screen.getByText("Interactive (PKCE)")).toBeInTheDocument();
    expect(screen.queryByText("Select OAuth flow")).not.toBeInTheDocument();
  });

  it("warns when a server has no OAuth flow set", () => {
    renderEdit({ oauth2_flow: null, token_url: "https://idp.example.com/oauth/token" });

    expect(screen.getByText("This server has no OAuth flow set")).toBeInTheDocument();
  });

  it("does not warn when the flow is already set", () => {
    renderEdit({ oauth2_flow: "client_credentials" });

    expect(screen.queryByText("This server has no OAuth flow set")).not.toBeInTheDocument();
  });

  it("never flashes the warning while mounting a server that already has a flow", async () => {
    const flashes: Node[] = [];
    const observer = new MutationObserver((records) => {
      for (const record of records) {
        for (const node of record.addedNodes) {
          if (node.textContent?.includes("This server has no OAuth flow set")) flashes.push(node);
        }
      }
    });
    observer.observe(document.body, { childList: true, subtree: true });

    renderEdit({ oauth2_flow: "client_credentials" });
    await screen.findByText("Machine-to-Machine (M2M)");
    observer.disconnect();

    expect(flashes).toHaveLength(0);
  });

  it("does not warn for a delegate (PKCE passthrough) server even with no flow set", () => {
    renderEdit({ oauth2_flow: null, delegate_auth_to_upstream: true });

    expect(screen.queryByText("This server has no OAuth flow set")).not.toBeInTheDocument();
  });

  it("clears the warning once the admin selects a flow", async () => {
    renderEdit({ oauth2_flow: null, token_url: "https://idp.example.com/oauth/token" });

    expect(screen.getByText("This server has no OAuth flow set")).toBeInTheDocument();

    await selectOption("OAuth Flow Type", "Machine-to-Machine (M2M)");

    await waitFor(() => {
      expect(screen.queryByText("This server has no OAuth flow set")).not.toBeInTheDocument();
    });
  });
});

describe("MCPServerEdit (max concurrent requests)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  const limitedServer = {
    ...interactiveOAuthServer,
    auth_type: "none",
    max_concurrent_requests: 5,
    rpm: 5,
  };

  it("prefills the existing limit and sends an updated value in the payload", async () => {
    vi.mocked(networking.updateMCPServer).mockResolvedValue({
      ...limitedServer,
      max_concurrent_requests: 2,
      rpm: 2,
    });

    render(
      <MCPServerEdit
        mcpServer={limitedServer}
        accessToken="access-token"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    const limitInput = screen.getByPlaceholderText("e.g. 10") as HTMLInputElement;
    expect(limitInput.value).toBe("5");
    const rpmInput = screen.getByPlaceholderText("e.g. 60") as HTMLInputElement;
    expect(rpmInput.value).toBe("5");

    fireEvent.change(limitInput, { target: { value: "2" } });
    fireEvent.change(rpmInput, { target: { value: "2" } });

    const saveButtons = screen.getAllByRole("button", { name: "Save Changes" });
    await act(async () => {
      fireEvent.click(saveButtons[0]);
    });

    await waitFor(() => {
      expect(networking.updateMCPServer).toHaveBeenCalledTimes(1);
    });

    const [, payload] = vi.mocked(networking.updateMCPServer).mock.calls[0];
    expect(payload.max_concurrent_requests).toBe(2);
    expect(payload.rpm).toBe(2);
  });

  it("sends null when the limit is cleared so the backend unsets it", async () => {
    vi.mocked(networking.updateMCPServer).mockResolvedValue({
      ...limitedServer,
      max_concurrent_requests: null,
    });

    render(
      <MCPServerEdit
        mcpServer={limitedServer}
        accessToken="access-token"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    const limitInput = screen.getByPlaceholderText("e.g. 10") as HTMLInputElement;
    expect(limitInput.value).toBe("5");

    fireEvent.change(limitInput, { target: { value: "" } });

    const saveButtons = screen.getAllByRole("button", { name: "Save Changes" });
    await act(async () => {
      fireEvent.click(saveButtons[0]);
    });

    await waitFor(() => {
      expect(networking.updateMCPServer).toHaveBeenCalledTimes(1);
    });

    const [, payload] = vi.mocked(networking.updateMCPServer).mock.calls[0];
    expect(payload.max_concurrent_requests).toBeNull();
  });

  it("sends null when the RPM limit is cleared", async () => {
    vi.mocked(networking.updateMCPServer).mockResolvedValue({
      ...limitedServer,
      rpm: null,
    });

    render(
      <MCPServerEdit
        mcpServer={limitedServer}
        accessToken="access-token"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    const rpmInput = screen.getByPlaceholderText("e.g. 60") as HTMLInputElement;
    expect(rpmInput.value).toBe("5");

    fireEvent.change(rpmInput, { target: { value: "" } });

    const saveButtons = screen.getAllByRole("button", { name: "Save Changes" });
    await act(async () => {
      fireEvent.click(saveButtons[0]);
    });

    await waitFor(() => {
      expect(networking.updateMCPServer).toHaveBeenCalledTimes(1);
    });

    const [, payload] = vi.mocked(networking.updateMCPServer).mock.calls[0];
    expect(payload.rpm).toBeNull();
  });
});

describe("MCPServerEdit (dcr_bridge toggle)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockOauth.tokenResponse = null;
  });

  const getDcrToggle = () => screen.queryByRole("switch", { name: /Gateway-hosted sign-in \(DCR bridge\)/ });

  function renderEdit(server: Record<string, unknown>) {
    render(
      <MCPServerEdit
        mcpServer={{ ...interactiveOAuthServer, ...server }}
        accessToken="access-token"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );
  }

  async function saveAndGetPayload() {
    const saveButtons = screen.getAllByRole("button", { name: "Save Changes" });
    await act(async () => {
      fireEvent.click(saveButtons[0]);
    });
    await waitFor(() => {
      expect(networking.updateMCPServer).toHaveBeenCalledTimes(1);
    });
    const [, payload] = vi.mocked(networking.updateMCPServer).mock.calls[0];
    return payload;
  }

  it.each([["true_passthrough"], ["oauth_delegate"]])("renders the toggle for a %s server", async (authType) => {
    renderEdit({ auth_type: authType });

    await waitFor(() => {
      expect(getDcrToggle()).toBeInTheDocument();
    });
    expect(screen.getByText("Gateway-hosted sign-in (DCR bridge)")).toBeInTheDocument();
  });

  it.each([["oauth2"], ["api_key"], ["none"]])("does not render the toggle for an %s server", async (authType) => {
    renderEdit({ auth_type: authType });

    await waitFor(() => {
      expect(screen.getAllByRole("button", { name: "Save Changes" }).length).toBeGreaterThan(0);
    });
    expect(screen.queryByText("Gateway-hosted sign-in (DCR bridge)")).not.toBeInTheDocument();
    expect(getDcrToggle()).not.toBeInTheDocument();
  });

  it("renders the toggle between the OAuth client fields and the Authorize button", async () => {
    renderEdit({ auth_type: "true_passthrough" });

    await waitFor(() => {
      expect(getDcrToggle()).toBeInTheDocument();
    });
    const toggle = getDcrToggle() as HTMLElement;
    const secretInput = screen.getByPlaceholderText("Leave blank to keep the currently saved secret (if any)");
    const authorizeButton = screen.getByRole("button", { name: "Authorize & Fetch Tools (browser-only)" });
    expect(secretInput.compareDocumentPosition(toggle) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(toggle.compareDocumentPosition(authorizeButton) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("initializes unchecked from a null stored value and saves an explicit true once turned on", async () => {
    vi.mocked(networking.updateMCPServer).mockResolvedValue({
      ...interactiveOAuthServer,
      auth_type: "true_passthrough",
    });
    renderEdit({ auth_type: "true_passthrough", dcr_bridge: null });

    await waitFor(() => {
      expect(getDcrToggle()).toBeInTheDocument();
    });
    expect(getDcrToggle()).toHaveAttribute("aria-checked", "false");

    fireEvent.click(getDcrToggle()!);
    const payload = await saveAndGetPayload();
    expect(payload.dcr_bridge).toBe(true);
  });

  it("initializes checked from a stored true and saves an explicit false once turned off", async () => {
    vi.mocked(networking.updateMCPServer).mockResolvedValue({
      ...interactiveOAuthServer,
      auth_type: "oauth_delegate",
      dcr_bridge: true,
    });
    renderEdit({ auth_type: "oauth_delegate", dcr_bridge: true });

    await waitFor(() => {
      expect(getDcrToggle()).toBeInTheDocument();
    });
    expect(getDcrToggle()).toHaveAttribute("aria-checked", "true");

    fireEvent.click(getDcrToggle()!);
    const payload = await saveAndGetPayload();
    expect(payload.dcr_bridge).toBe(false);
  });

  it("saves an explicit false after the admin unchecks a stored true", async () => {
    vi.mocked(networking.updateMCPServer).mockResolvedValue({
      ...interactiveOAuthServer,
      auth_type: "true_passthrough",
      dcr_bridge: false,
    });
    renderEdit({ auth_type: "true_passthrough", dcr_bridge: true });

    await waitFor(() => {
      expect(getDcrToggle()).toBeInTheDocument();
    });
    await act(async () => {
      fireEvent.click(getDcrToggle()!);
    });
    expect(getDcrToggle()).toHaveAttribute("aria-checked", "false");

    const payload = await saveAndGetPayload();
    expect(payload.dcr_bridge).toBe(false);
  });

  it("forces dcr_bridge: false when the auth type is switched away", async () => {
    vi.mocked(networking.updateMCPServer).mockResolvedValue({
      ...interactiveOAuthServer,
      auth_type: "api_key",
    });
    renderEdit({ auth_type: "true_passthrough", dcr_bridge: true });

    await waitFor(() => {
      expect(getDcrToggle()).toBeInTheDocument();
    });

    await selectOption("Authentication", "API Key");
    await waitFor(() => {
      expect(getDcrToggle()).not.toBeInTheDocument();
    });

    // Mirrors the sibling delegate_auth_to_upstream / oauth_passthrough force-false: a stale true is
    // never left behind to silently re-activate if the mode is switched back.
    const payload = await saveAndGetPayload();
    expect(payload.dcr_bridge).toBe(false);
  });

  it("preserves the toggle value when switching between the two client-forwarded modes", async () => {
    vi.mocked(networking.updateMCPServer).mockResolvedValue({
      ...interactiveOAuthServer,
      auth_type: "oauth_delegate",
      dcr_bridge: true,
    });
    renderEdit({ auth_type: "true_passthrough", dcr_bridge: true });

    await waitFor(() => {
      expect(getDcrToggle()).toBeInTheDocument();
    });
    expect(getDcrToggle()).toHaveAttribute("aria-checked", "true");

    // The field stays mounted across the two client-forwarded modes, so the live toggle value is
    // preserved rather than forced false by the switch.
    await selectOption("Authentication", "OAuth Delegate (client-supplied upstream token)");
    await waitFor(() => {
      expect(getDcrToggle()).toBeInTheDocument();
    });
    expect(getDcrToggle()).toHaveAttribute("aria-checked", "true");

    const payload = await saveAndGetPayload();
    expect(payload.auth_type).toBe("oauth_delegate");
    expect(payload).not.toHaveProperty("dcr_bridge");
  });
});

describe("MCPServerEdit (tab mount contract)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  const plainServer = {
    ...interactiveOAuthServer,
    auth_type: "none",
    max_concurrent_requests: 5,
  };

  it("carries pending server edits into a save triggered from the Cost Configuration tab", async () => {
    vi.mocked(networking.updateMCPServer).mockResolvedValue({
      ...plainServer,
      max_concurrent_requests: 2,
    });

    render(
      <MCPServerEdit
        mcpServer={plainServer}
        accessToken="access-token"
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        availableAccessGroups={[]}
      />,
    );

    fireEvent.change(screen.getByPlaceholderText("e.g. 10"), { target: { value: "2" } });

    await userEvent.click(screen.getByRole("tab", { name: "Cost Configuration" }));
    expect(await screen.findByTestId("mcp-cost-config")).toBeInTheDocument();

    const costTabSaveButtons = screen.getAllByRole("button", { name: "Save Changes" });
    expect(costTabSaveButtons).toHaveLength(1);
    await act(async () => {
      fireEvent.click(costTabSaveButtons[0]);
    });

    await waitFor(() => {
      expect(networking.updateMCPServer).toHaveBeenCalledTimes(1);
    });

    const [, payload] = vi.mocked(networking.updateMCPServer).mock.calls[0];
    expect(payload.max_concurrent_requests).toBe(2);
  });
});
