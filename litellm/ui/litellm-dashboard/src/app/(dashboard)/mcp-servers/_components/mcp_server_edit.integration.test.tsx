import React from "react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, waitFor, act, fireEvent } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { selectOption } from "./testUtils";

import MCPServerEdit from "./mcp_server_edit";
import * as networking from "@/components/networking";
import { MCPServer } from "@/components/mcp_tools/types";
import { toast } from "@/lib/toast";

vi.mock("@/components/networking", () => ({
  updateMCPServer: vi.fn(),
  listMCPTools: vi.fn().mockResolvedValue({ tools: [], error: null }),
  storeMCPOAuthUserCredential: vi.fn().mockResolvedValue({}),
  testMCPToolsListRequest: vi.fn().mockResolvedValue({ tools: [], error: null }),
}));

vi.mock("@/hooks/useMcpOAuthFlow", () => ({
  useMcpOAuthFlow: () => ({
    startOAuthFlow: vi.fn(),
    status: "idle",
    error: null,
    tokenResponse: null,
    reset: vi.fn(),
  }),
}));

vi.mock("./mcp_server_cost_config", () => ({
  default: () => <div data-testid="mcp-cost-config" />,
}));

const BASE: MCPServer = {
  server_id: "srv_1",
  server_name: "srv",
  alias: "srv_alias",
  description: "a server",
  transport: "http",
  url: "https://example.com/mcp",
  auth_type: "none",
  available_on_public_internet: true,
  created_at: "2024-01-01T00:00:00Z",
  created_by: "user-1",
  updated_at: "2024-01-01T00:00:00Z",
  updated_by: "user-1",
  mcp_access_groups: [],
};

const CREDS = {
  auth_value: "secret-value",
  client_id: "cid",
  client_secret: "csec",
  scopes: "read write",
  aws_region_name: "us-east-1",
  aws_service_name: "bedrock",
  aws_access_key_id: "AKIA",
  aws_secret_access_key: "shh",
  aws_session_token: "tok",
  aws_role_name: "role",
  aws_session_name: "sess",
  id_jag_resource: "api://res",
  id_jag_resource_token_endpoint: "https://idp/jag",
  client_private_key: "-----KEY-----",
  client_private_key_id: "kid",
  client_assertion_signing_alg: "RS256",
  token_endpoint_auth_method: "client_secret_basic",
  upstream_resource: "api://up",
};

const editor = (server: MCPServer) => (
  <MCPServerEdit
    mcpServer={server}
    accessToken="access-token"
    userID="user-1"
    onCancel={vi.fn()}
    onSuccess={vi.fn()}
    availableAccessGroups={[]}
  />
);

const renderEditor = (server: MCPServer = BASE) => render(editor(server));

const CASES: readonly (readonly [string, MCPServer])[] = [
  ["no authentication", BASE],
  ["stdio", { ...BASE, transport: "stdio", url: null, command: "npx", args: ["-y", "pkg"], env: { A: "1" } }],
  ["openapi", { ...BASE, transport: "openapi", url: null, spec_path: "https://example.com/openapi.json" }],
  ["api_key", { ...BASE, auth_type: "api_key", credentials: CREDS }],
  ["bearer_token", { ...BASE, auth_type: "bearer_token", credentials: CREDS }],
  ["basic", { ...BASE, auth_type: "basic", credentials: CREDS }],
  ["authorization", { ...BASE, auth_type: "authorization", credentials: CREDS }],
  [
    "oauth2 machine to machine",
    {
      ...BASE,
      auth_type: "oauth2",
      oauth2_flow: "client_credentials",
      token_url: "https://idp/token",
      credentials: CREDS,
    },
  ],
  [
    "oauth2 interactive",
    { ...BASE, auth_type: "oauth2", oauth2_flow: "authorization_code", issuer: "https://idp", credentials: CREDS },
  ],
  [
    "token exchange",
    { ...BASE, auth_type: "oauth2_token_exchange", token_exchange_endpoint: "https://idp/x", credentials: CREDS },
  ],
  [
    "token exchange with entra_obo",
    {
      ...BASE,
      auth_type: "oauth2_token_exchange",
      token_exchange_profile: "entra_obo",
      token_exchange_endpoint: "https://idp/x",
      credentials: CREDS,
    },
  ],
  ["id_jag", { ...BASE, auth_type: "oauth2_id_jag", credentials: CREDS }],
  ["aws_sigv4", { ...BASE, auth_type: "aws_sigv4", credentials: CREDS }],
  ["true_passthrough", { ...BASE, auth_type: "true_passthrough", credentials: CREDS }],
  ["oauth_delegate", { ...BASE, auth_type: "oauth_delegate", credentials: CREDS }],
  ["a forwarded Authorization header", { ...BASE, auth_type: "none", extra_headers: ["Authorization"] }],
  ["a stored dcr_bridge", { ...BASE, auth_type: "true_passthrough", dcr_bridge: true }],
  ["a stored tool allowlist", { ...BASE, allowed_tools: ["alpha"] }],
  ["an empty tool allowlist", { ...BASE, allowed_tools: [] }],
];

const editRpmAndCapture = async (server: MCPServer): Promise<Record<string, unknown>> => {
  vi.mocked(networking.updateMCPServer).mockResolvedValue(server as never);
  renderEditor(server);
  fireEvent.change(screen.getByPlaceholderText("e.g. 60"), { target: { value: "7" } });
  await act(async () => {
    screen.getAllByRole("button", { name: "Save Changes" })[0].click();
  });
  await waitFor(() => {
    expect(networking.updateMCPServer).toHaveBeenCalled();
  });
  const [, payload] = vi.mocked(networking.updateMCPServer).mock.calls[0];
  return payload as Record<string, unknown>;
};

describe("MCPServerEdit saves only what was edited", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it.each(CASES)("%s", async (_label, server) => {
    expect(await editRpmAndCapture(server)).toStrictEqual({ server_id: "srv_1", rpm: 7 });
  });

  it("turns header pass-through off when a server moves to a sign-in type that cannot use it", async () => {
    const server = { ...BASE, extra_headers: ["Authorization"], oauth_passthrough: true };
    vi.mocked(networking.updateMCPServer).mockResolvedValue(server as never);
    renderEditor(server);
    await selectOption("Authentication", "API Key");
    fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);

    await waitFor(() => expect(networking.updateMCPServer).toHaveBeenCalledTimes(1));
    expect(vi.mocked(networking.updateMCPServer).mock.calls[0][1]).toEqual({
      server_id: "srv_1",
      auth_type: "api_key",
      oauth_passthrough: false,
    });
  });

  it("keeps the draft open without a write if another admin changed the edited setting", async () => {
    const error = vi.spyOn(toast, "error");
    const { rerender } = render(editor(BASE));
    fireEvent.change(screen.getByPlaceholderText("e.g. 60"), { target: { value: "7" } });
    rerender(editor({ ...BASE, rpm: 9 }));
    fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);

    await waitFor(() => expect(error).toHaveBeenCalledWith(expect.stringContaining("Reopen the server")));
    expect(networking.updateMCPServer).not.toHaveBeenCalled();
    expect(screen.getByDisplayValue("7")).toBeInTheDocument();
    error.mockRestore();
  });

  it("keeps a refetched cost when an admin edits the description", async () => {
    const initial = { server_name: "srv", mcp_server_cost_info: { default_cost_per_query: 1 } };
    const latest = { server_name: "srv", mcp_server_cost_info: { default_cost_per_query: 2 } };
    vi.mocked(networking.updateMCPServer).mockResolvedValue(BASE as never);
    const { rerender } = render(editor({ ...BASE, mcp_info: initial }));
    fireEvent.change(screen.getByDisplayValue("a server"), { target: { value: "edited" } });
    rerender(editor({ ...BASE, mcp_info: latest }));
    fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);

    await waitFor(() => expect(networking.updateMCPServer).toHaveBeenCalledTimes(1));
    expect(vi.mocked(networking.updateMCPServer).mock.calls[0][1]).toEqual({
      server_id: "srv_1",
      description: "edited",
      mcp_info: { ...latest, description: "edited" },
    });
  });

  it("uses the completed server with the same ID as the baseline when reopening", async () => {
    vi.mocked(networking.updateMCPServer).mockResolvedValue(BASE as never);
    const partialServer = { ...BASE, transport: null, url: null, description: "" };
    const { rerender } = render(editor(partialServer));
    rerender(editor(BASE));
    expect(screen.getByLabelText("Description")).toHaveValue(BASE.description);
    fireEvent.change(screen.getByPlaceholderText("e.g. 60"), { target: { value: "7" } });
    fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
    await waitFor(() => expect(networking.updateMCPServer).toHaveBeenCalledTimes(1));
    expect(vi.mocked(networking.updateMCPServer).mock.calls[0][1]).toStrictEqual({ server_id: "srv_1", rpm: 7 });
  });

  it("leaves another person's change alone when the server is refetched behind an open form", async () => {
    vi.mocked(networking.updateMCPServer).mockResolvedValue(BASE as never);
    const { rerender } = render(editor(BASE));
    rerender(editor({ ...BASE, url: "https://moved.example.com/mcp", description: "changed elsewhere" }));
    fireEvent.change(screen.getByPlaceholderText("e.g. 60"), { target: { value: "7" } });
    fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);

    await waitFor(() => expect(networking.updateMCPServer).toHaveBeenCalledTimes(1));
    expect(vi.mocked(networking.updateMCPServer).mock.calls[0][1]).toEqual({ server_id: "srv_1", rpm: 7 });
  });

  it.each([
    ["clears the stored environment when an empty one is typed", "{}", {}],
    ["replaces the stored environment", '{"B": "2"}', { B: "2" }],
  ])("%s", async (_, typed, env) => {
    const server: MCPServer = { ...BASE, transport: "stdio", url: null, command: "npx", args: ["-y", "pkg"] };
    vi.mocked(networking.updateMCPServer).mockResolvedValue(server as never);
    renderEditor(server);
    fireEvent.change(screen.getByLabelText("Environment (JSON object)"), { target: { value: typed } });
    fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);

    await waitFor(() => expect(networking.updateMCPServer).toHaveBeenCalledTimes(1));
    expect(vi.mocked(networking.updateMCPServer).mock.calls[0][1]).toEqual({ server_id: "srv_1", env });
  });

  it("sends only the new connection when a stdio server moves to HTTP", async () => {
    const server: MCPServer = { ...BASE, transport: "stdio", url: null, command: "npx", args: ["-y", "pkg"] };
    vi.mocked(networking.updateMCPServer).mockResolvedValue(server as never);
    renderEditor(server);
    await selectOption("Transport Type", "Streamable HTTP");
    const url = "https://moved.example.com/mcp";
    fireEvent.change(screen.getByLabelText(/MCP Server URL/), { target: { value: url } });
    fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);

    await waitFor(() => expect(networking.updateMCPServer).toHaveBeenCalledTimes(1));
    const [, payload] = vi.mocked(networking.updateMCPServer).mock.calls[0];
    expect(payload).toMatchObject({ server_id: "srv_1", transport: "http", url });
    ["rpm", "description", "mcp_info", "static_headers"].forEach((field) => expect(payload).not.toHaveProperty(field));
  });

  it("says nothing was saved when nothing was edited", async () => {
    const info = vi.spyOn(toast, "info");
    const success = vi.spyOn(toast, "success");
    renderEditor();
    fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);

    await waitFor(() => expect(info).toHaveBeenCalledWith("Nothing to save"));
    expect(success).not.toHaveBeenCalled();
    expect(networking.updateMCPServer).not.toHaveBeenCalled();
  });

  it("never sends a server-owned field the form does not bind", async () => {
    const payload = await editRpmAndCapture({
      ...BASE,
      status: "healthy",
      last_health_check: "2024-01-02T00:00:00Z",
      health_check_error: null,
      teams: [{ team_id: "t1" }],
      allowed_tools: ["a"],
      has_user_credential: true,
      approval_status: "active",
      submitted_by: "someone",
      submitted_at: "2024-01-01T00:00:00Z",
      reviewed_at: "2024-01-02T00:00:00Z",
      review_notes: "looks fine",
    } as MCPServer);

    for (const leaked of [
      "created_at",
      "created_by",
      "updated_at",
      "updated_by",
      "status",
      "last_health_check",
      "health_check_error",
      "teams",
      "has_user_credential",
      "approval_status",
      "submitted_by",
      "submitted_at",
      "reviewed_at",
      "review_notes",
    ]) {
      expect(payload).not.toHaveProperty(leaked);
    }
  });
});

describe("MCPServerEdit live tool preview", () => {
  beforeEach(() => {
    vi.resetAllMocks();
    vi.mocked(networking.listMCPTools).mockResolvedValue({
      tools: [],
      error: "connection_error",
      message: "Saved credentials rejected",
    });
    vi.mocked(networking.testMCPToolsListRequest).mockResolvedValue({
      tools: [
        { name: "echo", description: "Echo the supplied message", inputSchema: { type: "object", properties: {} } },
      ],
    });
  });

  it("replaces the saved connection failure with tools after correcting Basic Auth without saving", async () => {
    renderEditor();
    expect(await screen.findByText("Saved credentials rejected")).toBeInTheDocument();
    await selectOption("Authentication", "Basic Auth");
    fireEvent.change(screen.getByLabelText("Authentication Value"), { target: { value: "preview:correct" } });
    expect(screen.queryByText("Saved credentials rejected")).not.toBeInTheDocument();
    expect(screen.getByText("Loading tools...")).toBeInTheDocument();
    expect(networking.testMCPToolsListRequest).not.toHaveBeenCalled();
    fireEvent.click(await screen.findByRole("button", { name: "Flat List" }));
    expect(screen.getByText("echo")).toBeInTheDocument();
    const expectedConfig = {
      server_id: BASE.server_id,
      url: BASE.url,
      auth_type: "basic",
      credentials: { auth_value: "preview:correct" },
    };
    expect(networking.testMCPToolsListRequest).toHaveBeenCalledExactlyOnceWith(
      "access-token",
      expect.objectContaining(expectedConfig),
    );
    expect(networking.updateMCPServer).not.toHaveBeenCalled();
  });

  it("refreshes tools when a static header is corrected", async () => {
    renderEditor({ ...BASE, static_headers: { "X-Preview-Key": "wrong" } });
    expect(await screen.findByText("Saved credentials rejected")).toBeInTheDocument();
    fireEvent.change(screen.getByPlaceholderText("Header value"), { target: { value: "correct" } });
    fireEvent.click(await screen.findByRole("button", { name: "Flat List" }));
    expect(screen.getByText("echo")).toBeInTheDocument();
    expect(networking.testMCPToolsListRequest).toHaveBeenCalledExactlyOnceWith(
      "access-token",
      expect.objectContaining({ static_headers: { "X-Preview-Key": "correct" } }),
    );
  });

  it("coalesces URL edits and ignores an older failed preview after the latest preview succeeds", async () => {
    const user = userEvent.setup();
    const older = Promise.withResolvers<{ tools: never[]; error: string; message: string }>();
    vi.mocked(networking.testMCPToolsListRequest).mockImplementationOnce(() => older.promise);
    renderEditor();
    expect(await screen.findByText("Saved credentials rejected")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("MCP Server URL"), { target: { value: "https://first.example/mcp" } });
    await waitFor(() => expect(networking.testMCPToolsListRequest).toHaveBeenCalledTimes(1));
    await user.clear(screen.getByLabelText("MCP Server URL"));
    await user.type(screen.getByLabelText("MCP Server URL"), "https://latest.example/mcp");
    expect(networking.testMCPToolsListRequest).toHaveBeenCalledTimes(1);
    fireEvent.click(await screen.findByRole("button", { name: "Flat List" }));
    expect(screen.getByText("echo")).toBeInTheDocument();
    expect(networking.testMCPToolsListRequest).toHaveBeenCalledTimes(2);
    expect(networking.testMCPToolsListRequest).toHaveBeenLastCalledWith(
      "access-token",
      expect.objectContaining({ url: "https://latest.example/mcp" }),
    );
    await act(async () => older.resolve({ tools: [], error: "connection_error", message: "Older request failed" }));
    expect(screen.getByText("echo")).toBeInTheDocument();
    expect(screen.queryByText("Older request failed")).not.toBeInTheDocument();
  });

  it("ignores a saved-record response after editing and restores saved discovery when changes are reverted", async () => {
    const saved = Promise.withResolvers<{ tools: never[]; error: string; message: string }>();
    vi.mocked(networking.listMCPTools).mockImplementationOnce(() => saved.promise);
    renderEditor();
    await waitFor(() => expect(networking.listMCPTools).toHaveBeenCalledTimes(1));
    fireEvent.change(screen.getByLabelText("MCP Server URL"), { target: { value: "https://correct.example/mcp" } });
    fireEvent.click(await screen.findByRole("button", { name: "Flat List" }));
    expect(screen.getByText("echo")).toBeInTheDocument();
    await act(async () => saved.resolve({ tools: [], error: "connection_error", message: "Stale saved response" }));
    expect(screen.getByText("echo")).toBeInTheDocument();
    expect(screen.queryByText("Stale saved response")).not.toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("MCP Server URL"), { target: { value: BASE.url } });
    expect(await screen.findByText("Saved credentials rejected")).toBeInTheDocument();
    expect(networking.listMCPTools).toHaveBeenCalledTimes(2);
  });
});
