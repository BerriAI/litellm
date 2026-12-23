import React from "react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import * as networking from "@/components/networking";
import type { MCPServer } from "@/components/mcp_tools/types";
import { ApiError } from "@/lib/http/client";
import { toast } from "@/lib/toast";
import CreateMCPServer from "./CreateMCPServer";
import MCPServerEdit from "./mcp_server_edit";
import { MCPServerView } from "./mcp_server_view";
import { groupsForNewServer } from "./mcpAccess";
import { selectOption } from "./testUtils";

vi.mock("@/components/networking", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/components/networking")>()),
  createMCPServer: vi.fn(),
  updateMCPServer: vi.fn(),
  listMCPTools: vi.fn().mockResolvedValue({ tools: [], error: null }),
  testMCPToolsListRequest: vi.fn().mockResolvedValue({ tools: [], error: null }),
  storeMCPOAuthUserCredential: vi.fn(),
  fetchOpenAPIRegistry: vi.fn().mockResolvedValue({ apis: [] }),
}));
const signedIn = vi.hoisted(() => ({ tokenResponse: null as { access_token: string } | null }));
vi.mock("@/hooks/useMcpOAuthFlow", () => ({
  useMcpOAuthFlow: () => ({
    startOAuthFlow: vi.fn(),
    status: "idle",
    error: null,
    tokenResponse: signedIn.tokenResponse,
    reset: vi.fn(),
  }),
}));
vi.mock("./mcp_server_cost_config", () => ({ default: () => null }));
vi.mock("./MCPPermissionManagement", () => ({ default: () => null }));
vi.mock("./mcp_tool_configuration", () => ({ default: () => null }));
vi.mock("./mcp_connection_status", () => ({ default: () => null }));

const server = {
  server_id: "srv-1",
  server_name: "tickets",
  alias: "tickets",
  transport: "http",
  url: "https://example.com/mcp",
  auth_type: "none",
  created_at: "2026-01-01T00:00:00Z",
  created_by: "admin",
  updated_at: "2026-01-01T00:00:00Z",
  updated_by: "admin",
  additional_auth: [{ id: "build", auth_type: "bearer_token" }],
} satisfies MCPServer;

const renderEdit = (mcpServer: MCPServer = server) => {
  render(
    <MCPServerEdit
      mcpServer={mcpServer}
      accessToken="token"
      onCancel={vi.fn()}
      onSuccess={vi.fn()}
      availableAccessGroups={[]}
    />,
  );
  return userEvent.setup();
};

const save = () => fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);
const account = (number: number) => within(screen.getByRole("group", { name: `Account ${number}` }));
const sentBody = () => vi.mocked(networking.updateMCPServer).mock.calls[0][1];

describe("server account screens", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    sessionStorage.clear();
    signedIn.tokenResponse = null;
    vi.mocked(networking.updateMCPServer).mockResolvedValue(server);
  });

  it("leaves the accounts out of an edit that never touched them", async () => {
    renderEdit();

    save();

    await waitFor(() => expect(networking.updateMCPServer).toHaveBeenCalledTimes(1));
    expect(sentBody()).not.toHaveProperty("additional_auth");
  });

  it("screens", async () => {
    const user = renderEdit();

    await user.click(screen.getByRole("button", { name: "Add account" }));
    fireEvent.change(account(2).getByLabelText("Account ID"), { target: { value: "deploy" } });
    fireEvent.change(account(2).getByLabelText("Token"), { target: { value: "stub-token" } });
    save();

    await waitFor(() => expect(networking.updateMCPServer).toHaveBeenCalledTimes(1));
    expect(sentBody().additional_auth).toEqual([
      { id: "build", auth_type: "bearer_token" },
      { id: "deploy", auth_type: "bearer_token", authentication_token: "stub-token" },
    ]);
  });

  it("keeps an OAuth account through an unrelated edit and a change to its scopes", async () => {
    const deploy = {
      id: "deploy",
      auth_type: "oauth2",
      oauth2_flow: "client_credentials",
      token_url: "https://auth.example.com/token",
      scopes: ["read"],
      token_endpoint_auth_method: "client_secret_post",
    } as const;
    const stored: MCPServer = { ...server, additional_auth: [deploy] };

    renderEdit(stored);
    fireEvent.change(screen.getByLabelText("Description"), { target: { value: "Ticket desk" } });
    save();

    await waitFor(() => expect(networking.updateMCPServer).toHaveBeenCalledTimes(1));
    expect(sentBody()).toMatchObject({ description: "Ticket desk" });
    expect(sentBody()).not.toHaveProperty("additional_auth");

    cleanup();
    vi.mocked(networking.updateMCPServer).mockClear();
    renderEdit(stored);
    fireEvent.change(account(1).getByLabelText("Scopes (space separated)"), { target: { value: "read write" } });
    save();

    await waitFor(() => expect(networking.updateMCPServer).toHaveBeenCalledTimes(1));
    expect(sentBody().additional_auth).toEqual([{ ...deploy, scopes: ["read", "write"] }]);
  });

  it("warns beside Authorize that signing in loses accounts that aren't saved", async () => {
    const user = renderEdit({ ...server, auth_type: "oauth2" });
    const lost = () => screen.queryByText(/accounts you haven't saved are lost/);
    expect(screen.getByRole("button", { name: /Authorize/ })).toBeInTheDocument();
    expect(lost()).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Add account" }));

    expect(lost()).toBeInTheDocument();
  });

  it("lists who is still assigned to an account the save removed", async () => {
    const warning = vi.spyOn(toast, "warning");
    vi.mocked(networking.updateMCPServer).mockResolvedValue({
      ...server,
      broken_assignments: { holders: [{ kind: "team", id: "team-1" }], total: 3 },
    });
    const user = renderEdit();

    await user.click(screen.getByRole("button", { name: "Remove account 1" }));
    save();

    await waitFor(() => expect(warning).toHaveBeenCalledTimes(1));
    expect(sentBody().additional_auth).toEqual([]);
    const [title, options] = warning.mock.calls[0];
    expect(title).toBe("Still assigned to a removed account: 3. Their calls to this server now fail.");
    render(<>{options?.description}</>);
    expect(screen.getByText(/Team team-1\s+and 2 more/)).toBeInTheDocument();
  });

  it("still warns about a removed account when the sign-in token fails to store", async () => {
    const warning = vi.spyOn(toast, "warning");
    const failed = vi.spyOn(toast, "fromError");
    signedIn.tokenResponse = { access_token: "stub-token" };
    vi.mocked(networking.storeMCPOAuthUserCredential).mockRejectedValue(new Error("store down"));
    vi.mocked(networking.updateMCPServer).mockResolvedValue({
      ...server,
      auth_type: "oauth2",
      broken_assignments: { holders: [{ kind: "team", id: "team-1" }], total: 1 },
    });
    const user = renderEdit({ ...server, auth_type: "oauth2" });

    await user.click(screen.getByRole("button", { name: "Remove account 1" }));
    save();

    await waitFor(() => expect(failed).toHaveBeenCalled());
    expect(warning).toHaveBeenCalledTimes(1);
  });

  it("asks for a stored secret again once the server says it can't read it", async () => {
    const body = { detail: { error: "can't be decrypted", unreadable_accounts: ["build"] } };
    vi.mocked(networking.updateMCPServer).mockRejectedValue(new ApiError("refused", 400, body));
    const user = renderEdit();

    await user.click(screen.getByRole("button", { name: "Add account" }));
    await user.click(screen.getByRole("button", { name: "Remove account 2" }));
    save();

    expect(await account(1).findByText("The stored value can't be read. Type it again.")).toBeInTheDocument();
  });

  it.each(["Internal User", "Admin"])(
    "offers no accounts to a %s who adds servers through a role or is view only",
    async (userRole) => {
      vi.mocked(networking.createMCPServer).mockResolvedValue(server);
      render(
        <CreateMCPServer
          userRole={userRole}
          addsDirectly
          editable={groupsForNewServer({ isFullAdmin: false, canAddServer: true })}
          accessToken="token"
          onCreateSuccess={vi.fn()}
          isModalVisible
          setModalVisible={vi.fn()}
          availableAccessGroups={[]}
        />,
      );
      await selectOption("Transport Type", "Streamable HTTP");
      fireEvent.change(await screen.findByPlaceholderText("https://your-mcp-server.com"), {
        target: { value: server.url },
      });
      fireEvent.change(screen.getAllByPlaceholderText("e.g., GitHub_MCP, Zapier_MCP, etc.")[0], {
        target: { value: "tickets" },
      });
      await selectOption("Authentication", "None");

      expect(screen.queryByRole("button", { name: "Add account" })).not.toBeInTheDocument();
      expect(screen.queryByText("Named accounts")).not.toBeInTheDocument();
      fireEvent.click(screen.getByRole("button", { name: "Add MCP Server" }));

      await waitFor(() => expect(networking.createMCPServer).toHaveBeenCalledTimes(1));
      expect(vi.mocked(networking.createMCPServer).mock.calls[0][1]).not.toHaveProperty("additional_auth");
    },
  );

  it("creates a server together with its account", async () => {
    vi.mocked(networking.createMCPServer).mockResolvedValue(server);
    const user = userEvent.setup();
    render(
      <CreateMCPServer
        userRole="Admin"
        accessToken="token"
        onCreateSuccess={vi.fn()}
        isModalVisible
        setModalVisible={vi.fn()}
        availableAccessGroups={[]}
      />,
    );
    await selectOption("Transport Type", "Streamable HTTP");
    fireEvent.change(await screen.findByPlaceholderText("https://your-mcp-server.com"), {
      target: { value: server.url },
    });
    fireEvent.change(screen.getAllByPlaceholderText("e.g., GitHub_MCP, Zapier_MCP, etc.")[0], {
      target: { value: "tickets" },
    });
    await selectOption("Authentication", "None");

    await user.click(screen.getByRole("button", { name: "Add account" }));
    fireEvent.change(account(1).getByLabelText("Account ID"), { target: { value: "build" } });
    fireEvent.change(account(1).getByLabelText("Token"), { target: { value: "stub-token" } });
    await user.click(screen.getByRole("button", { name: "Add MCP Server" }));

    await waitFor(() => expect(networking.createMCPServer).toHaveBeenCalledTimes(1));
    expect(vi.mocked(networking.createMCPServer).mock.calls[0][1].additional_auth).toEqual([
      { id: "build", auth_type: "bearer_token", authentication_token: "stub-token" },
    ]);
  });

  it("switching", async () => {
    vi.mocked(networking.createMCPServer).mockResolvedValue(server);
    const transport = (name: string) => selectOption("Transport Type", name);
    const added = [{ id: "deploy", auth_type: "bearer_token", authentication_token: "stub-token" }];
    const addAccount = async (user: ReturnType<typeof userEvent.setup>, number: number) => {
      await user.click(screen.getByRole("button", { name: "Add account" }));
      fireEvent.change(account(number).getByLabelText("Account ID"), { target: { value: "deploy" } });
      fireEvent.change(account(number).getByLabelText("Token"), { target: { value: "stub-token" } });
    };

    const editor = renderEdit();
    await addAccount(editor, 2);
    await transport("Server-Sent Events");
    expect(account(2).getByLabelText("Account ID")).toHaveValue("deploy");
    await transport("Standard Input/Output");
    expect(screen.queryByRole("group", { name: "Account 2" })).not.toBeInTheDocument();
    await transport("Streamable HTTP");
    fireEvent.change(await screen.findByPlaceholderText("https://your-mcp-server.com"), {
      target: { value: server.url },
    });
    expect(account(2).getByLabelText("Account ID")).toHaveValue("deploy");
    save();
    await waitFor(() => expect(networking.updateMCPServer).toHaveBeenCalledTimes(1));
    expect(sentBody().additional_auth).toEqual([{ id: "build", auth_type: "bearer_token" }, ...added]);
    cleanup();

    const user = userEvent.setup();
    render(
      <CreateMCPServer
        userRole="Admin"
        accessToken="token"
        onCreateSuccess={vi.fn()}
        isModalVisible
        setModalVisible={vi.fn()}
        availableAccessGroups={[]}
      />,
    );
    await transport("Streamable HTTP");
    fireEvent.change(screen.getAllByPlaceholderText("e.g., GitHub_MCP, Zapier_MCP, etc.")[0], {
      target: { value: "tickets" },
    });
    await addAccount(user, 1);
    await transport("Server-Sent Events");
    expect(account(1).getByLabelText("Account ID")).toHaveValue("deploy");
    await transport("Standard Input/Output");
    expect(screen.queryByRole("group", { name: "Account 1" })).not.toBeInTheDocument();
    await transport("Streamable HTTP");
    expect(account(1).getByLabelText("Account ID")).toHaveValue("deploy");
    fireEvent.change(await screen.findByPlaceholderText("https://your-mcp-server.com"), {
      target: { value: server.url },
    });
    await selectOption("Authentication", "None");
    await user.click(screen.getByRole("button", { name: "Add MCP Server" }));
    await waitFor(() => expect(networking.createMCPServer).toHaveBeenCalledTimes(1));
    expect(vi.mocked(networking.createMCPServer).mock.calls[0][1].additional_auth).toEqual(added);
  });

  it("hides the accounts of a true pass-through server on edit and keeps what was typed", async () => {
    const user = renderEdit();
    await user.click(screen.getByRole("button", { name: "Add account" }));
    fireEvent.change(account(2).getByLabelText("Account ID"), { target: { value: "deploy" } });

    await selectOption("Authentication", "True Pass-Through (no LiteLLM auth)");
    expect(screen.queryByRole("group", { name: "Account 2" })).not.toBeInTheDocument();
    expect(screen.getByText(/stored named accounts are kept/)).toBeInTheDocument();

    await selectOption("Authentication", "None");
    expect(account(2).getByLabelText("Account ID")).toHaveValue("deploy");
    expect(screen.queryByText(/stored named accounts are kept/)).not.toBeInTheDocument();
  });

  it("hides the accounts of a true pass-through server on create and keeps what was typed", async () => {
    const user = userEvent.setup();
    render(
      <CreateMCPServer
        userRole="Admin"
        accessToken="token"
        onCreateSuccess={vi.fn()}
        isModalVisible
        setModalVisible={vi.fn()}
        availableAccessGroups={[]}
      />,
    );
    await selectOption("Transport Type", "Streamable HTTP");
    await user.click(screen.getByRole("button", { name: "Add account" }));
    fireEvent.change(account(1).getByLabelText("Account ID"), { target: { value: "deploy" } });

    await selectOption("Authentication", "True Pass-Through (no LiteLLM auth)");
    expect(screen.queryByRole("group", { name: "Account 1" })).not.toBeInTheDocument();

    await selectOption("Authentication", "None");
    expect(account(1).getByLabelText("Account ID")).toHaveValue("deploy");
  });

  it.each([
    ["stored accounts", server.additional_auth, true],
    ["an unreadable set", "unreadable" as const, true],
    ["no accounts", [], false],
  ])("says a change of transport keeps %s", async (_name, additional_auth, kept) => {
    renderEdit({ ...server, additional_auth });
    const note = () => screen.queryByText(/stored named accounts are kept/);
    expect(note()).not.toBeInTheDocument();

    await selectOption("Transport Type", "Standard Input/Output");

    expect(!!note()).toBe(kept);
  });

  it.each([
    ["a YAML server", { is_config: true }, {}],
    ["a view-only admin", {}, { isViewOnly: true }],
  ])("shows the accounts read-only for %s", (_name, fields, props) => {
    const additional_auth = [
      { id: "build", auth_type: "bearer_token" as const },
      { id: "robot", auth_type: "oauth2" as const, oauth2_flow: "client_credentials" as const, scopes: ["read"] },
    ];
    render(
      <NuqsTestingAdapter searchParams="server_tab=settings" hasMemory>
        <QueryClientProvider client={new QueryClient()}>
          <MCPServerView
            mcpServer={{ ...server, ...fields, additional_auth }}
            onBack={vi.fn()}
            isProxyAdmin
            isEditing={false}
            accessToken="token"
            userRole="Admin"
            userID="admin"
            availableAccessGroups={[]}
            {...props}
          />
        </QueryClientProvider>
      </NuqsTestingAdapter>,
    );

    expect(account(1).getByLabelText("Account ID")).toHaveValue("build");
    expect(account(1).getByLabelText("Account ID")).toBeDisabled();
    expect(screen.queryByRole("button", { name: "Add account" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Remove account 1" })).not.toBeInTheDocument();
    expect(account(2).getByLabelText("Scopes (space separated)")).toHaveValue("read");
    expect(account(2).queryByLabelText("Token URL")).not.toBeInTheDocument();
  });
});
