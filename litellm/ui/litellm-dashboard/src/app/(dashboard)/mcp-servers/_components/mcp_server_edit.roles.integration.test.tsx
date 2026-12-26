import type { ReactElement } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";

import * as networking from "@/components/networking";
import { backgroundFetchClient } from "@/lib/http/api";
import { ApiError } from "@/lib/http/client";
import type { MCPServer } from "@/components/mcp_tools/types";
import { toast } from "@/lib/toast";
import type { PermissionName } from "@/utils/permissions";

import MCPServerEdit from "./mcp_server_edit";
import { editableGroups } from "./mcpAccess";

vi.mock("@/components/networking", () => ({
  updateMCPServer: vi.fn(),
  listMCPTools: vi.fn().mockResolvedValue({ tools: [], error: null }),
  storeMCPOAuthUserCredential: vi.fn(),
  testMCPToolsListRequest: vi.fn().mockResolvedValue({ tools: [], error: null }),
  exchangeMcpOAuthToken: vi.fn(),
}));

vi.mock("@/lib/http/api", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/http/api")>()),
  backgroundFetchClient: { GET: vi.fn().mockResolvedValue({ data: { tools: [] } }) },
}));

const SERVER = {
  server_id: "srv_1",
  server_name: "srv",
  alias: "srv_alias",
  description: "a server",
  transport: "http",
  url: "https://example.com",
  auth_type: "none",
  rpm: 30,
  available_on_public_internet: true,
  static_headers: { "X-Station": "[hidden]" },
  mcp_info: { server_name: "srv", description: "a server" },
  mcp_access_groups: [],
} as unknown as MCPServer;

const EVERY_PERMISSION: readonly PermissionName[] = [
  "mcp.server.read",
  "mcp.server.config.read",
  "mcp.server.limits.update",
  "mcp.server.metadata.update",
  "mcp.server.connection.update",
];

const LIMITS: readonly PermissionName[] = ["mcp.server.read", "mcp.server.limits.update"];

const editorFor = (
  permissions: readonly PermissionName[],
  saved: Partial<typeof SERVER> = {},
  accessToken = "access-token",
) => (
  <MCPServerEdit
    mcpServer={{ ...SERVER, ...saved }}
    editable={editableGroups(false, permissions, SERVER)}
    showsPartialView
    accessToken={accessToken}
    onCancel={vi.fn()}
    onSuccess={vi.fn()}
    availableAccessGroups={[]}
  />
);

const renderFor = (permissions: readonly PermissionName[], saved: Partial<typeof SERVER> = {}) =>
  render(editorFor(permissions, saved));

const fields = () => ({
  limit: screen.getByPlaceholderText("e.g. 60"),
  description: screen.getByLabelText("Description"),
  url: screen.getByLabelText("MCP Server URL"),
});

const change = (element: HTMLElement, value: string) => fireEvent.change(element, { target: { value } });
const clickSave = () => fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);

const savedBody = async (): Promise<unknown> => {
  clickSave();
  await waitFor(() => expect(networking.updateMCPServer).toHaveBeenCalledTimes(1));
  return JSON.parse(JSON.stringify(vi.mocked(networking.updateMCPServer).mock.calls[0][1]));
};

beforeEach(() => {
  vi.clearAllMocks();
  window.sessionStorage.clear();
  vi.mocked(networking.updateMCPServer).mockResolvedValue(SERVER as never);
});

describe("MCPServerEdit for a role", () => {
  it.each([
    {
      name: "limits",
      permissions: ["mcp.server.read", "mcp.server.limits.update"] as const,
      usable: ["limit"],
      edit: () => change(fields().limit, "7"),
      body: { server_id: "srv_1", rpm: 7 },
    },
    {
      name: "descriptions",
      permissions: ["mcp.server.read", "mcp.server.metadata.update"] as const,
      usable: ["description"],
      edit: () => change(fields().description, "new"),
      body: { server_id: "srv_1", description: "new", mcp_info: { description: "new" } },
    },
  ])("offers only $name and sends only that", async ({ permissions, usable, edit, body }) => {
    renderFor(permissions);

    Object.entries(fields()).forEach(([key, element]) =>
      usable.includes(key) ? expect(element).toBeEnabled() : expect(element).toBeDisabled(),
    );
    edit();

    expect(await savedBody()).toEqual(body);
  });

  it.each(["mcp.server.connection.update", "mcp.server.limits.update", "mcp.server.metadata.update"] as const)(
    "locks every field for someone who holds %s and may not read the server",
    (permission) => {
      renderFor([permission]);

      Object.values(fields()).forEach((element) => expect(element).toBeDisabled());
      expect(screen.getByText(/Your roles let you change some of these settings/)).toBeInTheDocument();
    },
  );

  const toolNames = ["search", "fetch", "purge"];
  const listsTools = (names: readonly string[] = toolNames) =>
    vi
      .mocked(backgroundFetchClient.GET)
      .mockResolvedValue({ data: { tools: names.map((name) => ({ name })) } } as never);
  const flatList = async () => fireEvent.click(await screen.findByRole("button", { name: "Flat List" }));
  const toggle = async (name: string) => {
    await flatList();
    fireEvent.click(screen.getByText(name));
  };
  const disableAll = () => fireEvent.click(screen.getByRole("button", { name: "Disable all" }));
  const reload = async (rerender: (ui: ReactElement) => void, saved: Partial<typeof SERVER>) => {
    rerender(editorFor(EVERY_PERMISSION, saved, "renewed-token"));
    await waitFor(() => expect(backgroundFetchClient.GET).toHaveBeenCalledTimes(2));
  };
  const enforced = { tool_allowlist_enforced: true };

  type Rerender = (ui: ReactElement) => void;
  type Saved = Partial<typeof SERVER>;

  it.each([
    {
      name: "keeps the tools the person's own grant leaves out",
      act: () => toggle("search"),
      sends: ["fetch", "purge"],
    },
    { name: "switches a tool back on", saved: ["fetch"], act: () => toggle("search"), sends: ["fetch", "search"] },
    {
      name: "keeps a saved tool the server does not list",
      saved: ["search", "gone"],
      act: () => toggle("search"),
      sends: ["gone"],
    },
    {
      name: "switches off a tool saved with the server's name in front",
      saved: ["srv_alias-search", "fetch"],
      act: () => toggle("search"),
      sends: ["fetch"],
    },
    {
      name: "keeps a tool it did not touch spelled the way it was saved",
      saved: ["srv_alias-search"],
      act: () => toggle("fetch"),
      sends: ["srv_alias-search", "fetch"],
    },
    {
      name: "keeps a tool switched off and then on again",
      act: async () => {
        await toggle("search");
        fireEvent.click(screen.getByText("search"));
      },
      sends: ["fetch", "purge", "search"],
    },
    {
      name: "switches every tool off",
      act: async () => {
        await flatList();
        disableAll();
      },
      sends: [],
    },
    {
      name: "switches every tool off while a search hides some",
      act: async () => {
        await flatList();
        change(screen.getByPlaceholderText(/search tools/i), "fet");
        disableAll();
      },
      sends: [],
    },
    {
      name: "switches a tool off in the grouped view",
      act: async () => {
        fireEvent.click(await screen.findByText("search"));
      },
      sends: ["fetch", "purge"],
    },
    {
      name: "keeps a tool switched off when the list is still reloading",
      act: async (rerender: Rerender, server: Saved) => {
        await toggle("search");
        vi.mocked(backgroundFetchClient.GET).mockReturnValue(new Promise(() => {}) as never);
        await reload(rerender, server);
      },
      sends: ["fetch", "purge"],
    },
    {
      name: "keeps a saved tool that a reload leaves out",
      act: async (rerender: Rerender, server: Saved) => {
        await toggle("search");
        listsTools(["search", "fetch"]);
        await reload(rerender, server);
        await waitFor(() => expect(screen.queryByText("purge")).not.toBeInTheDocument());
      },
      sends: ["fetch", "purge"],
    },
    {
      name: "keeps a tool switched on that a reload leaves out",
      saved: ["fetch"],
      act: async (rerender: Rerender, server: Saved) => {
        await toggle("search");
        listsTools(["fetch", "purge"]);
        await reload(rerender, server);
        await waitFor(() => expect(screen.queryByText("search")).not.toBeInTheDocument());
      },
      sends: ["fetch", "search"],
    },
    {
      name: "keeps the other tools on a server with no saved list when a reload comes back short",
      saved: [],
      act: async (rerender: Rerender, server: Saved) => {
        await toggle("search");
        listsTools(["search", "fetch"]);
        await reload(rerender, server);
        await waitFor(() => expect(screen.queryByText("purge")).not.toBeInTheDocument());
      },
      sends: ["fetch", "purge"],
    },
    {
      name: "keeps the saved tools when a reload fails",
      act: async (rerender: Rerender, server: Saved) => {
        await toggle("search");
        vi.mocked(backgroundFetchClient.GET).mockRejectedValue(new ApiError("No tools today.", 502, {}));
        await reload(rerender, server);
        await screen.findByText("No tools today.");
      },
      sends: ["fetch", "purge"],
    },
  ])("$name", async ({ saved = toolNames, act, sends }) => {
    vi.mocked(networking.listMCPTools).mockResolvedValue({ tools: [{ name: "search" }], error: null });
    listsTools();
    const server = { allowed_tools: saved };
    const { rerender } = renderFor(EVERY_PERMISSION, server);

    await act(rerender, server);

    expect(await savedBody()).toEqual({ server_id: "srv_1", allowed_tools: sends, mcp_info: enforced });
    expect(networking.listMCPTools).not.toHaveBeenCalled();
  });

  it.each([
    { list: "a saved list", saved: ["search", "gone"] },
    { list: "no saved list", saved: [] },
  ])("sends no tool list when the tools are left alone on a server with $list", async ({ saved }) => {
    listsTools(["search", "fetch"]);
    renderFor(EVERY_PERMISSION, { allowed_tools: saved });

    await screen.findByRole("button", { name: "Flat List" });
    change(fields().limit, "7");

    expect(await savedBody()).toEqual({ server_id: "srv_1", rpm: 7 });
  });

  it("shows a tool saved with the server's name in front as enabled", async () => {
    listsTools();
    renderFor(EVERY_PERMISSION, { allowed_tools: ["srv_alias-search"] });

    await flatList();

    expect(screen.getByText("1 of 3 tools enabled for user access")).toBeInTheDocument();
    change(fields().limit, "7");
    expect(await savedBody()).toEqual({ server_id: "srv_1", rpm: 7 });
  });

  it("locks the OAuth token settings no role may change, so no edit to them is lost", async () => {
    renderFor(EVERY_PERMISSION, { auth_type: "oauth2" });

    expect(screen.getByLabelText(/Token Header/)).toBeDisabled();
    expect(screen.getByRole("combobox", { name: /Token Endpoint Auth Method/ })).toBeDisabled();
  });

  it("shows why the tools could not be listed and leaves the saved ones alone", async () => {
    vi.mocked(backgroundFetchClient.GET).mockRejectedValue(
      new ApiError("The MCP server did not list its tools.", 502, {}),
    );
    renderFor(EVERY_PERMISSION, { allowed_tools: ["search"] });

    await screen.findByText("The MCP server did not list its tools.");
    change(fields().limit, "7");

    expect(await savedBody()).toEqual({ server_id: "srv_1", rpm: 7 });
  });

  it("shows a role the sharing settings it cannot change", () => {
    renderFor(EVERY_PERMISSION);

    expect(screen.getByText("Allow All LiteLLM Keys")).toBeVisible();
  });

  it("keeps what no role changes on a saved server read only", () => {
    renderFor(EVERY_PERMISSION);

    ["MCP Server Name", "Alias", "MCP Server URL", "Transport Type", "Authentication"].forEach((label) =>
      expect(screen.getByLabelText(label)).toBeDisabled(),
    );
    expect(screen.getByDisplayValue("X-Station")).toBeDisabled();
    expect(screen.getByLabelText("Description")).toBeEnabled();
    expect(fields().limit).toBeEnabled();
  });

  it("sends only the fields that changed", async () => {
    renderFor(EVERY_PERMISSION);
    change(fields().limit, "7");
    change(fields().description, "new");
    const expected = { server_id: "srv_1", rpm: 7, description: "new", mcp_info: { description: "new" } };
    expect(await savedBody()).toEqual(expected);
  });

  it("shows why the server refused and keeps what was typed", async () => {
    const refusal = "Only a proxy admin can change rpm. No role includes it.";
    vi.mocked(networking.updateMCPServer).mockRejectedValue(new ApiError(refusal, 400, { detail: { error: refusal } }));
    const failed = vi.spyOn(toast, "fromError");
    renderFor(LIMITS);

    change(fields().limit, "7");
    clickSave();

    await waitFor(() => expect(failed).toHaveBeenCalledWith(expect.stringContaining(refusal)));
    expect(fields().limit).toHaveValue(7);
  });

  // The server list fills mcp_info.server_name from the server's name even when none is stored.
  it("saves a server with no stored display name without sending one", async () => {
    renderFor(LIMITS);
    change(fields().limit, "31");
    expect(await savedBody()).toEqual({ server_id: "srv_1", rpm: 31 });
  });

  it("asks the person to reopen a server that changed meanwhile", async () => {
    const shown = vi.spyOn(toast, "error");
    vi.mocked(networking.updateMCPServer).mockRejectedValue(new ApiError("changed", 409, {}));
    renderFor(LIMITS);
    change(fields().limit, "31");
    clickSave();
    await waitFor(() => expect(shown).toHaveBeenCalledWith(expect.stringContaining("Reopen the server")));
  });
});
