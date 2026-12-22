import { beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";

import * as networking from "@/components/networking";
import type { MCPServer } from "@/components/mcp_tools/types";
import { toast } from "@/lib/toast";
import { setSecureItem } from "@/utils/secureStorage";

import MCPServerEdit, { EDIT_OAUTH_UI_STATE_KEY } from "./mcp_server_edit";
import { selectOption } from "./testUtils";

vi.mock("@/components/networking", () => ({
  updateMCPServer: vi.fn(),
  listMCPTools: vi.fn().mockResolvedValue({ tools: [], error: null }),
  storeMCPOAuthUserCredential: vi.fn().mockResolvedValue({}),
  testMCPToolsListRequest: vi.fn().mockResolvedValue({ tools: [], error: null }),
  exchangeMcpOAuthToken: vi.fn().mockResolvedValue({ access_token: "token", expires_in: 3600 }),
}));

const SERVER = {
  server_id: "srv_1",
  server_name: "srv",
  alias: "srv_alias",
  description: "a server",
  transport: "http",
  url: "https://example.com",
  auth_type: "oauth2",
  oauth2_flow: "authorization_code",
  issuer: "https://id.example.com",
  rpm: 30,
  available_on_public_internet: true,
  static_headers: { "X-Key": "[hidden]" },
  mcp_info: { server_name: "srv", description: "a server" },
  mcp_access_groups: [],
} as unknown as MCPServer;

const FULL_BODY = {
  server_id: "srv_1",
  server_name: "srv",
  alias: "srv_alias",
  description: "a server",
  transport: "http",
  url: "https://example.com",
  auth_type: "oauth2",
  oauth_flow_type: "interactive",
  oauth2_flow: "authorization_code",
  issuer: "https://id.example.com",
  rpm: 30,
  static_headers: { "X-Key": "[hidden]" },
  env_vars: [],
  extra_headers: [],
  disallowed_tools: [],
  mcp_access_groups: [],
  allow_all_keys: false,
  available_on_public_internet: true,
  delegate_auth_to_upstream: false,
  oauth_passthrough: false,
  dcr_bridge: false,
  tool_name_to_display_name: null,
  tool_name_to_description: null,
  mcp_info: { server_name: "srv", description: "a server", mcp_server_cost_info: null, tool_allowlist_enforced: false },
};

const editor = (server: MCPServer, showsPartialView?: boolean) => (
  <MCPServerEdit
    mcpServer={server}
    showsPartialView={showsPartialView}
    accessToken="access-token"
    userID="user-1"
    onCancel={vi.fn()}
    onSuccess={vi.fn()}
    availableAccessGroups={[]}
  />
);

const fill = (label: string | RegExp, value: string) =>
  fireEvent.change(screen.getByLabelText(label), { target: { value } });
const clickSave = () => fireEvent.click(screen.getAllByRole("button", { name: "Save Changes" })[0]);

const saveAndReadBody = async (): Promise<unknown> => {
  clickSave();
  await waitFor(() => expect(networking.updateMCPServer).toHaveBeenCalledTimes(1));
  return JSON.parse(JSON.stringify(vi.mocked(networking.updateMCPServer).mock.calls[0][1]));
};

beforeEach(() => {
  vi.clearAllMocks();
  window.sessionStorage.clear();
  vi.mocked(networking.updateMCPServer).mockResolvedValue(SERVER as never);
});

describe("MCPServerEdit that shows the whole server", () => {
  it.each([
    ["nothing", () => {}, {}],
    [
      "the description",
      () => fill("Description", "new"),
      { description: "new", mcp_info: { ...FULL_BODY.mcp_info, description: "new" } },
    ],
    ["the URL", () => fill("MCP Server URL", "https://b.example.com/mcp"), { url: "https://b.example.com/mcp" }],
    [
      "the limit",
      () => fireEvent.change(screen.getByPlaceholderText("e.g. 60"), { target: { value: "7" } }),
      { rpm: 7 },
    ],
    ["the alias", () => fill("Alias", "other"), { alias: "other" }],
    [
      "a header",
      () => fireEvent.change(screen.getByPlaceholderText("Header value"), { target: { value: "v" } }),
      { static_headers: { "X-Key": "v" } },
    ],
  ])("sends every field after an edit of %s", async (_name, edit, changes) => {
    render(editor(SERVER));
    edit();
    expect(await saveAndReadBody()).toEqual({ ...FULL_BODY, ...changes });
  });

  it("lets the second save win when someone else changed the same field", async () => {
    const { rerender } = render(editor(SERVER));
    fill("Description", "mine");
    rerender(editor({ ...SERVER, description: "theirs", rpm: 60 }));
    const mcp_info = { ...FULL_BODY.mcp_info, description: "mine" };
    expect(await saveAndReadBody()).toEqual({ ...FULL_BODY, description: "mine", mcp_info });
  });
});

describe("MCPServerEdit that shows part of the server", () => {
  it("sends only the edited field", async () => {
    render(editor(SERVER, true));
    fill("Description", "new");
    const expected = { server_id: "srv_1", description: "new", mcp_info: { description: "new" } };
    expect(await saveAndReadBody()).toEqual(expected);
  });

  it("saves although a required value is missing from the view", async () => {
    render(editor({ ...SERVER, url: undefined, transport: "stdio" } as unknown as MCPServer, true));
    fill("Description", "new");
    expect(await saveAndReadBody()).toMatchObject({ server_id: "srv_1", description: "new" });
  });

  it("clears the sign-in settings that a new sign-in type cannot use", async () => {
    render(editor(SERVER, true));
    await selectOption("Authentication", "None");
    const cleared = { issuer: null, authorization_url: null, token_url: null, registration_url: null };
    expect(await saveAndReadBody()).toEqual({ server_id: "srv_1", auth_type: "none", ...cleared });
  });

  it("says so and sends nothing when nothing was edited", async () => {
    const info = vi.spyOn(toast, "info");
    render(editor(SERVER, true));
    clickSave();
    await waitFor(() => expect(info).toHaveBeenCalledWith("Nothing to save"));
    expect(networking.updateMCPServer).not.toHaveBeenCalled();
  });

  it("keeps someone else's change to another field when the server is refetched behind the form", async () => {
    const { rerender } = render(editor(SERVER, true));
    fill("Description", "mine");
    rerender(editor({ ...SERVER, rpm: 60 }, true));
    expect(await saveAndReadBody()).not.toHaveProperty("rpm");
  });

  it("stops the save when someone else changed the same field", async () => {
    const error = vi.spyOn(toast, "error");
    const { rerender } = render(editor(SERVER, true));
    fill("Description", "mine");
    rerender(editor({ ...SERVER, description: "theirs" }, true));
    clickSave();
    await waitFor(() => expect(error).toHaveBeenCalledWith(expect.stringContaining("Someone changed a setting")));
    expect(networking.updateMCPServer).not.toHaveBeenCalled();
    expect(screen.getByLabelText("Description")).toHaveValue("mine");
  });

  it("asks for a hidden value again when its header was renamed", async () => {
    const error = vi.spyOn(toast, "error");
    render(editor(SERVER, true));
    fireEvent.change(screen.getByPlaceholderText(/^Header name/), { target: { value: "X-Renamed" } });
    clickSave();
    await waitFor(() =>
      expect(error).toHaveBeenCalledWith(expect.stringContaining("The value of X-Renamed is hidden")),
    );
    expect(networking.updateMCPServer).not.toHaveBeenCalled();

    fireEvent.change(screen.getByPlaceholderText("Header value"), { target: { value: "typed" } });
    const static_headers = { "X-Renamed": "typed", "X-Key": null };
    expect(await saveAndReadBody()).toEqual({ server_id: "srv_1", static_headers });
  });

  it("compares a draft restored after sign-in with the server it was opened from", async () => {
    const formValues = { ...SERVER, description: "mine", static_headers: [{ header: "X-Key", value: "[hidden]" }] };
    setSecureItem(EDIT_OAUTH_UI_STATE_KEY, JSON.stringify({ serverId: "srv_1", formValues, opened: SERVER }));
    render(editor({ ...SERVER, rpm: 60 }, true));
    await waitFor(() => expect(screen.getByLabelText("Description")).toHaveValue("mine"));
    const expected = { server_id: "srv_1", description: "mine", mcp_info: { description: "mine" } };
    expect(await saveAndReadBody()).toEqual(expected);
  });

  it.each(["oauth2", "true_passthrough", "oauth_delegate"])("offers no sign-in for %s", (auth_type) => {
    render(editor({ ...SERVER, auth_type }, true));
    expect(screen.queryByRole("button", { name: /Authorize/ })).not.toBeInTheDocument();
    expect(screen.getByText("Someone who sees the whole server can authorize it.")).toBeInTheDocument();
  });

  it("stores no token or client when a sign-in comes back to a partial view", async () => {
    const client = { client_id: "registered", dcr_server_url: "https://example.com" };
    const flow = { state: "s1", codeVerifier: "v", serverId: "temp", redirectUri: "/cb", flowSource: "edit", client };
    setSecureItem("litellm-mcp-oauth-flow-state", JSON.stringify(flow));
    setSecureItem("litellm-mcp-oauth-result", JSON.stringify({ state: "s1", code: "c" }));
    const formValues = { ...SERVER, description: "mine", static_headers: [{ header: "X-Key", value: "[hidden]" }] };
    setSecureItem(EDIT_OAUTH_UI_STATE_KEY, JSON.stringify({ serverId: "srv_1", formValues, opened: SERVER }));
    const partial = render(editor(SERVER, true));
    await waitFor(() => expect(screen.getByLabelText("Description")).toHaveValue("mine"));
    const expected = { server_id: "srv_1", description: "mine", mcp_info: { description: "mine" } };
    expect(await saveAndReadBody()).toEqual(expected);
    expect(networking.exchangeMcpOAuthToken).not.toHaveBeenCalled();
    expect(networking.storeMCPOAuthUserCredential).not.toHaveBeenCalled();
    partial.unmount();
    render(editor(SERVER));
    await new Promise((resolve) => setTimeout(resolve, 100));
    expect(networking.exchangeMcpOAuthToken).not.toHaveBeenCalled();
  });

  it("drops a draft that was made while the whole server was visible", async () => {
    const info = vi.spyOn(toast, "info");
    const formValues = { ...SERVER, url: "https://example.com/mcp", description: "old" };
    setSecureItem(EDIT_OAUTH_UI_STATE_KEY, JSON.stringify({ serverId: "srv_1", formValues }));
    render(editor(SERVER, true));
    clickSave();
    await waitFor(() => expect(info).toHaveBeenCalledWith("Nothing to save"));
    expect(screen.getByLabelText("Description")).toHaveValue("a server");
    expect(networking.updateMCPServer).not.toHaveBeenCalled();
  });

  it("does not try an edited header against the shortened URL", async () => {
    render(editor({ ...SERVER, auth_type: "none" }, true));
    fireEvent.change(screen.getByPlaceholderText("Header value"), { target: { value: "typed" } });
    await new Promise((resolve) => setTimeout(resolve, 800));
    expect(networking.testMCPToolsListRequest).not.toHaveBeenCalled();
  });
});
