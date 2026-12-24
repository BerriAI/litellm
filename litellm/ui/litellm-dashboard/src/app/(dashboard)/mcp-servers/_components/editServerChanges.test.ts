import { describe, expect, it } from "vitest";

import type { MCPServer } from "@/components/mcp_tools/types";

import { buildPartialViewPayload } from "./editServerChanges";
import type { EditServerFormValues, EditServerUiState } from "./editServerPayload";
import { mapMcpEditDefaults } from "./mapper";

const OPENED = {
  server_id: "srv",
  server_name: "Search",
  alias: "search",
  description: "finds things",
  url: "https://mcp.example.com",
  transport: "http",
  auth_type: "oauth2",
  oauth2_flow: "authorization_code",
  issuer: "https://id.example.com",
  authorization_url: "https://id.example.com",
  rpm: 10,
  allowed_tools: ["alpha", "beta"],
  static_headers: { "X-Key": "[hidden]", "X-Team": "[hidden]" },
  env_vars: [
    { name: "TOKEN", value: "[hidden]", scope: "global" },
    { name: "REGION", value: "[hidden]", scope: "global" },
  ],
  mcp_info: {
    server_name: "Search",
    description: "finds things",
    logo_url: "/logo.png",
    tool_allowlist_enforced: true,
  },
} as unknown as MCPServer;

interface Save {
  readonly opened?: MCPServer;
  readonly latest?: MCPServer;
  readonly ui?: Partial<EditServerUiState>;
}

const save = (edit: EditServerFormValues, { opened = OPENED, latest = opened, ui = {} }: Save = {}) => {
  // The form keeps the tool selection outside its fields.
  const values = { ...mapMcpEditDefaults(opened), allowed_tools: undefined } as EditServerFormValues;
  const state: EditServerUiState = {
    mcpServer: opened,
    logoUrl: opened.mcp_info?.logo_url || undefined,
    costConfig: {},
    allowedTools: opened.allowed_tools ?? [],
    hasExistingToolAllowlist: true,
    hasToolAllowlistInteraction: false,
    toolNameToDisplayName: {},
    toolNameToDescription: {},
    removeStoredApp: false,
    ...ui,
  };
  return buildPartialViewPayload({ ...values, ...edit }, values, state, latest);
};

const sent = (edit: EditServerFormValues, options?: Save) => {
  const result = save(edit, options);
  if (result.kind !== "ok") throw new Error(`Expected a payload, got ${result.kind}`);
  return JSON.parse(JSON.stringify(result.payload)) as unknown;
};

const header = (name: string, value: string) => ({ header: name, value });
const variable = (name: string, value: string) => ({ name, value, scope: "global" });

describe("buildPartialViewPayload", () => {
  it("has nothing to send when nothing was edited", () => {
    expect(save({})).toEqual({ kind: "unchanged" });
  });

  it.each([
    ["a limit", { rpm: 60 }, { rpm: 60 }],
    ["a cleared limit", { rpm: null }, { rpm: null }],
    ["a description", { description: "new" }, { description: "new", mcp_info: { description: "new" } }],
    ["a URL, without the issuer", { url: "https://mcp.example.com/v2" }, { url: "https://mcp.example.com/v2" }],
    ["a typed issuer", { issuer: "https://id.example.com/t1" }, { issuer: "https://id.example.com/t1" }],
    [
      "an authorization URL, without the issuer",
      { authorization_url: "https://id.example.com/login" },
      { authorization_url: "https://id.example.com/login" },
    ],
    ["a client, without the issuer", { credentials: { client_id: "app" } }, { credentials: { client_id: "app" } }],
    ["a transport, without the URL", { transport: "sse" }, { transport: "sse" }],
    ["an alias with the name", { alias: "find" }, { alias: "find", server_name: "Search" }],
    [
      "a name with the alias",
      { server_name: "Find" },
      { server_name: "Find", alias: "search", mcp_info: { server_name: "Find" } },
    ],
  ])("sends only %s", (_name, edit, expected) => {
    expect(sent(edit)).toEqual({ server_id: "srv", ...expected });
  });

  it("sends typed credentials with a new sign-in type, since the server clears the ones it is not sent", () => {
    const opened = { ...OPENED, auth_type: "true_passthrough", credentials: { scopes: ["read"] } } as MCPServer;
    expect(sent({ auth_type: "oauth_delegate" }, { opened })).toMatchObject({ credentials: { scopes: ["read"] } });
  });

  it("sends the edited and removed headers, and leaves the hidden ones out", () => {
    const static_headers = [header("X-Key", "new"), header("X-New", "1")];
    expect(sent({ static_headers })).toEqual({
      server_id: "srv",
      static_headers: { "X-Key": "new", "X-New": "1", "X-Team": null },
    });
  });

  it("sends the edited and removed variables, and leaves the hidden ones out", () => {
    const env_vars = [variable("TOKEN", "[hidden]"), variable("ZONE", "a")];
    expect(sent({ env_vars })).toEqual({
      server_id: "srv",
      env_vars: [variable("ZONE", "a"), { ...variable("REGION", ""), value: null }],
    });
  });

  it("replaces a variable that moved to another scope", () => {
    const [token, region] = [{ ...variable("TOKEN", ""), scope: "user" }, variable("REGION", "[hidden]")];
    expect(sent({ env_vars: [token, region] })).toEqual({
      server_id: "srv",
      env_vars: [token, { ...variable("TOKEN", "[hidden]"), value: null }],
    });
  });

  it.each([
    ["a header", { static_headers: [header("X-Renamed", "[hidden]"), header("X-Team", "[hidden]")] }, "X-Renamed"],
    ["a variable", { env_vars: [variable("RENAMED", "[hidden]"), variable("REGION", "[hidden]")] }, "RENAMED"],
    [
      "both",
      { static_headers: [header("X-Renamed", "[hidden]")], env_vars: [variable("RENAMED", "[hidden]")] },
      "X-Renamed, RENAMED",
    ],
  ])("asks for the value again when %s was renamed over a hidden one", (_name, edit, names) => {
    expect(save(edit)).toEqual({ kind: "hidden_value", names });
  });

  it("asks for the value again when an info entry would be sent as the placeholder", () => {
    expect(save({}, { ui: { logoUrl: "[hidden]" } })).toEqual({ kind: "hidden_value", names: "logo_url" });
  });

  it("sends a renamed header and variable once their values are typed", () => {
    const static_headers = [header("X-Renamed", "s"), header("X-Team", "[hidden]")];
    const env_vars = [variable("RENAMED", "v"), variable("REGION", "[hidden]")];
    expect(sent({ static_headers, env_vars })).toEqual({
      server_id: "srv",
      static_headers: { "X-Renamed": "s", "X-Key": null },
      env_vars: [variable("RENAMED", "v"), { ...variable("TOKEN", "[hidden]"), value: null }],
    });
  });

  it("clears a removed logo with a null, since the server keeps the info it is not sent", () => {
    expect(sent({}, { ui: { logoUrl: undefined } })).toEqual({ server_id: "srv", mcp_info: { logo_url: null } });
  });

  it("does not count tools the server no longer lists as an edit", () => {
    expect(save({}, { ui: { allowedTools: ["alpha"] } })).toEqual({ kind: "unchanged" });
    const ui = { allowedTools: ["alpha"], hasToolAllowlistInteraction: true };
    expect(sent({}, { ui })).toEqual({ server_id: "srv", allowed_tools: ["alpha"] });
  });

  it.each<readonly [string, Partial<EditServerUiState>, object, Partial<MCPServer>?]>([
    [
      "a cost",
      { costConfig: { default_cost_per_query: 1 } },
      { mcp_info: { mcp_server_cost_info: { default_cost_per_query: 1 } } },
    ],
    ["a tool name", { toolNameToDisplayName: { alpha: "Alpha" } }, { tool_name_to_display_name: { alpha: "Alpha" } }],
    [
      "a tool description",
      { toolNameToDescription: { alpha: "first" } },
      { tool_name_to_description: { alpha: "first" } },
    ],
    [
      "a client registered by Authorize",
      { dcrClient: { client_id: "new", client_secret: "typed" } },
      { credentials: { client_id: "new", client_secret: "typed" } },
    ],
    [
      "a removed app",
      { removeStoredApp: true },
      { credentials: { client_id: null, client_secret: null } },
      { auth_type: "true_passthrough" },
    ],
    [
      "all tools turned off",
      { allowedTools: [], hasExistingToolAllowlist: false, hasToolAllowlistInteraction: true },
      { allowed_tools: [], mcp_info: { tool_allowlist_enforced: true } },
      { allowed_tools: [] },
    ],
  ])("sends %s", (_name, ui, expected, server) => {
    expect(sent({}, { ui, opened: { ...OPENED, ...server } })).toEqual({ server_id: "srv", ...expected });
  });

  it("saves a limit on a stdio server whose program is not shown", () => {
    const opened = { ...OPENED, transport: "stdio", url: null, command: undefined } as unknown as MCPServer;
    expect(sent({ rpm: 60 }, { opened })).toEqual({ server_id: "srv", rpm: 60 });
    expect(save({ args: ["-y"] }, { opened })).toEqual({ kind: "stdio_command_required" });
  });

  it("sends a typed stdio command when the view shows none", () => {
    const opened = { ...OPENED, transport: "stdio", url: null, command: undefined } as unknown as MCPServer;
    expect(sent({ command: "python" }, { opened })).toEqual({ server_id: "srv", command: "python" });
  });

  it("clears the display name with the name, rather than naming the server after its shortened URL", () => {
    const expected = { server_id: "srv", server_name: "", alias: "search", mcp_info: { server_name: null } };
    expect(sent({ server_name: "" })).toEqual(expected);
  });

  it("keeps a typed name that matches the shown URL", () => {
    const name = "https://mcp.example.com";
    const expected = { server_id: "srv", server_name: name, alias: "search", mcp_info: { server_name: name } };
    expect(sent({ server_name: name })).toEqual(expected);
  });

  it.each([
    ["the same field", { rpm: 60 }, { rpm: 77 }],
    ["the same info", { description: "mine" }, { mcp_info: { ...OPENED.mcp_info, description: "theirs" } }],
    ["the URL under a new client", { credentials: { client_id: "app" } }, { url: "https://other.example.com" }],
    ["the name sent with an alias", { alias: "find" }, { server_name: "Other" }],
  ])("stops when someone else changed %s", (_name, edit, change) => {
    expect(save(edit, { latest: { ...OPENED, ...change } })).toEqual({ kind: "conflict" });
  });

  it.each([
    ["another field", { rpm: 60 }, { description: "theirs" }],
    ["other info", { description: "mine" }, { mcp_info: { ...OPENED.mcp_info, logo_url: "/new.png" } }],
  ])("goes ahead when someone else changed %s", (_name, edit, change) => {
    expect(save(edit, { latest: { ...OPENED, ...change } }).kind).toBe("ok");
  });
});
