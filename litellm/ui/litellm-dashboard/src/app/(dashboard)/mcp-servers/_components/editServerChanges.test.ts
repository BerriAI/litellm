import { describe, expect, it } from "vitest";

import type { MCPServer } from "@/components/mcp_tools/types";

import { buildPartialViewPayload } from "./editServerChanges";
import type { EditServerFormValues, EditServerUiState } from "./editServerPayload";
import { mapMcpEditDefaults } from "./mapper";
import type { EditGroup } from "./mcpAccess";

const OPENED = {
  server_id: "srv",
  server_name: "Search",
  alias: "search",
  description: "finds things",
  url: "https://mcp.example.com",
  transport: "http",
  auth_type: "none",
  rpm: 10,
  allowed_tools: ["alpha", "beta"],
  static_headers: { "X-Key": "[hidden]" },
  env_vars: [{ name: "TOKEN", value: "[hidden]", scope: "global" }],
  mcp_info: {
    server_name: "Search",
    description: "finds things",
    logo_url: "/logo.png",
    tool_allowlist_enforced: true,
  },
} as unknown as MCPServer;

const ROLE: readonly EditGroup[] = ["limits", "metadata", "connection"];

interface Save {
  readonly opened?: MCPServer;
  readonly latest?: MCPServer;
  readonly ui?: Partial<EditServerUiState>;
  readonly editable?: readonly EditGroup[];
}

const save = (
  edit: EditServerFormValues,
  { opened = OPENED, latest = opened, ui = {}, editable = ROLE }: Save = {},
) => {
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
  return buildPartialViewPayload({ ...values, ...edit }, values, state, { latest, editable: new Set(editable) });
};

const sent = (edit: EditServerFormValues, options?: Save) => {
  const result = save(edit, options);
  if (result.kind !== "ok") throw new Error(`Expected a payload, got ${result.kind}`);
  return JSON.parse(JSON.stringify(result.payload)) as unknown;
};

const NOT_FOR_A_ROLE: EditServerFormValues = {
  url: "https://other.example.com",
  alias: "find",
  allow_all_keys: true,
  static_headers: [{ header: "X-Key", value: "new" }],
  env_vars: [],
  credentials: { client_id: "app" },
};

describe("buildPartialViewPayload", () => {
  it("has nothing to send when nothing was edited", () => {
    expect(save({})).toEqual({ kind: "unchanged" });
  });

  it.each<readonly [string, EditServerFormValues, Partial<EditServerUiState>, object]>([
    ["a limit", { rpm: 60 }, {}, { rpm: 60 }],
    ["a cleared limit", { rpm: null }, {}, { rpm: null }],
    ["a description", { description: "new" }, {}, { description: "new", mcp_info: { description: "new" } }],
    ["a tool description", {}, { toolNameToDescription: { alpha: "a" } }, { tool_name_to_description: { alpha: "a" } }],
    ["a removed logo", {}, { logoUrl: undefined }, { mcp_info: { logo_url: null } }],
    [
      "a tool turned off",
      {},
      { allowedTools: ["alpha"], hasToolAllowlistInteraction: true },
      { allowed_tools: ["alpha"], mcp_info: { tool_allowlist_enforced: true } },
    ],
  ])("sends only %s", (_name, edit, ui, expected) => {
    expect(sent(edit, { ui })).toEqual({ server_id: "srv", ...expected });
  });

  // A server saved through the API can list its tools without the flag.
  it("keeps every tool off when a role switches all of an unflagged list off", () => {
    const opened = { ...OPENED, mcp_info: { server_name: "Search", description: "finds things" } } as MCPServer;
    const ui = { allowedTools: [], hasToolAllowlistInteraction: true };

    expect(sent({}, { opened, ui })).toEqual({
      server_id: "srv",
      allowed_tools: [],
      mcp_info: { tool_allowlist_enforced: true },
    });
  });

  it("sends none of the fields a role cannot change", () => {
    expect(save(NOT_FOR_A_ROLE)).toEqual({ kind: "unchanged" });
    expect(sent({ ...NOT_FOR_A_ROLE, rpm: 60 })).toEqual({ server_id: "srv", rpm: 60 });
  });

  it("sends only what the role's permissions cover", () => {
    const edit = { rpm: 60, description: "new" };
    expect(sent(edit, { editable: ["limits"] })).toEqual({ server_id: "srv", rpm: 60 });
  });

  it("saves a limit on a stdio server whose program is not shown", () => {
    const opened = { ...OPENED, transport: "stdio", url: null, command: undefined } as unknown as MCPServer;
    expect(sent({ rpm: 60 }, { opened })).toEqual({ server_id: "srv", rpm: 60 });
  });

  it.each([
    ["the same field", { rpm: 60 }, { rpm: 77 }],
    ["the same info", { description: "mine" }, { mcp_info: { ...OPENED.mcp_info, description: "theirs" } }],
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
