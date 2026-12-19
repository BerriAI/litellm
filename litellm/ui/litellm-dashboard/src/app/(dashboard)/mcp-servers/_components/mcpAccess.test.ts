import { describe, expect, it } from "vitest";

import {
  canChooseAuthType,
  editableGroups,
  EVERY_GROUP,
  groupOfField,
  groupOfInfo,
  groupsForNewServer,
  mcpPageAccess,
} from "./mcpAccess";

const NOTHING = {
  isAdmin: false,
  canViewLiveConnections: false,
  canReadServers: false,
  canAddServer: false,
  canWriteToolsets: false,
};

describe("mcpPageAccess", () => {
  it("offers a user without roles nothing that changes MCP", () => {
    expect(mcpPageAccess("Internal User", [])).toEqual(NOTHING);
  });

  it("offers a proxy admin everything, even before their permissions load", () => {
    expect(Object.values(mcpPageAccess("Admin", []))).toEqual(Object.keys(NOTHING).map(() => true));
  });

  it.each([
    ["mcp.server.read", "canReadServers"],
    ["mcp.server.create", "canAddServer"],
    ["mcp.toolset.write", "canWriteToolsets"],
  ])("lets %s open only %s", (permission, action) => {
    expect(mcpPageAccess("Internal User", [permission])).toEqual({ ...NOTHING, [action]: true });
  });

  it("ignores a permission from a newer release", () => {
    expect(mcpPageAccess("Internal User", ["mcp.unheard.of"])).toEqual(NOTHING);
  });
});

describe("editableGroups", () => {
  it.each([
    [["mcp.server.limits.update"], ["limits"]],
    [["mcp.server.metadata.update"], ["metadata"]],
    [["mcp.server.connection.update"], []],
    [["mcp.server.connection.update", "mcp.server.config.read"], []],
    [["mcp.server.connection.update", "mcp.server.read", "mcp.server.config.read"], ["connection"]],
    [["mcp.server.read", "mcp.server.config.read"], []],
  ])("turns %j into %j", (permissions, groups) => {
    expect([...editableGroups(false, permissions)]).toEqual(groups);
  });

  it("keeps some settings for a proxy admin whatever a role holds", () => {
    const every = ["mcp.server.limits.update", "mcp.server.metadata.update", "mcp.server.connection.update"];
    expect(editableGroups(false, every).has("proxy_admin")).toBe(false);
    expect(editableGroups(true, [])).toBe(EVERY_GROUP);
  });
});

describe("groupsForNewServer", () => {
  it.each([
    ["a role that adds servers", { isAdmin: false, canAddServer: true }, false],
    ["someone who submits one for review", { isAdmin: false, canAddServer: false }, true],
    ["a proxy admin", { isAdmin: true, canAddServer: true }, true],
  ])("answers for %s whether the proxy admin settings are open", (_, access, expected) => {
    const groups = groupsForNewServer(access);
    expect(groups.has("proxy_admin")).toBe(expected);
    expect(groups.has("connection")).toBe(true);
  });
});

describe("canChooseAuthType", () => {
  it.each(["oauth2_token_exchange", "oauth2_id_jag", "aws_sigv4"])("keeps %s for a proxy admin", (authType) => {
    expect(canChooseAuthType(authType, EVERY_GROUP)).toBe(true);
    expect(canChooseAuthType(authType, new Set(["connection"]))).toBe(false);
  });

  it("leaves the other sign-in types to a role", () => {
    expect(canChooseAuthType("bearer_token", new Set(["connection"]))).toBe(true);
  });
});

describe("the group of a setting", () => {
  it.each([
    ["rpm", "limits"],
    ["description", "metadata"],
    ["url", "connection"],
    ["credentials.client_id", "connection"],
    ["command", "proxy_admin"],
    ["a_field_from_a_newer_release", "connection"],
  ])("puts %s in %s", (field, group) => {
    expect(groupOfField(field)).toBe(group);
  });

  it.each([
    ["logo_url", "metadata"],
    ["tool_allowlist_enforced", "connection"],
    ["mcp_server_cost_info", "proxy_admin"],
  ])("puts %s inside mcp_info in %s", (key, group) => {
    expect(groupOfInfo(key)).toBe(group);
  });
});
