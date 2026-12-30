import { describe, expect, it } from "vitest";

import {
  canChooseAuthType,
  canDecideSubmission,
  canDeleteServer,
  editableGroups,
  EVERY_GROUP,
  groupOfField,
  groupOfInfo,
  groupsForNewServer,
  mcpPageAccess,
  roleMayApprove,
} from "./mcpAccess";

const NOTHING = {
  isAdmin: false,
  isFullAdmin: false,
  canViewLiveConnections: false,
  canReadServers: false,
  canAddServer: false,
  canReadSubmissions: false,
  canDecideSubmissions: false,
  canCreateToolsets: false,
  canUpdateToolsets: false,
  canDeleteToolsets: false,
  canViewActivity: false,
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
    ["mcp.submission.read", "canReadSubmissions"],
    ["mcp.submission.approve", "canDecideSubmissions"],
    ["mcp.toolset.create", "canCreateToolsets"],
    ["mcp.toolset.update", "canUpdateToolsets"],
    ["mcp.toolset.delete", "canDeleteToolsets"],
    ["mcp.logs.read", "canViewActivity"],
  ])("lets %s open only %s", (permission, action) => {
    expect(mcpPageAccess("Internal User", [permission], { rolesEnabled: true })).toEqual({
      ...NOTHING,
      [action]: true,
    });
  });

  it.each([
    ["Admin", false, true],
    ["Admin", true, true],
    ["org_admin", false, true],
    ["Internal User", false, false],
    ["Internal Viewer", true, false],
  ])("with roles off lets %s (view only: %s) add a server: %s", (role, isViewOnly, canAddServer) => {
    expect(mcpPageAccess(role, [], { isViewOnly }).canAddServer).toBe(canAddServer);
  });

  it("keeps the admin viewer's read access and limits creation to the delegated form", () => {
    const viewer = mcpPageAccess("Admin", ["mcp.server.create"], { isViewOnly: true, rolesEnabled: true });
    expect(viewer.canReadServers).toBe(true);
    expect(viewer.canAddServer).toBe(true);
    expect(groupsForNewServer(viewer).has("proxy_admin")).toBe(false);
    expect([viewer.canCreateToolsets, viewer.canUpdateToolsets, viewer.canDeleteToolsets]).toEqual([
      false,
      false,
      false,
    ]);
  });

  it("ignores a permission from a newer release", () => {
    expect(mcpPageAccess("Internal User", ["mcp.unheard.of"])).toEqual(NOTHING);
  });
});

describe("editableGroups", () => {
  it.each([
    [["mcp.server.limits.update"], []],
    [["mcp.server.metadata.update"], []],
    [["mcp.server.limits.update", "mcp.server.read"], ["limits"]],
    [["mcp.server.metadata.update", "mcp.server.read"], ["metadata"]],
    [["mcp.server.connection.update"], []],
    [["mcp.server.connection.update", "mcp.server.read"], ["connection"]],
    [["mcp.server.read", "mcp.server.config.read"], []],
  ])("turns %j into %j", (permissions, groups) => {
    expect([...editableGroups(false, permissions, {})]).toEqual(groups);
  });

  it.each([
    ["a machine-to-machine OAuth server", { auth_type: "oauth2", oauth2_flow: "client_credentials" }, false],
    ["a server that signs in with the gateway's AWS identity", { auth_type: "aws_sigv4" }, false],
    ["a server that runs a program on the gateway", { transport: "stdio" }, false],
    ["a remote server with a bearer token", { transport: "http", auth_type: "bearer_token" }, true],
    ["an interactive OAuth server", { transport: "sse", auth_type: "oauth2", oauth2_flow: "authorization_code" }, true],
  ])("answers for %s whether a role may edit its connection settings", (_, server, expected) => {
    const every = [
      ...["mcp.server.limits.update", "mcp.server.metadata.update", "mcp.server.connection.update"],
      ...["mcp.server.read", "mcp.server.config.read"],
    ];
    const groups = editableGroups(false, every, server);
    expect(groups.has("connection")).toBe(expected);
    expect(groups.has("at_creation")).toBe(false);
    expect(groups.has("limits")).toBe(true);
    expect(groups.has("metadata")).toBe(true);
    expect(editableGroups(true, [], server)).toBe(EVERY_GROUP);
  });

  it("keeps some settings for a proxy admin whatever a role holds", () => {
    const every = ["mcp.server.limits.update", "mcp.server.metadata.update", "mcp.server.connection.update"];
    expect(editableGroups(false, every, {}).has("proxy_admin")).toBe(false);
    expect(editableGroups(true, [], {})).toBe(EVERY_GROUP);
  });
});

describe("groupsForNewServer", () => {
  it.each([
    ["a role that adds servers", { isFullAdmin: false, canAddServer: true }, false],
    ["someone who submits one for review", { isFullAdmin: false, canAddServer: false }, true],
    ["a proxy admin", { isFullAdmin: true, canAddServer: true }, true],
  ])("answers for %s whether the proxy admin settings are open", (_, access, expected) => {
    const groups = groupsForNewServer(access);
    expect(groups.has("proxy_admin")).toBe(expected);
    expect(groups.has("connection")).toBe(true);
  });
});

describe("canChooseAuthType", () => {
  const refused = ["oauth2_token_exchange", "oauth2_id_jag", "aws_sigv4", "true_passthrough", "oauth_delegate"];

  it.each(refused)("keeps %s for a proxy admin", (authType) => {
    expect(canChooseAuthType(authType, EVERY_GROUP)).toBe(true);
    expect(canChooseAuthType(authType, new Set(["connection"]))).toBe(false);
  });

  it("leaves the other sign-in types to a role", () => {
    expect(canChooseAuthType("bearer_token", new Set(["connection"]))).toBe(true);
  });
});

describe("canDecideSubmission", () => {
  const reviewer = { isFullAdmin: false, canDecideSubmissions: true };
  const pending = { approval_status: "pending_review", submitted_by: "ann" } as const;

  it.each([
    ["someone else's pending server", pending, true],
    ["their own", { ...pending, submitted_by: "bob" }, false],
    ["one with no known submitter", { ...pending, submitted_by: null }, false],
    ["an active one", { ...pending, approval_status: "active" as const }, false],
    ["a rejected one", { ...pending, approval_status: "rejected" as const }, false],
  ])("answers a reviewer about %s", (_, server, expected) => {
    expect(canDecideSubmission(server, reviewer, "bob")).toBe(expected);
  });

  it("offers a reviewer no decision before their own user id is known", () => {
    expect(canDecideSubmission(pending, reviewer, null)).toBe(false);
    expect(canDecideSubmission(pending, { isFullAdmin: true, canDecideSubmissions: true }, null)).toBe(true);
  });

  it("leaves a proxy admin every decision and a reader none", () => {
    const own = { approval_status: "active", submitted_by: "bob" } as const;
    expect(canDecideSubmission(own, { isFullAdmin: true, canDecideSubmissions: true }, "bob")).toBe(true);
    expect(canDecideSubmission(pending, { isFullAdmin: false, canDecideSubmissions: false }, "bob")).toBe(false);
  });
});

describe("the group of a setting", () => {
  it.each([
    ["rpm", "limits"],
    ["description", "metadata"],
    ["url", "at_creation"],
    ["credentials.client_id", "at_creation"],
    ["allow_all_keys", "proxy_admin"],
    ["mcp_access_groups", "proxy_admin"],
    ["extra_headers", "proxy_admin"],
    ["oauth_passthrough", "proxy_admin"],
    ["delegate_auth_to_upstream", "proxy_admin"],
    ["tool_name_to_display_name", "proxy_admin"],
    ["command", "proxy_admin"],
    ["needs_oauth_client", "proxy_admin"],
    ["a_field_from_a_newer_release", "proxy_admin"],
    ["disallowed_tools", "proxy_admin"],
    ["oauth_identity_binding", "proxy_admin"],
  ])("puts %s in %s", (field, group) => {
    expect(groupOfField(field)).toBe(group);
  });

  it.each([
    ["logo_url", "metadata"],
    ["tool_allowlist_enforced", "connection"],
    ["mcp_server_cost_info", "proxy_admin"],
    ["display_name", "proxy_admin"],
    ["a_key_from_a_newer_release", "proxy_admin"],
  ])("puts %s inside mcp_info in %s", (key, group) => {
    expect(groupOfInfo(key)).toBe(group);
  });
});

// As `GET /v1/mcp/server` sends them to a role: the list fills the token exchange defaults on every server.
describe("a server as the list returns it", () => {
  const defaults = {
    token_exchange_endpoint: null,
    token_exchange_profile: "rfc8693",
    subject_token_type: "urn:ietf:params:oauth:token-type:access_token",
  };
  const every = [
    ...["mcp.server.limits.update", "mcp.server.metadata.update", "mcp.server.connection.update"],
    ...["mcp.server.read", "mcp.server.config.read", "mcp.server.delete"],
  ];

  it.each([
    ["a plain server", { auth_type: "bearer_token" }, true],
    ["a server built from an OpenAPI spec", { spec_path: "https://example.com/openapi.json" }, false],
    ["a server the gateway signs in to", { auth_type: "oauth2", oauth2_flow: "client_credentials" }, false],
  ])("answers for %s what a role may do", (_, settings, expected) => {
    const server = { ...defaults, transport: "http", ...settings };

    expect(canDeleteServer(server, every)).toBe(expected);
    expect(editableGroups(false, every, server).has("connection")).toBe(expected);
    expect(roleMayApprove(server)).toBe(expected);
  });
});
