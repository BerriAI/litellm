import { describe, expect, it } from "vitest";

import { groupOfField, groupOfInfo } from "./mcpAccess";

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
