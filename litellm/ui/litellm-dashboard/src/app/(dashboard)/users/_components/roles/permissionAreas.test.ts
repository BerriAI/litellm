import { describe, expect, it } from "vitest";

import { roleAreas } from "./permissionAreas";

const summary = (permissions: string[], unknown_permissions: string[] = []) =>
  roleAreas({ permissions, unknown_permissions }).map(({ area, items }) => [area, items.map(({ name }) => name)]);

describe("roleAreas", () => {
  it("groups by the start of the name, in the order the screens show", () => {
    expect(
      summary(["guardrail.read", "mcp.audit.read", "mcp.server.config.read", "mcp.logs.read", "mcp.toolset.write"]),
    ).toEqual([
      ["servers", ["mcp.server.config.read"]],
      ["toolsets", ["mcp.toolset.write"]],
      ["history", ["mcp.audit.read", "mcp.logs.read"]],
      ["guardrails", ["guardrail.read"]],
    ]);
  });

  it("puts what this version does not know under other", () => {
    expect(summary(["skills.read"], ["mcp.server.from.a.newer.release"])).toEqual([
      ["other", ["skills.read", "mcp.server.from.a.newer.release"]],
    ]);
  });
});
