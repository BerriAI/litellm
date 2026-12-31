import { describe, expect, it } from "vitest";

import { roleAreas } from "./permissionAreas";

const summary = (permissions: string[]) =>
  roleAreas({ permissions }).map(({ area, items }) => [area, items.map(({ name }) => name)]);

describe("roleAreas", () => {
  it("groups by the start of the name, in the order the screens show", () => {
    expect(
      summary(["guardrail.read", "mcp.audit.read", "mcp.server.config.read", "mcp.logs.read", "mcp.toolset.create"]),
    ).toEqual([
      ["servers", ["mcp.server.config.read"]],
      ["toolsets", ["mcp.toolset.create"]],
      ["history", ["mcp.audit.read", "mcp.logs.read"]],
      ["guardrails", ["guardrail.read"]],
    ]);
  });

  it("puts a name of no listed area under other", () => {
    expect(summary(["skills.read"])).toEqual([["other", ["skills.read"]]]);
  });
});
