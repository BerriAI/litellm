import { describe, expect, it } from "vitest";
import {
  mcpLimitsToRows,
  mcpRateLimitOptions,
  mcpRateLimitRowsSchema,
  mcpRowsToLimits,
  sameMcpLimits,
} from "./mcpRateLimits";

describe("MCP server RPM limits", () => {
  it("round trips stored server names, aliases, and explicit zero without needing server discovery", () => {
    const limits = { "docs-api": 0, "retired-server": 60 };
    expect(mcpRowsToLimits(mcpLimitsToRows(limits))).toEqual(limits);
  });

  it("drops removed servers and serializes removing every row as an empty map", () => {
    const rows = mcpLimitsToRows({ docs: 10, search: 20 });
    expect(mcpRowsToLimits(rows.filter(({ server }) => server !== "docs"))).toEqual({ search: 20 });
    expect(mcpRowsToLimits([])).toEqual({});
  });

  it.each([undefined, null, {}])("loads an unset map %j as no rows", (limits) => {
    expect(mcpLimitsToRows(limits)).toEqual([]);
  });

  it.each([
    { server: null, rpm: 5 },
    { server: "", rpm: 5 },
    { server: "docs", rpm: null },
    { server: "docs", rpm: -1 },
    { server: "docs", rpm: 1.5 },
    { server: "docs", rpm: Number.NaN },
    { server: "docs", rpm: Number.POSITIVE_INFINITY },
    { server: "docs", rpm: Number.MAX_SAFE_INTEGER + 1 },
  ])("rejects incomplete or invalid rows $server $rpm instead of silently omitting them", (row) => {
    expect(mcpRateLimitRowsSchema.safeParse([{ id: "row", ...row }]).success).toBe(false);
    expect(() => mcpRowsToLimits([{ id: "row", ...row }])).toThrow();
  });

  it("rejects duplicate server aliases", () => {
    expect(
      mcpRateLimitRowsSchema.safeParse([
        { id: "one", server: "docs-api", rpm: 10 },
        { id: "two", server: "docs-api", rpm: 20 },
      ]).success,
    ).toBe(false);
  });

  it("uses the enforcement alias rather than the display name or database ID", () => {
    expect(
      mcpRateLimitOptions([
        { server_name: "Documentation", alias: "docs-api" },
        { server_name: "search", alias: null },
        { server_name: "Documentation replica", alias: "docs-api" },
        { server_name: null, alias: null },
      ]),
    ).toEqual([
      { label: "Documentation", value: "docs-api", sublabel: "docs-api" },
      { label: "search", value: "search", sublabel: undefined },
    ]);
  });

  it("does not treat row order as a limit change but detects clear-all", () => {
    expect(sameMcpLimits({ docs: 10, search: 0 }, { search: 0, docs: 10 })).toBe(true);
    expect(sameMcpLimits({}, { search: 0 })).toBe(false);
  });
});
