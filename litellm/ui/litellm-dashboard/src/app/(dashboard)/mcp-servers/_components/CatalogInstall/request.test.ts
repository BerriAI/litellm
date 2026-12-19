import { describe, expect, it } from "vitest";
import type { DiscoverableMCPServer } from "@/components/mcp_tools/types";
import { catalogInstallRequest, isOneClick, toggled } from "./request";

describe("catalogInstallRequest", () => {
  const names = new Set(["notion", "linear"]);

  it.each([
    ["admins", { access_groups: [], allow_all_keys: false }],
    ["everyone", { access_groups: [], allow_all_keys: true }],
    ["groups", { access_groups: ["support"], allow_all_keys: false }],
  ] as const)("sends only the access chosen for %s", (access, expected) => {
    expect(catalogInstallRequest(names, access, ["support"])).toEqual({ servers: ["notion", "linear"], ...expected });
  });
});

describe("isOneClick", () => {
  const hosted = { transport: "http", url: "https://mcp.example.com/mcp" } as DiscoverableMCPServer;

  it.each([
    [hosted, true],
    [{ ...hosted, self_hosted: true }, false],
    [{ ...hosted, localhost_only: true }, false],
    [{ ...hosted, url: null }, false],
    [{ ...hosted, transport: "stdio" }, false],
  ])("is true only for a vendor-hosted server", (server, expected) => {
    expect(isOneClick(server)).toBe(expected);
  });
});

describe("toggled", () => {
  it("adds and removes names without touching the rest", () => {
    const selected = new Set(["notion"]);
    expect([...toggled(selected, ["notion", "linear"], true)]).toEqual(["notion", "linear"]);
    expect([...toggled(selected, ["linear"], false)]).toEqual(["notion"]);
    expect([...selected]).toEqual(["notion"]);
  });
});
