import { describe, expect, it } from "vitest";
import type { DiscoverableMCPServer } from "@/components/mcp_tools/types";
import { isOneClick, toggled } from "./request";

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
