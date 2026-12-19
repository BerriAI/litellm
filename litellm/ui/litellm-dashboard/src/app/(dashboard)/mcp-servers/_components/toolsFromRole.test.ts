import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";

import { registerBaseUrlGetter } from "@/lib/http/runtime";

import { orToolsFromRole } from "./toolsFromRole";

const LISTED = { tools: [{ name: "granted" }], error: null, message: null };
const REFUSED = { tools: [], error: "forbidden", message: "not allowed", status: 403 };
const fetchMock = vi.fn<(request: Request) => Promise<Response>>();

describe("orToolsFromRole", () => {
  beforeAll(() => registerBaseUrlGetter(() => "http://gateway.test"));

  beforeEach(() => {
    fetchMock.mockReset().mockResolvedValue(Response.json({ tools: [{ name: "seen_by_role" }] }));
    vi.stubGlobal("fetch", fetchMock);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it.each([
    ["the person was granted the server", LISTED, true],
    ["the refused person has no role", REFUSED, false],
    ["the server failed for another reason", { ...REFUSED, status: 500 }, true],
  ])("keeps the first answer when %s", async (_case, granted, managesServers) => {
    expect(await orToolsFromRole(granted, { serverId: "srv", managesServers })).toBe(granted);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("asks the management route when a role holder was refused", async () => {
    const listed = await orToolsFromRole(REFUSED, { serverId: "srv", includeDisabled: true, managesServers: true });

    expect(listed).toEqual({ tools: [{ name: "seen_by_role" }], error: null, message: null });
    const { pathname, searchParams } = new URL(fetchMock.mock.calls[0][0].url);
    expect(pathname).toBe("/v1/mcp/server/srv/tools");
    expect(searchParams.get("include_disabled_tools")).toBe("true");
  });

  it("shows a role holder the disabled tools of a server they were granted", async () => {
    const options = { serverId: "srv", includeDisabled: true, managesServers: true };
    expect((await orToolsFromRole(LISTED, options)).tools).toEqual([{ name: "seen_by_role" }]);
  });

  it("never passes off the tools a person was granted as everything the server has", async () => {
    fetchMock.mockResolvedValue(Response.json({ detail: { error: "The MCP server is down" } }, { status: 502 }));
    const options = { serverId: "srv", includeDisabled: true, managesServers: true };
    const failed = { tools: [], status: 502, message: "The MCP server is down" };
    expect(await orToolsFromRole(LISTED, options)).toMatchObject(failed);
  });

  it("passes on the headers the server needs from the person", async () => {
    const headers = { "x-mcp-srv-authorization": "Bearer mine" };
    await orToolsFromRole(REFUSED, { serverId: "srv", managesServers: true, headers });
    expect(fetchMock.mock.calls[0][0].headers.get("x-mcp-srv-authorization")).toBe("Bearer mine");
  });

  it("reports why the management route refused", async () => {
    fetchMock.mockResolvedValue(Response.json({ detail: { error: "Missing: mcp.server.read" } }, { status: 403 }));
    expect(await orToolsFromRole(REFUSED, { serverId: "srv", managesServers: true })).toMatchObject({
      tools: [],
      status: 403,
      message: "Missing: mcp.server.read",
    });
  });
});
