import { renderHook } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { MCPServer } from "@/components/mcp_tools/types";
import { useAuthProfileServers } from "./useAuthProfileServers";

const queries = vi.hoisted(() => ({
  servers: { data: undefined as unknown },
  toolsets: { data: undefined as unknown },
  groups: { data: undefined as unknown },
}));

vi.mock("@/app/(dashboard)/hooks/mcpServers/useMCPServers", () => ({ useMCPServers: () => queries.servers }));
vi.mock("@/app/(dashboard)/hooks/mcpServers/useMCPToolsets", () => ({ useMCPToolsets: () => queries.toolsets }));
vi.mock("@/app/(dashboard)/hooks/accessGroups/useAccessGroups", () => ({ useAccessGroups: () => queries.groups }));

const server = (serverId: string): MCPServer => ({ server_id: serverId, server_name: serverId }) as MCPServer;
const ids = (reached: readonly MCPServer[] | undefined) => reached?.map((entry) => entry.server_id);

describe("useAuthProfileServers", () => {
  beforeEach(() => {
    queries.servers = { data: [server("a"), server("b"), server("c")] };
    queries.toolsets = { data: [] };
    queries.groups = { data: [{ access_group_id: "ag-1", access_mcp_server_ids: ["c"] }] };
  });

  it("offers the servers the form selects", () => {
    const { result } = renderHook(() => useAuthProfileServers({ servers: ["a"] }, {}));

    expect(ids(result.current)).toEqual(["a"]);
  });

  it.each([
    ["the servers", { data: undefined }, { data: [] }, { data: [] }],
    ["the toolsets", { data: [server("a")] }, { data: undefined }, { data: [] }],
    ["the access groups", { data: [server("a")] }, { data: [] }, { data: undefined }],
  ])("is undefined while %s load", (_name, servers, toolsets, groups) => {
    queries.servers = servers;
    queries.toolsets = toolsets;
    queries.groups = groups ?? { data: [] };
    const { result } = renderHook(() => useAuthProfileServers({ servers: ["a"] }, {}));

    expect(result.current).toBeUndefined();
  });

  it("narrows a key to its team's servers", () => {
    const team = { object_permission: { mcp_servers: ["a", "b"] } };
    const { result } = renderHook(() => useAuthProfileServers({ servers: ["b", "c"] }, {}, { teamId: "team-1", team }));

    expect(ids(result.current)).toEqual(["b"]);
  });

  it("waits for the team the key belongs to", () => {
    const { result } = renderHook(() =>
      useAuthProfileServers({ servers: ["a"] }, {}, { teamId: "team-1", team: undefined }),
    );

    expect(result.current).toBeUndefined();
  });

  it("does not wait for a team when the key has none", () => {
    const { result } = renderHook(() =>
      useAuthProfileServers({ servers: ["a"] }, {}, { teamId: null, team: undefined }),
    );

    expect(ids(result.current)).toEqual(["a"]);
  });

  it("offers servers the form's unified access groups grant", () => {
    const { result } = renderHook(() => useAuthProfileServers({ servers: ["a"] }, {}, undefined, ["ag-1"]));

    expect(ids(result.current)).toEqual(["a", "c"]);
  });

  it("offers servers only the team's unified access groups grant", () => {
    const team = { access_group_ids: ["ag-1"] };
    const { result } = renderHook(() => useAuthProfileServers(undefined, {}, { teamId: "team-1", team }));

    expect(ids(result.current)).toEqual(["c"]);
  });

  it("offers the servers of the key's unified access groups on top of the team's, whatever the team lists", () => {
    const team = { object_permission: { mcp_servers: ["a"] } };
    const { result } = renderHook(() => useAuthProfileServers(undefined, {}, { teamId: "team-1", team }, ["ag-1"]));

    expect(ids(result.current)).toEqual(["a", "c"]);
  });

  it("offers a key under a team set to no servers only its own unified access groups' servers", () => {
    const team = { object_permission: { mcp_servers: ["no-mcp-servers"] } };
    const { result } = renderHook(() =>
      useAuthProfileServers({ servers: ["a"] }, {}, { teamId: "team-1", team }, ["ag-1"]),
    );

    expect(ids(result.current)).toEqual(["c"]);
  });
});
