import { describe, expect, it } from "vitest";

import { NO_MCP_SERVERS_SENTINEL } from "@/components/mcp_tools/constants";

import { blocksEveryMcpServer, grantedMcpServerIds, mcpServerIdsToStore } from "./mcpServerScope";

describe("access group MCP server scope", () => {
  it("does not count the block-all marker as a granted server", () => {
    expect(grantedMcpServerIds([NO_MCP_SERVERS_SENTINEL])).toStrictEqual([]);
    expect(grantedMcpServerIds([NO_MCP_SERVERS_SENTINEL, "srv-1"])).toStrictEqual(["srv-1"]);
    expect(blocksEveryMcpServer([NO_MCP_SERVERS_SENTINEL])).toBe(true);
    expect(blocksEveryMcpServer(["srv-1"])).toBe(false);
  });

  it("keeps a blocked group blocked when it is saved without a server", () => {
    expect(mcpServerIdsToStore([NO_MCP_SERVERS_SENTINEL], [])).toStrictEqual([NO_MCP_SERVERS_SENTINEL]);
  });

  it("drops the block-all marker once a server is chosen", () => {
    expect(mcpServerIdsToStore([NO_MCP_SERVERS_SENTINEL], ["srv-1"])).toStrictEqual(["srv-1"]);
  });

  it("stores an emptied list as empty for a group that was never blocked", () => {
    expect(mcpServerIdsToStore(["srv-1"], [])).toStrictEqual([]);
  });
});
