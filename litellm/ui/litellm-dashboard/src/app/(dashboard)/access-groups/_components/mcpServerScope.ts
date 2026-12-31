import { NO_MCP_SERVERS_SENTINEL } from "@/components/mcp_tools/constants";

export const blocksEveryMcpServer = (storedIds: readonly string[]): boolean =>
  storedIds.includes(NO_MCP_SERVERS_SENTINEL);

export const grantedMcpServerIds = (storedIds: readonly string[]): string[] =>
  storedIds.filter((id) => id !== NO_MCP_SERVERS_SENTINEL);

export const mcpServerIdsToStore = (storedIds: readonly string[], chosenIds: readonly string[]): string[] =>
  chosenIds.length === 0 && blocksEveryMcpServer(storedIds) ? [NO_MCP_SERVERS_SENTINEL] : [...chosenIds];
