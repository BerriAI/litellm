import type { MCPToolsetTool } from "@/components/mcp_tools/types";

export interface SearchableTool {
  name: string;
  description: string;
}

export type SelectionState = "all" | "some" | "none";

const toolKey = (tool: MCPToolsetTool): string => `${tool.server_id}\u0000${tool.tool_name}`;

const normalize = (query: string): string => query.trim().toLowerCase();

export const matchesServerName = (query: string, serverNames: readonly string[]): boolean => {
  const q = normalize(query);
  return q !== "" && serverNames.some((name) => name.toLowerCase().includes(q));
};

export const filterServerTools = <T extends SearchableTool>(
  query: string,
  serverNames: readonly string[],
  tools: readonly T[],
): readonly T[] => {
  const q = normalize(query);
  if (!q || matchesServerName(query, serverNames)) {
    return tools;
  }
  return tools.filter((tool) => tool.name.toLowerCase().includes(q) || tool.description.toLowerCase().includes(q));
};

export const selectTools = (
  selected: readonly MCPToolsetTool[],
  tools: readonly MCPToolsetTool[],
): MCPToolsetTool[] => {
  const selectedKeys = new Set(selected.map(toolKey));
  const uniqueTools = [...new Map(tools.map((tool) => [toolKey(tool), tool])).values()];
  return [...selected, ...uniqueTools.filter((tool) => !selectedKeys.has(toolKey(tool)))];
};

export const deselectTools = (
  selected: readonly MCPToolsetTool[],
  tools: readonly MCPToolsetTool[],
): MCPToolsetTool[] => {
  const removed = new Set(tools.map(toolKey));
  return selected.filter((tool) => !removed.has(toolKey(tool)));
};

export const toggleTool = (selected: readonly MCPToolsetTool[], tool: MCPToolsetTool): MCPToolsetTool[] =>
  isToolSelected(selected, tool) ? deselectTools(selected, [tool]) : selectTools(selected, [tool]);

export const isToolSelected = (selected: readonly MCPToolsetTool[], tool: MCPToolsetTool): boolean =>
  selected.some((t) => toolKey(t) === toolKey(tool));

export const selectionState = (
  selected: readonly MCPToolsetTool[],
  tools: readonly MCPToolsetTool[],
): SelectionState => {
  if (tools.length === 0) return "none";
  const selectedKeys = new Set(selected.map(toolKey));
  const count = tools.filter((tool) => selectedKeys.has(toolKey(tool))).length;
  if (count === 0) return "none";
  return count === tools.length ? "all" : "some";
};

const savedToolNames = (savedTools: readonly MCPToolsetTool[], serverId: string): ReadonlySet<string> =>
  new Set(savedTools.filter((tool) => tool.server_id === serverId).map((tool) => tool.tool_name));

export const pickableServers = <T extends { server_id: string }>(
  servers: readonly T[],
  addableServerIds: ReadonlySet<string> | null,
  savedTools: readonly MCPToolsetTool[] = [],
): readonly T[] =>
  addableServerIds === null
    ? servers
    : servers.filter(
        ({ server_id }) => addableServerIds.has(server_id) || savedTools.some((tool) => tool.server_id === server_id),
      );

export const pickableTools = <T extends SearchableTool>(
  serverId: string,
  tools: readonly T[],
  addableServerIds: ReadonlySet<string> | null,
  savedTools: readonly MCPToolsetTool[] = [],
): readonly T[] => {
  if (addableServerIds === null || addableServerIds.has(serverId)) return tools;
  const saved = savedToolNames(savedTools, serverId);
  return tools.filter((tool) => saved.has(tool.name));
};
