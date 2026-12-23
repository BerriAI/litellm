import { useQueries, type QueryObserverResult } from "@tanstack/react-query";
import { createQueryKeys } from "../common/queryKeysFactory";
import { orToolsFromRole } from "@/app/(dashboard)/mcp-servers/_components/toolsFromRole";
import { listMCPTools } from "@/components/networking";
import useAuthorized from "../useAuthorized";

export const mcpServerToolKeys = createQueryKeys("mcpServerTools");

export interface MCPServerToolEntry {
  name: string;
  description: string;
}

export type MCPServerToolsStatus = "idle" | "loading" | "error" | "success";

export interface MCPServerToolsState {
  tools: MCPServerToolEntry[];
  status: MCPServerToolsStatus;
}

type RawTool = string | { name?: string; tool_name?: string; description?: string };

const toEntry = (tool: RawTool): MCPServerToolEntry =>
  typeof tool === "string"
    ? { name: tool, description: "" }
    : { name: tool.name ?? tool.tool_name ?? "", description: tool.description ?? "" };

// listMCPTools never throws: it reports failures as `{ tools: [], error }`.
// Throw here so a broken server surfaces as a query error instead of an empty tool list.
export const fetchServerTools = async (
  accessToken: string,
  serverId: string,
  managesServers = false,
): Promise<MCPServerToolEntry[]> => {
  const result = await orToolsFromRole(await listMCPTools(accessToken, serverId), { serverId, managesServers });
  if (!Array.isArray(result) && result?.error) {
    throw new Error(result.message || result.error);
  }
  const toolList: RawTool[] = Array.isArray(result) ? result : result?.tools ?? [];
  return toolList.map(toEntry).filter((tool) => tool.name !== "");
};

const toStatus = ({
  status,
  fetchStatus,
  data,
}: Pick<QueryObserverResult<MCPServerToolEntry[]>, "status" | "fetchStatus" | "data">): MCPServerToolsStatus => {
  if (status === "error" && data !== undefined && data.length > 0) return "success";
  if (status !== "pending") return status;
  return fetchStatus === "idle" ? "idle" : "loading";
};

export const useMCPServerTools = (
  serverIds: readonly string[],
  enabledServerIds: ReadonlySet<string>,
  managesServers = false,
): ReadonlyMap<string, MCPServerToolsState> => {
  const { accessToken } = useAuthorized();
  return useQueries({
    queries: serverIds.map((serverId) => ({
      queryKey: mcpServerToolKeys.detail(serverId),
      queryFn: () => fetchServerTools(accessToken!, serverId, managesServers),
      enabled: !!accessToken && enabledServerIds.has(serverId),
      staleTime: 5 * 60 * 1000,
      retry: false,
      refetchOnWindowFocus: false,
    })),
    combine: (results) =>
      new Map(
        results.map((result, idx): [string, MCPServerToolsState] => [
          serverIds[idx],
          { tools: result.data ?? [], status: toStatus(result) },
        ]),
      ),
  });
};
