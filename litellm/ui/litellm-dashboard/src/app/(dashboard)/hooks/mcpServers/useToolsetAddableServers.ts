import { useQuery } from "@tanstack/react-query";
import { backgroundFetchClient } from "@/lib/http/api";
import { createQueryKeys } from "../common/queryKeysFactory";

const toolsetAddableServerKeys = createQueryKeys("mcpToolsetAddableServers");

/**
 * Which of these servers a role may add a tool of to a toolset. Null means no limit: the caller is a
 * proxy admin, or the answer could not be read, and then saving still refuses what the role may not add.
 */
export const useToolsetAddableServers = (
  limited: boolean,
  serverIds: readonly string[],
): ReadonlySet<string> | null => {
  const asked = {
    queryKey: [...toolsetAddableServerKeys.lists(), serverIds] as const,
    queryFn: async (): Promise<readonly string[]> => {
      const { data: addable } = await backgroundFetchClient.POST("/v1/mcp/toolset/addable_servers", {
        body: { server_ids: [...serverIds] },
      });
      return addable?.server_ids ?? [];
    },
    enabled: limited && serverIds.length > 0,
    select: (ids: readonly string[]) => new Set(ids),
  };
  const { data, isError } = useQuery(asked);
  if (!limited || isError) return null;
  return data ?? new Set<string>();
};
