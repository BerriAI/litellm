import type { listMCPTools } from "@/components/networking";
import { backgroundFetchClient } from "@/lib/http/api";
import { ApiError } from "@/lib/http/client";

interface ManagedServer {
  readonly serverId: string;
  readonly managesServers: boolean;
  readonly headers?: Record<string, string>;
  readonly includeDisabled?: boolean;
}

export const toolsFromRole = async ({ serverId, headers, includeDisabled }: Omit<ManagedServer, "managesServers">) => {
  try {
    const { data } = await backgroundFetchClient.GET("/v1/mcp/server/{server_id}/tools", {
      params: { path: { server_id: serverId }, query: { include_disabled_tools: includeDisabled } },
      headers,
    });
    // Seeing a tool this way does not mean the person may call it.
    return { tools: data?.tools ?? [], error: null, message: null, fromRole: true };
  } catch (error) {
    const status = error instanceof ApiError ? error.status : undefined;
    return { tools: [], error: "unexpected_error", message: error instanceof Error ? error.message : "", status };
  }
};

/** A tool list the caller was refused, read again as someone who may see every server. */
export const orToolsFromRole = async (
  granted: Awaited<ReturnType<typeof listMCPTools>>,
  { managesServers, ...server }: ManagedServer,
) => (!managesServers || granted.status !== 403 ? granted : toolsFromRole(server));
