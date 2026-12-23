import type { listMCPTools } from "@/components/networking";
import { backgroundFetchClient } from "@/lib/http/api";
import { ApiError } from "@/lib/http/client";

interface ManagedServer {
  readonly serverId: string;
  readonly managesServers: boolean;
  readonly headers?: Record<string, string>;
}

/** A tool list the caller was refused, read again as someone who may see every server. */
export const orToolsFromRole = async (
  granted: Awaited<ReturnType<typeof listMCPTools>>,
  { serverId, managesServers, headers }: ManagedServer,
) => {
  if (!managesServers || granted.status !== 403) return granted;
  try {
    const { data } = await backgroundFetchClient.GET("/v1/mcp/server/{server_id}/tools", {
      params: { path: { server_id: serverId } },
      headers,
    });
    return { tools: data?.tools ?? [], error: null, message: null };
  } catch (error) {
    const status = error instanceof ApiError ? error.status : undefined;
    return { tools: [], error: "unexpected_error", message: error instanceof Error ? error.message : "", status };
  }
};
