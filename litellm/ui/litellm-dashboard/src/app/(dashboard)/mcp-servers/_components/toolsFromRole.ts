import type { listMCPTools } from "@/components/networking";
import { backgroundFetchClient } from "@/lib/http/api";
import { ApiError } from "@/lib/http/client";

interface ManagedServer {
  readonly serverId: string;
  readonly includeDisabled?: boolean;
  readonly managesServers: boolean;
  readonly headers?: Record<string, string>;
}

const FORBIDDEN = 403;

export const orToolsFromRole = async (
  granted: Awaited<ReturnType<typeof listMCPTools>>,
  { serverId, includeDisabled = false, managesServers, headers }: ManagedServer,
) => {
  // A grant lists only the enabled tools, so a role's settings page asks for the rest.
  if (!managesServers || (granted.status !== FORBIDDEN && !includeDisabled)) return granted;
  try {
    const { data } = await backgroundFetchClient.GET("/v1/mcp/server/{server_id}/tools", {
      params: { path: { server_id: serverId }, query: { include_disabled_tools: includeDisabled } },
      headers,
    });
    return { tools: data?.tools ?? [], error: null, message: null };
  } catch (error) {
    const status = error instanceof ApiError ? error.status : undefined;
    return { tools: [], error: "unexpected_error", message: error instanceof Error ? error.message : "", status };
  }
};
