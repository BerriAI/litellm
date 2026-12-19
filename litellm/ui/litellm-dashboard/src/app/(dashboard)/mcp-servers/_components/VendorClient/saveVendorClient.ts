import type { MCPServer } from "@/components/mcp_tools/types";
import { updateMCPServer } from "@/components/networking";

export interface VendorClient {
  client_id: string;
  client_secret: string;
}

export interface VendorEndpoints {
  authorization_url: string;
  token_url: string;
}

export const saveVendorClient = async (
  accessToken: string,
  servers: MCPServer[],
  client: VendorClient,
  endpoints: VendorEndpoints | null = null,
): Promise<MCPServer[]> => {
  const credentials = { client_id: client.client_id.trim(), client_secret: client.client_secret.trim() };
  const outcomes = await Promise.allSettled(
    servers.map((server) => updateMCPServer(accessToken, { server_id: server.server_id, credentials, ...endpoints })),
  );
  return servers.filter((_, index) => outcomes[index].status === "rejected");
};

export const serversMissingClient = (servers: MCPServer[], vendor: string): MCPServer[] =>
  servers.filter((server) => server.needs_oauth_client === vendor && !server.is_config);
