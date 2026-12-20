import type { MCPServer } from "@/components/mcp_tools/types";
import { fetchMCPServers, updateMCPServer } from "@/components/networking";

export interface VendorClient {
  client_id: string;
  client_secret: string;
}

export interface VendorEndpoints {
  authorization_url: string;
  token_url: string;
}

/** Once a server has endpoints, LiteLLM stops reading the vendor's scopes, so the same save stores the ones it needs. */
export interface VendorSignIn {
  endpoints: VendorEndpoints;
  scopesFor: (server: MCPServer) => string[] | undefined;
}

const REFRESH_SCOPE = "offline_access";

const signInScopes = (server: MCPServer, signIn: VendorSignIn) => {
  const saved = server.credentials?.scopes;
  const scopes: string[] | undefined = Array.isArray(saved) ? saved : signIn.scopesFor(server);
  return scopes && { scopes: [...new Set([...scopes, REFRESH_SCOPE])] };
};

/** Reads the list again first, so a client someone else saved meanwhile is kept. Returns the servers still without one. */
export const saveVendorClient = async (
  accessToken: string,
  servers: MCPServer[],
  client: VendorClient,
  signIn: VendorSignIn | null = null,
): Promise<MCPServer[]> => {
  const credentials = { client_id: client.client_id.trim(), client_secret: client.client_secret.trim() };
  const requestFor = (server: MCPServer) => ({
    server_id: server.server_id,
    credentials: { ...credentials, ...(signIn && signInScopes(server, signIn)) },
    ...signIn?.endpoints,
  });
  const vendorById = new Map(servers.map((server) => [server.server_id, server.needs_oauth_client]));
  let missing: MCPServer[];
  try {
    const current: MCPServer[] = await fetchMCPServers(accessToken);
    missing = current.filter(
      (server) => server.needs_oauth_client && vendorById.get(server.server_id) === server.needs_oauth_client,
    );
  } catch {
    return servers;
  }
  const outcomes = await Promise.allSettled(missing.map((server) => updateMCPServer(accessToken, requestFor(server))));
  return missing.filter((_, index) => outcomes[index].status === "rejected");
};

export const serversMissingClient = (servers: MCPServer[], vendor: string): MCPServer[] =>
  servers.filter((server) => server.needs_oauth_client === vendor && !server.is_config);
