import type { DiscoverableMCPServer, MCPServer } from "@/components/mcp_tools/types";
import type { VendorClientValues } from "./schema";

/** The app belongs to one tenant, and Entra refuses it on the shared endpoint that discovery finds. */
const microsoftEndpoints = (tenantId: string) => {
  const base = `https://login.microsoftonline.com/${encodeURIComponent(tenantId.trim())}/oauth2/v2.0`;
  return { authorization_url: `${base}/authorize`, token_url: `${base}/token` };
};

/** Once a server has endpoints, LiteLLM stops reading the vendor's scopes, so the same save stores the ones it needs. */
const microsoftScopes = (server: MCPServer, preset: DiscoverableMCPServer | undefined) => {
  const saved = server.credentials?.scopes;
  const scopes: string[] | undefined = Array.isArray(saved) ? saved : preset?.oauth_client?.scopes;
  return scopes && { scopes: [...new Set([...scopes, "offline_access"])] };
};

export const toVendorClientUpdate = (
  { tenantId, clientId, clientSecret }: VendorClientValues,
  needsTenant: boolean,
  server: MCPServer,
  preset: DiscoverableMCPServer | undefined,
) => ({
  server_id: server.server_id,
  credentials: {
    client_id: clientId.trim(),
    client_secret: clientSecret.trim(),
    ...(needsTenant && microsoftScopes(server, preset)),
  },
  ...(needsTenant && microsoftEndpoints(tenantId)),
});
