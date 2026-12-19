import type { DiscoverableMCPServer } from "@/components/mcp_tools/types";

export interface CatalogInstallRequest {
  servers: string[];
}

export const isOneClick = (server: DiscoverableMCPServer): boolean =>
  Boolean(server.url) && !server.self_hosted && !server.localhost_only && server.transport === "http";

export const toggled = (selected: ReadonlySet<string>, names: string[], on: boolean): ReadonlySet<string> =>
  on ? new Set([...selected, ...names]) : new Set([...selected].filter((name) => !names.includes(name)));
