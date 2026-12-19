import type { DiscoverableMCPServer } from "@/components/mcp_tools/types";

export type CatalogAccess = "admins" | "everyone" | "groups";

export interface CatalogInstallRequest {
  servers: string[];
  access_groups: string[];
  allow_all_keys: boolean;
}

export const isOneClick = (server: DiscoverableMCPServer): boolean =>
  Boolean(server.url) && !server.self_hosted && !server.localhost_only && server.transport === "http";

export const catalogInstallRequest = (
  servers: ReadonlySet<string>,
  access: CatalogAccess,
  groups: string[],
): CatalogInstallRequest => ({
  servers: [...servers],
  access_groups: access === "groups" ? groups : [],
  allow_all_keys: access === "everyone",
});

export const toggled = (selected: ReadonlySet<string>, names: string[], on: boolean): ReadonlySet<string> =>
  on ? new Set([...selected, ...names]) : new Set([...selected].filter((name) => !names.includes(name)));
