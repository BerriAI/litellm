import { z } from "zod";
import { ALL_PROXY_MCP_SERVERS_SENTINEL, NO_MCP_SERVERS_SENTINEL } from "@/components/mcp_tools/constants";
import type { MCPServer, MCPToolset } from "@/components/mcp_tools/types";
import { resolveEffectiveMcpServers } from "./effectiveMcpServers";

const grantsSchema = z.record(z.string(), z.string());

/** Server id to the profile id that server's credential is taken from. */
export type AuthProfileGrants = Readonly<z.infer<typeof grantsSchema>>;

export const DEFAULT_PROFILE_ID = "default";

/** What the API says in place of grants it could not read. Saving over it would hide what was there. */
const UNREADABLE_GRANTS = "unreadable";

export const parseAuthProfileGrants = (value: unknown): AuthProfileGrants | undefined => {
  const parsed = grantsSchema.safeParse(value);
  return parsed.success ? parsed.data : undefined;
};

export const authProfileGrantsUnreadable = (value: unknown): boolean => value === UNREADABLE_GRANTS;

export const sameProfileId = (a: string, b: string): boolean => a.toLowerCase() === b.toLowerCase();

const isPendingServer = (server: MCPServer): boolean => {
  const status: string | null | undefined = server.approval_status;
  return status != null && status !== "active" && status !== "approved";
};

export const grantableProfileIds = (server: MCPServer): readonly string[] =>
  isPendingServer(server) ? [] : (server.additional_auth ?? []).map((profile) => profile.id);

export type GrantChoice =
  | { readonly kind: "inherit" }
  | { readonly kind: "default" }
  | { readonly kind: "profile"; readonly id: string }
  | { readonly kind: "unavailable"; readonly id: string }
  | { readonly kind: "awaiting_review"; readonly id: string };

/**
 * What the grants say for a server. A saved id the server no longer lists is unavailable, never the default; a
 * server still awaiting review cannot be judged, and the proxy takes no grant for it.
 */
export const grantChoiceFor = (grants: AuthProfileGrants, server: MCPServer): GrantChoice => {
  if (!Object.hasOwn(grants, server.server_id)) return { kind: "inherit" };
  const granted = grants[server.server_id];
  if (isPendingServer(server)) return { kind: "awaiting_review", id: granted };
  if (sameProfileId(granted, DEFAULT_PROFILE_ID)) return { kind: "default" };
  const listed = grantableProfileIds(server).find((id) => sameProfileId(id, granted));
  return listed === undefined ? { kind: "unavailable", id: granted } : { kind: "profile", id: listed };
};

/**
 * Servers worth a picker row: those with a profile to pick, and those with any saved grant (including default or
 * a profile that is gone), so the admin can see and clear or resolve it. A server awaiting review gets none.
 */
export const profileServers = (servers: readonly MCPServer[], grants: AuthProfileGrants = {}): readonly MCPServer[] =>
  servers.filter(
    (server) =>
      !isPendingServer(server) &&
      ((server.additional_auth ?? []).length > 0 || grantChoiceFor(grants, server).kind !== "inherit"),
  );

/** Reachable servers whose saved grant names a profile that is gone. A save must wait until the admin resolves them. */
export const unresolvedGrantServers = (
  grants: AuthProfileGrants | undefined,
  reachedServers: readonly MCPServer[] | undefined,
): readonly MCPServer[] =>
  (reachedServers ?? []).filter((server) => grantChoiceFor(grants ?? {}, server).kind === "unavailable");

/** profileId null removes the server's entry, so the caller inherits again. */
export const withServerProfile = (
  grants: AuthProfileGrants,
  server: MCPServer,
  profileId: string | null,
): AuthProfileGrants => {
  const others = Object.fromEntries(Object.entries(grants).filter(([serverId]) => serverId !== server.server_id));
  return profileId === null ? others : { ...others, [server.server_id]: profileId };
};

export interface McpLevel {
  readonly servers: readonly string[];
  readonly accessGroups: readonly string[];
  readonly toolsets: readonly string[];
  readonly toolPermissions: Readonly<Record<string, readonly string[]>>;
  /**
   * Servers that unified access groups give this level: extra grants for the caller's own level, part of the
   * ceiling for a team's.
   */
  readonly groupServerIds: readonly string[];
}

interface Reach {
  readonly all: readonly MCPServer[];
  readonly toolsets: readonly MCPToolset[];
  readonly own: McpLevel;
  readonly team?: McpLevel;
}

const selectedServerIds = (
  level: McpLevel,
  all: readonly MCPServer[],
  toolsets: readonly MCPToolset[],
): readonly string[] => {
  if (level.servers.includes(ALL_PROXY_MCP_SERVERS_SENTINEL)) return all.map((server) => server.server_id);
  const request = {
    allServers: all,
    selectedServers: level.servers,
    selectedAccessGroups: level.accessGroups,
    selectedToolsets: level.toolsets,
    toolsets,
    toolPermissions: level.toolPermissions,
  };
  return resolveEffectiveMcpServers(request).map((entry) => entry.server.server_id);
};

/** A level that lists nothing does not restrict: the other one decides, and two lists meet in their overlap. */
const withinCeiling = (own: readonly string[], team: readonly string[]): readonly string[] => {
  if (team.length === 0) return own;
  return own.length === 0 ? team : own.filter((id) => team.includes(id));
};

/**
 * The servers a caller can reach, as the proxy admits them: its own selection within its team's, then the servers of
 * the caller's unified access groups on top (they are grants, not capped by the team), then servers open to every key.
 * A team set to no servers reaches none, so only the group servers remain.
 */
export const reachableServers = ({ all, toolsets, own, team }: Reach): readonly MCPServer[] => {
  if (own.servers.includes(NO_MCP_SERVERS_SENTINEL)) return [];
  const teamIds = team === undefined ? [] : [...selectedServerIds(team, all, toolsets), ...team.groupServerIds];
  const teamOptedOut = team?.servers.includes(NO_MCP_SERVERS_SENTINEL) === true;
  const within = teamOptedOut ? [] : withinCeiling(selectedServerIds(own, all, toolsets), teamIds);
  const reached = new Set([
    ...within,
    ...own.groupServerIds,
    ...all.filter((server) => server.allow_all_keys).map((server) => server.server_id),
  ]);
  return all.filter((server) => reached.has(server.server_id));
};

interface GrantEntryInput {
  readonly canGrant: boolean;
  /** The picker's current choices; undefined when the form holds none or the stored ones were unreadable. */
  readonly grants: AuthProfileGrants | undefined;
  /** Servers the caller can reach; undefined while they are still loading. */
  readonly reachedServers: readonly MCPServer[] | undefined;
  /** The grants as stored when the form opened. */
  readonly loadedGrants?: AuthProfileGrants;
  /** Every server the page knows. A grant for a server missing from it cannot be judged, so it is kept. */
  readonly registry?: readonly MCPServer[];
  /** The form changed what the caller can reach (MCP selection, access groups or team), so grants may need pruning. */
  readonly reachChanged?: boolean;
}

const sameGrants = (a: AuthProfileGrants, b: AuthProfileGrants): boolean =>
  Object.keys(a).length === Object.keys(b).length &&
  Object.entries(a).every(
    ([serverId, profileId]) => Object.hasOwn(b, serverId) && sameProfileId(profileId, b[serverId]),
  );

/**
 * The `mcp_auth_profiles` key for a save, or nothing when the stored grants should stay as they are.
 * Omitting the key keeps grants; an empty map clears them. A key is sent only when the admin changed a choice or
 * changed what the caller can reach; an unrelated save never rewrites stored grants. Sent grants cover the
 * servers the caller can reach, since the proxy refuses a grant for one it cannot, and refuses one for a server
 * awaiting review or a profile the server no longer lists, so those are never sent.
 */
export const authProfileGrantEntry = ({
  canGrant,
  grants,
  reachedServers,
  loadedGrants,
  registry,
  reachChanged = false,
}: GrantEntryInput): { readonly mcp_auth_profiles?: AuthProfileGrants } => {
  if (!canGrant || reachedServers === undefined || grants === undefined) return {};
  const loaded = loadedGrants ?? {};
  if (!reachChanged && sameGrants(grants, loaded)) return {};
  const reached = new Map(reachedServers.filter((server) => !isPendingServer(server)).map((s) => [s.server_id, s]));
  const known = new Set((registry ?? reachedServers).map((server) => server.server_id));
  const unseen = Object.entries(loaded).filter(([serverId]) => !known.has(serverId));
  const chosen = Object.entries(grants).filter(([serverId]) => {
    const server = reached.get(serverId);
    return server !== undefined && grantChoiceFor(grants, server).kind !== "unavailable";
  });
  const kept = Object.fromEntries([...unseen, ...chosen]);
  return sameGrants(kept, loaded) ? {} : { mcp_auth_profiles: kept };
};

type Permission = Readonly<Record<string, unknown>>;

/**
 * The `object_permission` a save sends once grants are decided. Saves start from the stored permission, which
 * carries the stored `mcp_auth_profiles` (possibly the unreadable marker); only the grant entry may set it.
 */
export const permissionWithGrants = (
  formPermission: Permission | undefined,
  storedPermission: Permission | null | undefined,
  entry: { readonly mcp_auth_profiles?: AuthProfileGrants },
): Permission | undefined => {
  if (entry.mcp_auth_profiles !== undefined) return { ...(formPermission ?? storedPermission), ...entry };
  if (formPermission === undefined) return undefined;
  const { mcp_auth_profiles: _stored, ...withoutGrants } = formPermission;
  return withoutGrants;
};
