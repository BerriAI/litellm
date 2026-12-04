import { useAccessGroups } from "@/app/(dashboard)/hooks/accessGroups/useAccessGroups";
import { useMCPServers } from "@/app/(dashboard)/hooks/mcpServers/useMCPServers";
import { useMCPToolsets } from "@/app/(dashboard)/hooks/mcpServers/useMCPToolsets";
import type { MCPServer } from "@/components/mcp_tools/types";
import type { ObjectPermission } from "../object_permission_types";
import { reachableServers, type McpLevel } from "./mcpAuthProfileGrants";

interface McpSelection {
  readonly servers?: readonly string[];
  readonly accessGroups?: readonly string[];
  readonly toolsets?: readonly string[];
}

type ToolPermissions = Readonly<Record<string, readonly string[]>>;

interface LevelInput {
  readonly selection?: McpSelection;
  readonly toolPermissions?: ToolPermissions;
  readonly groupServerIds: readonly string[];
}

const levelOf = ({ selection, toolPermissions, groupServerIds }: LevelInput): McpLevel => ({
  servers: selection?.servers ?? [],
  accessGroups: selection?.accessGroups ?? [],
  toolsets: selection?.toolsets ?? [],
  toolPermissions: toolPermissions ?? {},
  groupServerIds,
});

export interface TeamScope {
  readonly teamId: string | null;
  readonly team:
    | { readonly object_permission?: ObjectPermission | null; readonly access_group_ids?: readonly string[] | null }
    | undefined;
}

type GroupServers = (ids: readonly string[] | null | undefined) => readonly string[];

const teamLevelOf = (team: NonNullable<TeamScope["team"]>, serversOf: GroupServers): McpLevel => {
  const permission = team.object_permission;
  const input = {
    selection: {
      servers: permission?.mcp_servers ?? [],
      accessGroups: permission?.mcp_access_groups ?? [],
      toolsets: permission?.mcp_toolsets ?? [],
    },
    toolPermissions: permission?.mcp_tool_permissions ?? {},
    groupServerIds: serversOf(team.access_group_ids),
  };
  return levelOf(input);
};

/**
 * The servers a picker may offer, as the form currently selects them, including those its unified access groups
 * (`accessGroupIds`) grant. Pass `teamScope` for a key, whose reach the team narrows, and leave it out for a team.
 * Undefined while anything it needs is still loading.
 */
export const useAuthProfileServers = (
  selection: McpSelection | undefined,
  toolPermissions: ToolPermissions | undefined,
  teamScope?: TeamScope,
  accessGroupIds: readonly string[] = [],
): readonly MCPServer[] | undefined => {
  const { data: all } = useMCPServers();
  const { data: toolsets } = useMCPToolsets();
  const { data: accessGroups } = useAccessGroups();
  const teamLoading = teamScope?.teamId != null && teamScope.team === undefined;
  const queriesLoading = all === undefined || toolsets === undefined || accessGroups === undefined;
  if (queriesLoading || teamLoading) return undefined;
  const serversOf: GroupServers = (ids) =>
    accessGroups
      .filter((group) => ids?.includes(group.access_group_id))
      .flatMap((group) => group.access_mcp_server_ids ?? []);
  const ownInput = { selection, toolPermissions, groupServerIds: serversOf(accessGroupIds) };
  const team = teamScope?.team ? teamLevelOf(teamScope.team, serversOf) : undefined;
  const reach = { all, toolsets, own: levelOf(ownInput), team };
  return reachableServers(reach);
};
