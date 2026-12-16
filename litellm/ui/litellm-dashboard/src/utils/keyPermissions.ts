import type { KeyResponse, Team } from "@/components/key_team_helpers/key_list";
import { isProxyAdminRole, isUserTeamAdminForSingleTeam } from "@/utils/roles";

export const canModifyKey = (
  key: Pick<KeyResponse, "user_id" | "team_id">,
  teams: readonly Pick<Team, "team_id" | "members_with_roles">[] | null | undefined,
  userId: string | null,
  userRole: string | null,
): boolean => {
  const canModifyOwnKey = userId === key.user_id && userRole !== "Internal Viewer";
  return (
    isProxyAdminRole(userRole ?? "") ||
    isUserTeamAdminForSingleTeam(
      teams?.find((team) => team.team_id === key.team_id)?.members_with_roles ?? null,
      userId ?? "",
    ) ||
    canModifyOwnKey
  );
};

export const canEditKeySettings = (
  key: Pick<KeyResponse, "user_id" | "team_id">,
  teams: readonly Pick<Team, "team_id" | "members_with_roles" | "team_member_permissions">[] | null | undefined,
  userId: string | null,
  userRole: string | null,
): boolean => {
  if (canModifyKey(key, teams, userId, userRole)) return true;
  if (!userId || key.user_id || userRole === "Internal Viewer") return false;
  const keyTeam = teams?.find((team) => team.team_id === key.team_id);
  return (
    (keyTeam?.team_member_permissions?.includes("/key/update") ?? false) &&
    (keyTeam?.members_with_roles ?? []).some((member) => member.user_id === userId)
  );
};
