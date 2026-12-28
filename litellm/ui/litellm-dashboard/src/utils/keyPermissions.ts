import type { KeyResponse, Team } from "@/components/key_team_helpers/key_list";
import { isKeyExpired } from "@/utils/keyExpiryUtils";
import { isProxyAdminRole, isProxyAdminTierRole, isUserTeamAdminForSingleTeam } from "@/utils/roles";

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

type GrantingTeams =
  | readonly Pick<Team, "team_id" | "members_with_roles" | "team_member_permissions">[]
  | null
  | undefined;

const isGrantedOnOwnerlessTeamKey = (
  route: "/key/update" | "/key/regenerate",
  key: Pick<KeyResponse, "user_id" | "team_id">,
  teams: GrantingTeams,
  userId: string | null,
): boolean => {
  if (!userId || key.user_id) return false;
  const keyTeam = teams?.find((team) => team.team_id === key.team_id);
  return (
    (keyTeam?.team_member_permissions?.includes(route) ?? false) &&
    (keyTeam?.members_with_roles ?? []).some((member) => member.user_id === userId)
  );
};

export const canEditKeySettings = (
  key: Pick<KeyResponse, "user_id" | "team_id">,
  teams: GrantingTeams,
  userId: string | null,
  userRole: string | null,
): boolean =>
  canModifyKey(key, teams, userId, userRole) ||
  (userRole !== "Internal Viewer" && isGrantedOnOwnerlessTeamKey("/key/update", key, teams, userId));

export const canRegenerateKey = (
  key: Pick<KeyResponse, "user_id" | "team_id" | "expires">,
  teams: GrantingTeams,
  userId: string | null,
  userRole: string | null,
): boolean => {
  if (canModifyKey(key, teams, userId, userRole)) return true;
  const isViewer = userRole === "Internal Viewer" || isProxyAdminTierRole(userRole ?? "");
  if (isViewer || isKeyExpired(key.expires)) return false;
  return isGrantedOnOwnerlessTeamKey("/key/regenerate", key, teams, userId);
};
