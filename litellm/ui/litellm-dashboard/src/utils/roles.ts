import type { ParseKeys } from "i18next";

import { Member, Organization, Team } from "@/components/networking";
import i18n from "@/i18n/i18n";

const ORG_ADMIN_MEMBERSHIP_ROLE = "org_admin";

const MCP_MANAGEMENT_ROLE_LABELS: Readonly<Record<string, string>> = {
  mcp_admin: "MCP Admin",
  mcp_operator: "MCP Operator",
  mcp_security_reviewer: "MCP Security Reviewer",
  mcp_auditor: "MCP Auditor",
};

export const isMcpManagementRole = (role: unknown): boolean =>
  typeof role === "string" && Object.hasOwn(MCP_MANAGEMENT_ROLE_LABELS, role);

interface OrganizationMembership {
  user_id?: string | null;
  user_role?: string | null;
}

// Define admin roles and permissions
export const old_admin_roles = ["Admin", "Admin Viewer"];
export const v2_admin_role_names = ["proxy_admin", "proxy_admin_viewer", "org_admin"];
export const all_admin_roles = [...old_admin_roles, ...v2_admin_role_names];

export const internalUserRoles = ["Internal User", "Internal Viewer", "internal_user", "internal_user_viewer"];
export const rolesWithWriteAccess = ["Internal User", "Admin", "proxy_admin"];
// Admin-tier read parity: Admin Viewer sees Models + Endpoints, Agents, and
// other pages whose primary purpose is configuration/management read-only.
// Per the Admin Viewer principle: read parity with Proxy Admin, no writes,
// no cost-incurring actions (Playground stays gated by `rolesWithWriteAccess`).
export const rolesAllowedToViewWriteScopedPages = [...rolesWithWriteAccess, "Admin Viewer", "proxy_admin_viewer"];

// Helper function to check if a role is in all_admin_roles
export const isAdminRole = (role: string): boolean => {
  return all_admin_roles.includes(role);
};

const rolesAllowedToListUsers: string[] = [...all_admin_roles, "Org Admin"];

export const canListUsers = (role: string | null): boolean => rolesAllowedToListUsers.includes(role ?? "");

export const isProxyAdminRole = (role: string): boolean => {
  return role === "proxy_admin" || role === "Admin";
};

export const proxyAdminTierRoles = ["Admin", "Admin Viewer", "proxy_admin", "proxy_admin_viewer"];
export const isProxyAdminTierRole = (role: string): boolean => proxyAdminTierRoles.includes(role);

export const isUserTeamAdminForAnyTeam = (teams: Team[] | null, userID: string): boolean => {
  if (teams == null) {
    return false;
  }
  return teams.some((team) => isUserTeamAdminForSingleTeam(team.members_with_roles, userID));
};

export const isUserTeamAdminForSingleTeam = (
  teamMemberWithRoles: readonly Member[] | null,
  userID: string,
): boolean => {
  if (teamMemberWithRoles == null) {
    return false;
  }
  return teamMemberWithRoles.some((member) => member.user_id === userID && member.role === "admin");
};

export const teamsUserCanAssign = (
  teams: Team[] | null,
  userRole: string | null,
  userID: string | null,
): Team[] | null => {
  if (teams == null || isProxyAdminRole(userRole ?? "")) {
    return teams;
  }
  return teams.filter((team) => isUserTeamAdminForSingleTeam(team.members_with_roles, userID ?? ""));
};

export const isOrgAdminForAnyOrg = (
  organizations: Organization[] | null | undefined,
  userID: string | null | undefined,
): boolean => {
  if (organizations == null || !userID) {
    return false;
  }
  return organizations.some((org) => {
    const members: OrganizationMembership[] = org.members ?? [];
    return members.some((member) => member.user_id === userID && member.user_role === ORG_ADMIN_MEMBERSHIP_ROLE);
  });
};

export const formatUserRole = (userRole: string): string => {
  if (!userRole) {
    return "Undefined Role";
  }
  switch (userRole.toLowerCase()) {
    case "app_owner":
      return "App Owner";
    case "demo_app_owner":
      return "App Owner";
    case "proxy_admin":
      return "Admin";
    case "proxy_admin_viewer":
      return "Admin Viewer";
    case "org_admin":
      return "Org Admin";
    case "internal_user":
      return "Internal User";
    case "internal_user_viewer":
    case "internal_viewer": // TODO:remove if deprecated
      return "Internal Viewer";
    case "app_user":
      return "App User";
    default:
      return isMcpManagementRole(userRole) ? MCP_MANAGEMENT_ROLE_LABELS[userRole] : "Unknown Role";
  }
};

const USER_ROLE_LABELS: Record<string, ParseKeys> = {
  "Undefined Role": "utils.roles.undefinedRole",
  "App Owner": "utils.roles.appOwner",
  Admin: "utils.roles.admin",
  "Admin Viewer": "utils.roles.adminViewer",
  "Org Admin": "utils.roles.orgAdmin",
  "Internal User": "utils.roles.internalUser",
  "Internal Viewer": "utils.roles.internalViewer",
  "App User": "utils.roles.appUser",
  "Unknown Role": "utils.roles.unknownRole",
};

export const userRoleDisplayLabel = (formattedRole: string): string =>
  Object.hasOwn(USER_ROLE_LABELS, formattedRole) ? i18n.t(USER_ROLE_LABELS[formattedRole]) : formattedRole;

const AVAILABLE_ROLE_LABELS: Record<string, ParseKeys> = {
  proxy_admin: "utils.roles.admin",
  proxy_admin_viewer: "utils.roles.adminViewer",
  org_admin: "utils.roles.orgAdmin",
  internal_user: "utils.roles.internalUser",
  internal_user_viewer: "utils.roles.internalViewer",
  internal_viewer: "utils.roles.internalViewer",
  app_owner: "utils.roles.appOwner",
  demo_app_owner: "utils.roles.appOwner",
  app_user: "utils.roles.appUser",
};

export const availableRoleDisplayLabel = (role: string, backendLabel?: string): string =>
  Object.hasOwn(AVAILABLE_ROLE_LABELS, role) ? i18n.t(AVAILABLE_ROLE_LABELS[role]) : backendLabel || role;

export const isOrgAdminSessionRole = (userRole?: string | null): boolean =>
  userRole === ORG_ADMIN_MEMBERSHIP_ROLE || userRole === formatUserRole(ORG_ADMIN_MEMBERSHIP_ROLE);

const viewOnlyRawRoles = ["proxy_admin_viewer", "internal_user_viewer", "internal_viewer"];

export const effectiveSessionRole = (rawUserRole?: string): string => {
  if (rawUserRole?.toLowerCase() === "proxy_admin_viewer") {
    return "Admin";
  }
  return formatUserRole(rawUserRole ?? "");
};

export const isViewOnlySessionRole = (rawUserRole?: string): boolean =>
  viewOnlyRawRoles.includes(rawUserRole?.toLowerCase() ?? "");

// Session roles (the value `useAuthorized().userRole` supplies) that /team/list and
// /v2/team/list already answer with a broad list: proxy-wide for admins, org-wide for
// org admins. Sending a user_id for those narrows the response to direct memberships,
// so only the roles the endpoints would otherwise reject carry one.
const sessionRolesWithBroadTeamList: string[] = ["Admin", "Admin Viewer", "Org Admin"];

export const teamListScopeUserId = (userRole: string | null, userId: string | null): string | null =>
  sessionRolesWithBroadTeamList.includes(userRole ?? "") ? null : userId;

// Mirrors the backend's `user_api_key_has_admin_view`, which the daily-activity endpoints gate on:
// proxy admins read every user's spend, and everyone else is forced to their own user_id. Org admin
// is deliberately absent, so this is `all_admin_roles` minus org admin rather than a reuse of it.
// Both spellings are listed because that constant carries both and either may reach a call site.
const rolesWithProxyWideSpendView: string[] = ["Admin", "Admin Viewer", "proxy_admin", "proxy_admin_viewer"];

export const hasProxyWideSpendView = (userRole: string | null): boolean =>
  rolesWithProxyWideSpendView.includes(userRole ?? "");

export const spendScopeUserId = (userRole: string | null, userId: string | null): string | null =>
  hasProxyWideSpendView(userRole) ? null : userId;
