import { describe, expect, it } from "vitest";

import { Team } from "@/components/networking";
import {
  autoRouterCreationScope,
  canCreateModels,
  canEditAutoRouter,
  canModifyModel,
  canSetModelAccessGroups,
  modelCreationScope,
  modelInfoToWrite,
  withoutAccessGroups,
} from "./modelPermissions";

const teamWhere = (userId: string, role: string, teamId = "team-1"): Team[] =>
  [{ team_id: teamId, members_with_roles: [{ user_id: userId, user_email: "t@test.com", role }] }] as unknown as Team[];

const PROXY_ADMIN = { userRole: "Admin", userID: "u-admin", isViewOnly: false };
const TEAM_ADMIN = { userRole: "Internal User", userID: "u-team-admin", isViewOnly: false };
const MEMBER = { userRole: "Internal User", userID: "u-member", isViewOnly: false };
// proxy_admin_viewer sessions: effectiveSessionRole masquerades the role as "Admin".
const VIEW_ONLY_ADMIN = { userRole: "Admin", userID: "u-viewer", isViewOnly: true };

const noLimits = { disabledForInternalUsers: false };

describe("autoRouterCreationScope", () => {
  it("lets the global creation prohibition override the member grant without revoking edit access", () => {
    const teams = teamWhere("u-member", "user").map((team) => ({
      ...team,
      team_member_permissions: ["/auto_router/manage"],
    }));
    expect(autoRouterCreationScope(MEMBER, { teams, disabledForInternalUsers: true })).toBe("forbidden");
    expect(autoRouterCreationScope(MEMBER, { teams, disabledForInternalUsers: false })).toBe("team-required");
    expect(autoRouterCreationScope(PROXY_ADMIN, { teams, disabledForInternalUsers: true })).toBe("unscoped-ok");
    const origin = {
      teamId: "team-1",
      isDbModel: true,
      createdBy: "u-member",
      model: "auto_router/complexity_router",
    };
    expect(canEditAutoRouter(MEMBER, teams, origin)).toBe(true);
  });
});

describe("modelCreationScope", () => {
  it("lets a proxy admin create without naming a team", () => {
    expect(modelCreationScope(PROXY_ADMIN, { teams: null, ...noLimits })).toBe("unscoped-ok");
  });

  // Live-verified: POST /model/new from a team admin 403s without model_info.team_id and
  // returns 200 with it, so the form must make the team mandatory rather than optional.
  it("requires a team admin to name a team", () => {
    expect(modelCreationScope(TEAM_ADMIN, { teams: teamWhere("u-team-admin", "admin"), ...noLimits })).toBe(
      "team-required",
    );
  });

  it("forbids a plain team member", () => {
    expect(modelCreationScope(MEMBER, { teams: teamWhere("u-member", "user"), ...noLimits })).toBe("forbidden");
  });

  // The admin setting is scoped to internal users and must never lock out a proxy admin.
  it("honours the internal-user kill switch without touching proxy admins", () => {
    const limits = { teams: teamWhere("u-team-admin", "admin"), disabledForInternalUsers: true };
    expect(modelCreationScope(TEAM_ADMIN, limits)).toBe("forbidden");
    expect(modelCreationScope(PROXY_ADMIN, limits)).toBe("unscoped-ok");
  });

  // org_admin and Admin Viewer are in all_admin_roles but are not PROXY_ADMIN to the API, so
  // an unscoped create from them 403s. Treating them as admins here is what let a form submit
  // a payload the backend always rejected.
  it("does not treat an org admin as able to create unscoped", () => {
    const orgAdmin = { userRole: "org_admin", userID: "u-org", isViewOnly: false };
    expect(modelCreationScope(orgAdmin, { teams: teamWhere("u-org", "admin"), ...noLimits })).toBe("team-required");
  });

  // Server-side, POST /model/new 403s the viewer roles, so the "Admin" the masquerade
  // reports must not read as a proxy admin here.
  it("forbids a view-only admin session despite the masqueraded Admin role", () => {
    expect(modelCreationScope(VIEW_ONLY_ADMIN, { teams: [], ...noLimits })).toBe("forbidden");
    expect(canCreateModels(VIEW_ONLY_ADMIN, { teams: [], ...noLimits })).toBe(false);
  });

  // _check_proxy_admin_viewer_access (route_checks.py) 403s /model/new on the session role
  // alone, before the team-scoped carve-out in ModelManagementAuthChecks can run.
  it("forbids a view-only admin even when they admin a team", () => {
    expect(modelCreationScope(VIEW_ONLY_ADMIN, { teams: teamWhere("u-viewer", "admin"), ...noLimits })).toBe(
      "forbidden",
    );
  });
});

describe("canModifyModel", () => {
  const teamRow = { teamId: "team-1", isDbModel: true };

  // config.yaml rows: PATCH /model/{id}/update 404s and POST /model/delete 400s for everyone.
  it("refuses a config-defined row even to a proxy admin", () => {
    expect(canModifyModel(PROXY_ADMIN, null, { teamId: "team-1", isDbModel: false })).toBe(false);
  });

  it("lets a proxy admin act on any DB row", () => {
    expect(canModifyModel(PROXY_ADMIN, null, teamRow)).toBe(true);
  });

  // The regression this whole owner exists for. Live-verified: a model created by the proxy
  // admin (created_by=default_user_id) was PATCHed and DELETEd 200 by a team admin who did
  // not create it. Authorizing on created_by hid controls the API accepts.
  it("lets a team admin act on their team's row they did not create", () => {
    expect(canModifyModel(TEAM_ADMIN, teamWhere("u-team-admin", "admin"), teamRow)).toBe(true);
  });

  it("refuses a plain member of the owning team", () => {
    expect(canModifyModel(MEMBER, teamWhere("u-member", "user"), teamRow)).toBe(false);
  });

  it("refuses a team admin of a different team", () => {
    expect(canModifyModel(TEAM_ADMIN, teamWhere("u-team-admin", "admin", "other-team"), teamRow)).toBe(false);
  });

  // Unscoped rows can only have been created by a proxy admin, and only one can edit them.
  it("refuses a team admin on an unscoped row", () => {
    expect(canModifyModel(TEAM_ADMIN, teamWhere("u-team-admin", "admin"), { teamId: null, isDbModel: true })).toBe(
      false,
    );
  });

  it("does not treat two absent identities as a match", () => {
    expect(canModifyModel({ userRole: "Internal User", userID: null, isViewOnly: false }, null, teamRow)).toBe(false);
  });

  // PATCH /model/{id}/update and POST /model/delete 403 the viewer roles like /model/new does.
  it("refuses a view-only admin session on a DB row", () => {
    expect(canModifyModel(VIEW_ONLY_ADMIN, null, teamRow)).toBe(false);
  });

  // The route RBAC blocks /model/update and /model/delete for the viewer role before the
  // team-scoped carve-out runs, so team-admin membership changes nothing here either.
  it("refuses a view-only user even when they admin the owning team", () => {
    expect(canModifyModel(VIEW_ONLY_ADMIN, teamWhere("u-viewer", "admin"), teamRow)).toBe(false);
  });
});

describe("team member auto routers", () => {
  const team = { ...teamWhere("u-member", "user")[0], team_member_permissions: ["/auto_router/manage"] };
  const ownRouter = {
    teamId: "team-1",
    isDbModel: true,
    createdBy: "u-member",
    model: "auto_router/complexity_router",
  };

  const revokedTeam: Team = { ...team, team_member_permissions: [] };
  const removedMemberTeam: Team = { ...team, members_with_roles: [] };

  it.each([
    ["creator", MEMBER, team, ownRouter, true],
    ["peer", MEMBER, team, { ...ownRouter, createdBy: "peer" }, false],
    ["foreign team", MEMBER, team, { ...ownRouter, teamId: "other-team" }, false],
    ["missing creator", MEMBER, team, { ...ownRouter, createdBy: null }, false],
    ["config deployment", MEMBER, team, { ...ownRouter, isDbModel: false }, false],
    ["ordinary model", MEMBER, team, { ...ownRouter, model: "openai/gpt-5" }, false],
    ["revoked permission", MEMBER, revokedTeam, ownRouter, false],
    ["removed member", MEMBER, removedMemberTeam, ownRouter, false],
    ["blocked team", MEMBER, { ...team, blocked: true }, ownRouter, false],
    ["viewer", { ...MEMBER, isViewOnly: true }, team, ownRouter, false],
  ] as const)("allows own configuration edits only: %s", (...args) => {
    const [, actor, eligibleTeam, origin, expected] = args;
    expect(canEditAutoRouter(actor, [eligibleTeam], origin)).toBe(expected);
  });
});

describe("canSetModelAccessGroups", () => {
  it.each([
    { who: "a proxy admin", actor: PROXY_ADMIN, allowed: true },
    { who: "a team admin", actor: TEAM_ADMIN, allowed: false },
    { who: "a view-only admin session", actor: VIEW_ONLY_ADMIN, allowed: false },
  ])("answers $allowed for $who", ({ actor, allowed }) => {
    expect(canSetModelAccessGroups(actor)).toBe(allowed);
  });
});

describe("withoutAccessGroups", () => {
  it("drops only access_groups", () => {
    expect(withoutAccessGroups({ id: "m", team_id: "team-1", access_groups: ["g"] })).toEqual({
      id: "m",
      team_id: "team-1",
    });
  });
});

describe("modelInfoToWrite", () => {
  const stored = ["a", "b"];

  it.each([
    { who: "a proxy admin adding a group", canSet: true, edited: ["a", "b", "c"], sent: ["a", "b", "c"] },
    { who: "a team admin removing a group", canSet: false, edited: ["a"], sent: ["a"] },
    { who: "a team admin removing every group", canSet: false, edited: [], sent: [] },
    { who: "a team admin leaving groups as loaded", canSet: false, edited: ["a", "b"], sent: undefined },
    { who: "a team admin adding a group", canSet: false, edited: ["a", "b", "c"], sent: undefined },
    { who: "a team admin swapping a group", canSet: false, edited: ["a", "c"], sent: undefined },
  ])("sends $sent for $who", ({ canSet, edited, sent }) => {
    const written = modelInfoToWrite({ id: "m", access_groups: edited }, canSet, stored);
    expect(written.access_groups).toEqual(sent);
    expect(written.id).toBe("m");
  });
});
