import { describe, expect, it } from "vitest";
import { canEditKeySettings, canModifyKey, canRegenerateKey } from "./keyPermissions";

const key = { user_id: "owner", team_id: "key-team" };

describe("canModifyKey", () => {
  it.each(["Admin", "proxy_admin"])("allows %s to modify another user's key", (role) => {
    expect(canModifyKey(key, [], "administrator", role)).toBe(true);
  });

  it("allows an internal user to modify their own key but not another user's key", () => {
    expect(canModifyKey(key, [], "owner", "Internal User")).toBe(true);
    expect(canModifyKey(key, [], "another-user", "Internal User")).toBe(false);
  });

  it("denies an internal viewer even when they own the key", () => {
    expect(canModifyKey(key, [], "owner", "Internal Viewer")).toBe(false);
  });

  it.each([
    { teamId: "key-team", memberRole: "admin", allowed: true },
    { teamId: "other-team", memberRole: "admin", allowed: false },
    { teamId: "key-team", memberRole: "user", allowed: false },
  ] as const)(
    "checks the $memberRole membership on $teamId before allowing a team key change",
    ({ teamId, memberRole, allowed }) => {
      const teams = [
        {
          team_id: teamId,
          members_with_roles: [{ user_id: "member", user_email: "member@example.com", role: memberRole }],
        },
      ];
      expect(canModifyKey(key, teams, "member", "Internal User")).toBe(allowed);
    },
  );

  it("does not grant access through missing teams or a missing session", () => {
    expect(canModifyKey(key, undefined, "another-user", "Internal User")).toBe(false);
    expect(canModifyKey(key, null, null, null)).toBe(false);
  });
});

describe("canEditKeySettings", () => {
  const teamKey = { user_id: null, team_id: "key-team" } as unknown as Parameters<typeof canEditKeySettings>[0];
  const teamWith = (permissions: string[] | null | undefined, memberRole = "user", teamId = "key-team") => [
    {
      team_id: teamId,
      team_member_permissions: permissions,
      members_with_roles: [{ user_id: "member", user_email: "member@example.com", role: memberRole }],
    },
  ];

  it("allows a user-role member to edit an ownerless team key when the team grants /key/update", () => {
    const teams = teamWith(["/key/info", "/key/update"]);
    expect(canEditKeySettings(teamKey, teams, "member", "Internal User")).toBe(true);
    expect(canModifyKey(teamKey, teams, "member", "Internal User")).toBe(false);
  });

  it.each([
    { name: "the team grants other routes only", permissions: ["/key/info", "/key/regenerate"] },
    { name: "the team has an empty grant list", permissions: [] },
    { name: "the team has no grant list", permissions: null },
  ])("denies a user-role member when $name", ({ permissions }) => {
    expect(canEditKeySettings(teamKey, teamWith(permissions), "member", "Internal User")).toBe(false);
  });

  it("denies a caller who is not a member of the key's team even when that team grants /key/update", () => {
    expect(canEditKeySettings(teamKey, teamWith(["/key/update"]), "outsider", "Internal User")).toBe(false);
  });

  it("does not apply another team's /key/update grant to this key", () => {
    const teams = teamWith(["/key/update"], "user", "other-team");
    expect(canEditKeySettings(teamKey, teams, "member", "Internal User")).toBe(false);
  });

  it("denies a granted member on a team key that belongs to another member", () => {
    const anotherMembersKey = { user_id: "another-member", team_id: "key-team" };
    expect(canEditKeySettings(anotherMembersKey, teamWith(["/key/update"]), "member", "Internal User")).toBe(false);
  });

  it("denies an internal viewer member even when the team grants /key/update", () => {
    expect(canEditKeySettings(teamKey, teamWith(["/key/update"]), "member", "Internal Viewer")).toBe(false);
  });

  it("does not match a missing session against a member row without a user id", () => {
    const teams = [
      {
        team_id: "key-team",
        team_member_permissions: ["/key/update"],
        members_with_roles: [{ user_id: null, role: "user" }],
      },
    ];
    expect(canEditKeySettings({ ...teamKey, user_id: "" }, teams, null, "Internal User")).toBe(false);
  });

  it("keeps every caller canModifyKey already allows", () => {
    expect(canEditKeySettings({ user_id: "owner", team_id: null }, [], "owner", "Internal User")).toBe(true);
    expect(canEditKeySettings(teamKey, [], "administrator", "proxy_admin")).toBe(true);
    expect(canEditKeySettings(teamKey, teamWith(null, "admin"), "member", "Internal User")).toBe(true);
  });
});

describe("canRegenerateKey", () => {
  type RegenerableKey = Parameters<typeof canRegenerateKey>[0];
  const teamKey = { user_id: null, team_id: "key-team", expires: null } as unknown as RegenerableKey;
  const teamWith = (permissions: string[] | null | undefined, memberRole = "user", teamId = "key-team") => [
    {
      team_id: teamId,
      team_member_permissions: permissions,
      members_with_roles: [{ user_id: "member", user_email: "member@example.com", role: memberRole }],
    },
  ];
  const granted = teamWith(["/key/info", "/key/regenerate"]);

  it("allows only regeneration when the team grants its members /key/regenerate on an ownerless team key", () => {
    expect(canRegenerateKey(teamKey, granted, "member", "Internal User")).toBe(true);
    expect(canModifyKey(teamKey, granted, "member", "Internal User")).toBe(false);
    expect(canEditKeySettings(teamKey, granted, "member", "Internal User")).toBe(false);
  });

  it.each([
    { name: "the team grants other routes only", permissions: ["/key/info", "/key/update"] },
    { name: "the team has an empty grant list", permissions: [] },
    { name: "the team has no grant list", permissions: null },
  ])("denies a user-role member when $name", ({ permissions }) => {
    expect(canRegenerateKey(teamKey, teamWith(permissions), "member", "Internal User")).toBe(false);
  });

  it("denies a granted member on a team key that belongs to another member", () => {
    const anotherMembersKey = { ...teamKey, user_id: "another-member" };
    expect(canRegenerateKey(anotherMembersKey, granted, "member", "Internal User")).toBe(false);
  });

  it("denies a caller outside the key's team, and ignores a grant from another team", () => {
    expect(canRegenerateKey(teamKey, granted, "outsider", "Internal User")).toBe(false);
    const otherTeam = teamWith(["/key/regenerate"], "user", "other-team");
    expect(canRegenerateKey(teamKey, otherTeam, "member", "Internal User")).toBe(false);
  });

  it.each(["Internal Viewer", "Admin Viewer", "proxy_admin_viewer"])("denies a granted member who is an %s", (role) => {
    expect(canRegenerateKey(teamKey, granted, "member", role)).toBe(false);
  });

  it("denies a granted member on an expired key, since they cannot send the new expiration it needs", () => {
    const expired = { ...teamKey, expires: new Date(Date.now() - 60_000).toISOString() };
    const unexpired = { ...teamKey, expires: new Date(Date.now() + 60_000).toISOString() };
    expect(canRegenerateKey(expired, granted, "member", "Internal User")).toBe(false);
    expect(canRegenerateKey(unexpired, granted, "member", "Internal User")).toBe(true);
  });

  it("keeps every caller canModifyKey already allows, on expired keys too", () => {
    const expired = { ...teamKey, expires: "2020-01-01T00:00:00Z" };
    expect(canRegenerateKey({ ...expired, user_id: "owner" }, [], "owner", "Internal User")).toBe(true);
    expect(canRegenerateKey(expired, [], "administrator", "proxy_admin")).toBe(true);
    expect(canRegenerateKey(expired, teamWith(null, "admin"), "member", "Internal User")).toBe(true);
  });
});
