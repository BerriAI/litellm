import { describe, expect, it } from "vitest";
import { MASKED_SECRET, mergePatch, teamSaveRequest } from "./teamSavePatch";

const stored = {
  owner: "platform",
  secret_manager_settings: {
    aws_access_key_id: MASKED_SECRET,
    aws_secret_access_key: MASKED_SECRET,
    aws_region_name: "us-east-1",
  },
};

describe("mergePatch", () => {
  it("should hold only the keys that changed, null for removed ones", () => {
    expect(mergePatch({ a: 1, b: { c: 1, d: 2 }, e: [1] }, { a: 1, b: { c: 1, d: 3 }, f: "new" })).toEqual({
      b: { d: 3 },
      e: null,
      f: "new",
    });
  });

  it("should send a changed list whole and leave an equal one out", () => {
    expect(mergePatch({ a: [{ x: 1 }], b: [1, 2] }, { a: [{ x: 1 }], b: [2] })).toEqual({ b: [2] });
  });

  it("should treat an undefined value as removed", () => {
    expect(mergePatch({ a: 1 }, { a: undefined, b: undefined })).toEqual({ a: null });
  });

  it("should replace an object with a scalar", () => {
    expect(mergePatch({ a: { b: 1 } }, { a: "text" })).toEqual({ a: "text" });
  });
});

describe("teamSaveRequest", () => {
  it("should leave the masked settings out of an unrelated save", () => {
    const metadata = { ...structuredClone(stored), owner: "infra" };
    expect(teamSaveRequest(stored, { team_id: "t", max_budget: 42, metadata })).toEqual({
      kind: "patch",
      body: { team_id: "t", max_budget: 42, metadata: { owner: "infra" } },
    });
  });

  it("should drop metadata when nothing in it changed", () => {
    expect(teamSaveRequest(stored, { team_id: "t", max_budget: 42, metadata: structuredClone(stored) })).toEqual({
      kind: "patch",
      body: { team_id: "t", max_budget: 42 },
    });
  });

  it("should send a region change without the masks next to it", () => {
    const metadata = {
      ...stored,
      secret_manager_settings: { ...stored.secret_manager_settings, aws_region_name: "us-west-2" },
    };
    expect(teamSaveRequest(stored, { metadata })).toEqual({
      kind: "patch",
      body: { metadata: { secret_manager_settings: { aws_region_name: "us-west-2" } } },
    });
  });

  it("should remove settings the admin cleared", () => {
    expect(teamSaveRequest(stored, { metadata: { owner: "platform" } })).toEqual({
      kind: "patch",
      body: { metadata: { secret_manager_settings: null } },
    });
  });

  it.each([
    ["no stored metadata", null],
    ["no secret manager settings", { owner: "platform" }],
    ["settings without a masked value", { secret_manager_settings: { aws_region_name: "us-east-1" } }],
  ])("should keep the full update for a team with %s", (_name, metadata) => {
    expect(teamSaveRequest(metadata, { metadata: { owner: null } })).toEqual({ kind: "update" });
  });

  it("should keep the full update when the save sends no metadata", () => {
    expect(teamSaveRequest(stored, { max_budget: 42 })).toEqual({ kind: "update" });
  });

  it.each([
    ["at the top level", { owner: null }],
    ["inside a new object", { limits: { daily: null } }],
  ])("should refuse a new null %s, which the patch route would drop", (_name, change) => {
    expect(teamSaveRequest(stored, { metadata: { ...stored, ...change } })).toEqual({
      kind: "refused",
      reason: "null_value",
    });
  });

  it("should allow a null that is already stored or sits in a list", () => {
    const team = { ...stored, note: null };
    expect(teamSaveRequest(team, { metadata: { ...team, tags: [null] } })).toEqual({
      kind: "patch",
      body: { metadata: { tags: [null] } },
    });
  });

  const profile = { name: "primary", aws_region_name: "us-east-1", aws_secret_access_key: MASKED_SECRET };
  const listTeam = { secret_manager_settings: { profiles: [profile] } };
  const saveProfile = (change: Record<string, unknown>) =>
    teamSaveRequest(listTeam, { metadata: { secret_manager_settings: { profiles: [{ ...profile, ...change }] } } });

  it("should refuse a list edit that carries the mask next to it", () => {
    expect(saveProfile({ aws_region_name: "eu-central-1" })).toEqual({ kind: "refused", reason: "masked_secret" });
  });

  it("should send a list edit whose credential was entered again", () => {
    expect(saveProfile({ aws_secret_access_key: "entered-again" }).kind).toBe("patch");
  });

  it("should allow a mask outside the secret manager settings", () => {
    const logging = [{ callback_vars: { key: MASKED_SECRET } }];
    expect(teamSaveRequest(stored, { metadata: { ...stored, logging } })).toEqual({
      kind: "patch",
      body: { metadata: { logging } },
    });
  });
});
