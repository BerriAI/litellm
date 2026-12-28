import { describe, expect, it } from "vitest";
import { MASKED_SECRET, maskFreeTeamPatch, mergePatch, sendsMaskedSecret } from "./teamSavePatch";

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

describe("maskFreeTeamPatch", () => {
  it("should leave the masked settings out of an unrelated save", () => {
    const patch = maskFreeTeamPatch(stored, {
      team_id: "t",
      max_budget: 42,
      metadata: { ...structuredClone(stored), owner: "infra" },
    });
    expect(patch).toEqual({ team_id: "t", max_budget: 42, metadata: { owner: "infra" } });
  });

  it("should drop metadata when nothing in it changed", () => {
    expect(maskFreeTeamPatch(stored, { team_id: "t", max_budget: 42, metadata: structuredClone(stored) })).toEqual({
      team_id: "t",
      max_budget: 42,
    });
  });

  it("should send a region change without the masks next to it", () => {
    const metadata = {
      ...stored,
      secret_manager_settings: { ...stored.secret_manager_settings, aws_region_name: "us-west-2" },
    };
    expect(maskFreeTeamPatch(stored, { metadata })).toEqual({
      metadata: { secret_manager_settings: { aws_region_name: "us-west-2" } },
    });
  });

  it("should remove settings the admin cleared", () => {
    expect(maskFreeTeamPatch(stored, { metadata: { owner: "platform" } })).toEqual({
      metadata: { secret_manager_settings: null },
    });
  });

  it.each([
    ["no stored metadata", null],
    ["no secret manager settings", { owner: "platform" }],
    ["settings without a masked value", { secret_manager_settings: { aws_region_name: "us-east-1" } }],
  ])("should return null for a team with %s", (_name, metadata) => {
    expect(maskFreeTeamPatch(metadata, { metadata: { owner: "infra" } })).toBeNull();
  });

  it("should return null when the save sends no metadata", () => {
    expect(maskFreeTeamPatch(stored, { max_budget: 42 })).toBeNull();
  });
});

describe("sendsMaskedSecret", () => {
  const profiles = [{ name: "primary", aws_region_name: "us-east-1", aws_secret_access_key: MASKED_SECRET }];
  const team = { secret_manager_settings: { profiles } };
  const patchFor = (profile: Record<string, unknown>) =>
    maskFreeTeamPatch(team, { metadata: { secret_manager_settings: { profiles: [{ ...profiles[0], ...profile }] } } });

  it("should flag a list edit that carries the mask next to it", () => {
    expect(sendsMaskedSecret(patchFor({ aws_region_name: "eu-central-1" }) ?? {})).toBe(true);
  });

  it("should pass a list edit whose credential was entered again", () => {
    expect(sendsMaskedSecret(patchFor({ aws_secret_access_key: "entered-again" }) ?? {})).toBe(false);
  });

  it("should ignore masks outside the secret manager settings", () => {
    expect(sendsMaskedSecret({ metadata: { logging: [{ callback_vars: { key: MASKED_SECRET } }] } })).toBe(false);
  });
});
