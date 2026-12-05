import { describe, expect, it } from "vitest";
import type { KeyResponse } from "../key_team_helpers/key_list";
import { groupKeysByOwner, resolveKeyOwner } from "./ownerRollup";

const makeKey = (overrides: Partial<KeyResponse> = {}): KeyResponse =>
  ({
    token: "tok-1",
    token_id: "tok-1",
    key_name: "sk-...1234",
    key_alias: "key-1",
    spend: 0,
    total_spend: 0,
    max_budget: null,
    user_id: "",
    user_email: "",
    metadata: {},
    ...overrides,
  }) as KeyResponse;

describe("resolveKeyOwner", () => {
  it("prefers user alias, then user email, then user_id for user-owned keys", () => {
    const aliasKey = makeKey({
      user_id: "u-1",
      user: { user_id: "u-1", user_alias: "Maria", user_email: "maria@acme.dev" },
    });
    const expectedMaria = {
      id: "user:u-1",
      ownerType: "user",
      ownerId: "u-1",
      label: "Maria",
      userAlias: "Maria",
      userEmail: "maria@acme.dev",
    };
    expect(resolveKeyOwner(aliasKey)).toEqual(expectedMaria);

    const emailKey = makeKey({
      user_id: "u-2",
      user: { user_id: "u-2", user_alias: null, user_email: "ken@acme.dev" },
    });
    expect(resolveKeyOwner(emailKey).label).toBe("ken@acme.dev");

    expect(resolveKeyOwner(makeKey({ user_id: "u-3" })).label).toBe("u-3");
  });

  it("falls back to metadata.service_account_id when user_id is empty", () => {
    const serviceKey = makeKey({
      user_id: "",
      metadata: { service_account_id: "gaia-service" },
    });
    const expectedService = {
      id: "service_account:gaia-service",
      ownerType: "service_account",
      ownerId: "gaia-service",
      label: "gaia-service",
      userAlias: null,
      userEmail: null,
    };
    expect(resolveKeyOwner(serviceKey)).toEqual(expectedService);
  });

  it("groups keys without user_id or service_account_id as unassigned", () => {
    const expectedUnassigned = {
      id: "unassigned",
      ownerType: "unassigned",
      ownerId: null,
      label: "No owner",
      userAlias: null,
      userEmail: null,
    };
    expect(resolveKeyOwner(makeKey(), "No owner")).toEqual(expectedUnassigned);
  });
});

describe("groupKeysByOwner", () => {
  it("folds multiple keys per owner into one total, computes spend shares, and sorts descending", () => {
    const k1: Partial<KeyResponse> = {
      token: "k1",
      key_alias: "claude-code-maria",
      user_id: "u-maria",
      user: { user_id: "u-maria", user_alias: null, user_email: "maria@acme.dev" },
      spend: 212.4,
      total_spend: 500,
    };
    const k2: Partial<KeyResponse> = {
      token: "k2",
      key_alias: "gaia-planner",
      metadata: { service_account_id: "gaia-service" },
      spend: 410.2,
      total_spend: 900,
    };
    const k3: Partial<KeyResponse> = {
      token: "k3",
      key_alias: "maria-laptop",
      user_id: "u-maria",
      spend: 88.1,
      total_spend: 120,
    };
    const k4: Partial<KeyResponse> = {
      token: "k4",
      key_alias: "gaia-diagrams",
      metadata: { service_account_id: "gaia-service" },
      spend: 96.8,
      total_spend: 200,
    };
    const k5: Partial<KeyResponse> = {
      token: "k5",
      key_alias: "maria-ci",
      user_id: "u-maria",
      spend: 41.75,
      total_spend: 60,
    };

    const groups = groupKeysByOwner([makeKey(k1), makeKey(k2), makeKey(k3), makeKey(k4), makeKey(k5)]);

    expect(groups.map((g) => g.label)).toEqual(["gaia-service", "maria@acme.dev"]);

    expect(groups[0].keyCount).toBe(2);
    expect(groups[0].totalSpend).toBeCloseTo(507.0, 2);
    expect(groups[0].totalLifetimeSpend).toBeCloseTo(1100, 2);
    expect(groups[0].keys.map((k) => k.key_alias)).toEqual(["gaia-planner", "gaia-diagrams"]);

    expect(groups[1].keyCount).toBe(3);
    expect(groups[1].totalSpend).toBeCloseTo(342.25, 2);
    expect(groups[1].totalLifetimeSpend).toBeCloseTo(680, 2);
    expect(groups[1].keys.map((k) => k.key_alias)).toEqual(["claude-code-maria", "maria-laptop", "maria-ci"]);

    expect(groups[0].spendShare + groups[1].spendShare).toBeCloseTo(1, 5);
    expect(groups[0].spendShare).toBeGreaterThan(groups[1].spendShare);
  });

  it("enriches owner label if a later key carries user email or alias", () => {
    const first: Partial<KeyResponse> = { token: "k1", key_alias: "first", user_id: "u-1", spend: 10 };
    const second: Partial<KeyResponse> = {
      token: "k2",
      key_alias: "second",
      user_id: "u-1",
      user: { user_id: "u-1", user_alias: null, user_email: "dev@acme.dev" },
      spend: 20,
    };
    const groups = groupKeysByOwner([makeKey(first), makeKey(second)]);

    expect(groups).toHaveLength(1);
    expect(groups[0].label).toBe("dev@acme.dev");
    expect(groups[0].userEmail).toBe("dev@acme.dev");
  });

  it("handles zero or non-finite spend without producing NaN", () => {
    const nanKey: Partial<KeyResponse> = { token: "k1", key_alias: "a", user_id: "u-1", spend: Number.NaN };
    const negKey: Partial<KeyResponse> = { token: "k2", key_alias: "b", user_id: "u-2", spend: -5 };
    const groups = groupKeysByOwner([makeKey(nanKey), makeKey(negKey)]);

    expect(groups).toHaveLength(2);
    for (const group of groups) {
      expect(group.totalSpend).toBe(0);
      expect(group.spendShare).toBe(0);
    }
  });
});
