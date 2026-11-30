import { describe, expect, it } from "vitest";
import { DEFAULT_PROXY_ADMIN_USER_ID } from "@/utils/sentinels";
import type { KeyResponse } from "../key_team_helpers/key_list";
import { resolveKeyOwner, rollupKeysByOwner } from "./ownerRollup";

const makeKey = (overrides: Partial<KeyResponse> = {}): KeyResponse =>
  ({
    token: overrides.token ?? "tok-1",
    token_id: overrides.token_id ?? "id-1",
    key_name: overrides.key_name ?? "sk-...1234",
    key_alias: overrides.key_alias ?? "my-key",
    spend: overrides.spend ?? 0,
    total_spend: overrides.total_spend ?? 0,
    max_budget: overrides.max_budget ?? null,
    user_id: overrides.user_id ?? "",
    user_email: overrides.user_email ?? "",
    user: overrides.user,
    metadata: overrides.metadata ?? {},
    models: overrides.models ?? [],
    blocked: overrides.blocked ?? false,
    expires: overrides.expires ?? "",
    deleted_at: overrides.deleted_at ?? null,
  }) as KeyResponse;

describe("resolveKeyOwner", () => {
  it("resolves user alias, email, and user_id in priority order", () => {
    const withAliasAndEmail = resolveKeyOwner(
      makeKey({
        user_id: "u-1",
        user: { user_id: "u-1", user_alias: "Maria", user_email: "maria@example.com" } as KeyResponse["user"],
      }),
    );
    const expectedMaria = {
      id: "user:u-1",
      kind: "user",
      displayName: "Maria",
      secondaryLabel: "maria@example.com",
      userId: "u-1",
    };
    expect(withAliasAndEmail).toMatchObject(expectedMaria);

    const emailOnly = resolveKeyOwner(
      makeKey({
        user_id: "u-2",
        user: { user_id: "u-2", user_alias: null, user_email: "ken@example.com" } as KeyResponse["user"],
      }),
    );
    const expectedKen = {
      id: "user:u-2",
      kind: "user",
      displayName: "ken@example.com",
      secondaryLabel: null,
    };
    expect(emailOnly).toMatchObject(expectedKen);
  });

  it("labels the default proxy admin sentinel when no alias or email exists", () => {
    const owner = resolveKeyOwner(makeKey({ user_id: DEFAULT_PROXY_ADMIN_USER_ID }));
    const expectedAdmin = {
      id: `user:${DEFAULT_PROXY_ADMIN_USER_ID}`,
      kind: "user",
      displayName: "Default Proxy Admin",
      secondaryLabel: null,
    };
    expect(owner).toMatchObject(expectedAdmin);
  });

  it("groups service account keys by metadata.service_account_id when user_id is empty", () => {
    const owner = resolveKeyOwner(
      makeKey({
        user_id: "",
        metadata: { service_account_id: "svc-planner" },
      }),
    );
    const expectedService = {
      id: "service:svc-planner",
      kind: "service_account",
      displayName: "svc-planner",
      userId: null,
    };
    expect(owner).toMatchObject(expectedService);
  });

  it("falls back to Unassigned when neither user_id nor service_account_id is set", () => {
    const owner = resolveKeyOwner(makeKey({ user_id: "", metadata: {} }));
    const expectedUnassigned = {
      id: "unassigned",
      kind: "unassigned",
      displayName: "Unassigned",
      userId: null,
    };
    expect(owner).toMatchObject(expectedUnassigned);
  });
});

describe("rollupKeysByOwner", () => {
  const sampleKeySpecs: Partial<KeyResponse>[] = [
    {
      token: "t-1",
      key_alias: "maria-laptop",
      user_id: "u-maria",
      user_email: "maria@example.com",
      spend: 88.1,
    },
    {
      token: "t-2",
      key_alias: "claude-code-maria",
      user_id: "u-maria",
      user_email: "maria@example.com",
      spend: 212.4,
    },
    {
      token: "t-3",
      key_alias: "maria-ci",
      user_id: "u-maria",
      user_email: "maria@example.com",
      spend: 41.75,
    },
    {
      token: "t-4",
      key_alias: "planner-prod",
      user_id: "",
      metadata: { service_account_id: "svc-planner" },
      spend: 410.2,
    },
    {
      token: "t-5",
      key_alias: "planner-diagrams",
      user_id: "",
      metadata: { service_account_id: "svc-planner" },
      spend: 96.8,
    },
    {
      token: "t-6",
      key_alias: "ken-notebook",
      user_id: "u-ken",
      user_email: "ken@example.com",
      spend: 23.35,
    },
    {
      token: "t-7",
      key_alias: "claude-code-ken",
      user_id: "u-ken",
      user_email: "ken@example.com",
      spend: 156.9,
    },
  ];
  const sampleKeys: KeyResponse[] = sampleKeySpecs.map((spec) => makeKey(spec));

  it("sums spend, counts keys, sorts owners and child keys by spend descending, and computes spendShare", () => {
    const groups = rollupKeysByOwner(sampleKeys);
    expect(groups.map((g) => g.displayName)).toEqual(["svc-planner", "maria@example.com", "ken@example.com"]);
    expect(groups[0].keyCount).toBe(2);
    expect(groups[0].totalSpend).toBeCloseTo(507.0, 4);
    expect(groups[0].keys.map((k) => k.key_alias)).toEqual(["planner-prod", "planner-diagrams"]);

    expect(groups[1].keyCount).toBe(3);
    expect(groups[1].totalSpend).toBeCloseTo(342.25, 4);
    expect(groups[1].keys.map((k) => k.key_alias)).toEqual(["claude-code-maria", "maria-laptop", "maria-ci"]);

    expect(groups[2].keyCount).toBe(2);
    expect(groups[2].totalSpend).toBeCloseTo(180.25, 4);
    expect(groups[2].keys.map((k) => k.key_alias)).toEqual(["claude-code-ken", "ken-notebook"]);

    const shareSum = groups.reduce((acc, g) => acc + g.spendShare, 0);
    expect(shareSum).toBeCloseTo(1, 6);
    expect(groups[0].spendShare).toBeCloseTo(507 / 1029.5, 4);
  });

  it("keeps all keys of an owner when the search matches the owner name or email", () => {
    const groups = rollupKeysByOwner(sampleKeys, { searchQuery: "maria@example.com" });
    expect(groups).toHaveLength(1);
    expect(groups[0].keyCount).toBe(3);
    expect(groups[0].totalSpend).toBeCloseTo(342.25, 4);
    expect(groups[0].spendShare).toBe(1);
  });

  it("narrows to matching child keys and recalculates spend when search matches key alias", () => {
    const groups = rollupKeysByOwner(sampleKeys, { searchQuery: "claude-code" });
    expect(groups.map((g) => g.displayName)).toEqual(["maria@example.com", "ken@example.com"]);
    expect(groups[0].keyCount).toBe(1);
    expect(groups[0].totalSpend).toBeCloseTo(212.4, 4);
    expect(groups[1].keyCount).toBe(1);
    expect(groups[1].totalSpend).toBeCloseTo(156.9, 4);
  });

  it("supports sorting by owner name ascending and descending", () => {
    const asc = rollupKeysByOwner(sampleKeys, { sort: { field: "owner", desc: false } });
    expect(asc.map((g) => g.displayName)).toEqual(["ken@example.com", "maria@example.com", "svc-planner"]);

    const desc = rollupKeysByOwner(sampleKeys, { sort: { field: "owner", desc: true } });
    expect(desc.map((g) => g.displayName)).toEqual(["svc-planner", "maria@example.com", "ken@example.com"]);
  });

  it("handles zero total spend without NaN spendShare", () => {
    const groups = rollupKeysByOwner([
      makeKey({ token: "a", user_id: "u-1", spend: 0 }),
      makeKey({ token: "b", user_id: "u-2", spend: Number.NaN }),
    ]);
    expect(groups).toHaveLength(2);
    expect(groups.every((g) => g.spendShare === 0 && g.totalSpend === 0)).toBe(true);
  });
});
