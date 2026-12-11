import { describe, expect, it } from "vitest";

import { budgetPresetUpdate, keyBudgetPreset, mergeUpdatedKey, withBudgetPreset } from "./keyBudgetPreset";

const TIER_TABLE = { max_budget: 10, rpm_limit: 100, tpm_limit: 5000, budget_duration: "7d" };

const makeKey = (overrides: Record<string, unknown> = {}) => ({
  max_budget: null as number | null,
  budget_duration: null as string | null,
  rpm_limit: null as number | null,
  tpm_limit: null as number | null,
  budget_id: "tier-team-a" as string | null,
  litellm_budget_table: TIER_TABLE as Record<string, unknown> | null,
  ...overrides,
});

describe("keyBudgetPreset", () => {
  it("returns the budget id with its limits when the key is attached to a budget", () => {
    const expected = { budgetId: "tier-team-a", maxBudget: 10, rpmLimit: 100, tpmLimit: 5000, budgetDuration: "7d" };
    expect(keyBudgetPreset(makeKey())).toEqual(expected);
  });

  it("returns null when the key has no budget id", () => {
    expect(keyBudgetPreset(makeKey({ budget_id: null }))).toBeNull();
  });

  it("keeps the budget id and leaves limits empty when the budget row was not returned", () => {
    const expected = { budgetId: "tier-team-a", maxBudget: null, rpmLimit: null, tpmLimit: null, budgetDuration: null };
    expect(keyBudgetPreset(makeKey({ litellm_budget_table: null }))).toEqual(expected);
  });
});

describe("withBudgetPreset", () => {
  it("fills unset key limits from the budget", () => {
    const merged = withBudgetPreset(makeKey());
    const expected = { max_budget: 10, budget_duration: "7d", rpm_limit: 100, tpm_limit: 5000 };
    expect(merged).toMatchObject(expected);
  });

  it("prefers a limit set on the key over the budget's", () => {
    const merged = withBudgetPreset(makeKey({ max_budget: 25, rpm_limit: 5, budget_duration: "30d" }));
    const expected = { max_budget: 25, rpm_limit: 5, budget_duration: "30d", tpm_limit: 5000 };
    expect(merged).toMatchObject(expected);
  });

  it("treats an empty budget duration on the key as unset", () => {
    expect(withBudgetPreset(makeKey({ budget_duration: "" })).budget_duration).toBe("7d");
  });

  it("returns the key untouched when it has no budget id", () => {
    const key = makeKey({ budget_id: null });
    expect(withBudgetPreset(key)).toBe(key);
  });
});

describe("budgetPresetUpdate", () => {
  it("returns the selected budget when it differs from the stored one", () => {
    expect(budgetPresetUpdate("tier-team-b", "tier-team-a")).toBe("tier-team-b");
  });

  it("returns the selected budget for a key that had none", () => {
    expect(budgetPresetUpdate("tier-team-a", null)).toBe("tier-team-a");
    expect(budgetPresetUpdate("tier-team-a", undefined)).toBe("tier-team-a");
  });

  it("returns undefined when the selection is unchanged", () => {
    expect(budgetPresetUpdate("tier-team-a", "tier-team-a")).toBeUndefined();
  });

  it("returns undefined when nothing is selected so an existing attachment is never dropped", () => {
    expect(budgetPresetUpdate(null, "tier-team-a")).toBeUndefined();
  });
});

describe("mergeUpdatedKey", () => {
  it("drops the old budget's limits when the update moves the key to another budget", () => {
    const merged = mergeUpdatedKey(makeKey(), { budget_id: "tier-team-b" });
    expect(merged.budget_id).toBe("tier-team-b");
    expect(merged.litellm_budget_table).toEqual({});
  });

  it("keeps the budget's limits when the update leaves the budget alone", () => {
    expect(mergeUpdatedKey(makeKey(), { budget_id: "tier-team-a", rpm_limit: 7 }).litellm_budget_table).toEqual(
      TIER_TABLE,
    );
    expect(mergeUpdatedKey(makeKey(), { rpm_limit: 7 }).litellm_budget_table).toEqual(TIER_TABLE);
  });

  it("applies the other updated fields", () => {
    expect(mergeUpdatedKey(makeKey(), { rpm_limit: 7 }).rpm_limit).toBe(7);
  });
});
