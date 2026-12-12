import { describe, expect, it } from "vitest";
import {
  budgetLimitsCreate,
  budgetLimitsToEntries,
  budgetLimitsUpdate,
  hasIncompleteBudgetLimits,
  validBudgetLimits,
} from "./budgetLimitsPayload";

describe("budgetLimitsPayload", () => {
  it("converts stored budget_limits to editor entries, dropping reset_at", () => {
    expect(
      budgetLimitsToEntries([
        { budget_duration: "24h", max_budget: 10, reset_at: "2026-12-12T00:00:00Z" },
        { budget_duration: "30d", max_budget: 200 },
      ]),
    ).toEqual([
      { budget_duration: "24h", max_budget: 10 },
      { budget_duration: "30d", max_budget: 200 },
    ]);
    expect(budgetLimitsToEntries(null)).toEqual([]);
    expect(budgetLimitsToEntries(undefined)).toEqual([]);
  });

  it("keeps zero-cap windows and drops incomplete rows", () => {
    expect(
      validBudgetLimits([
        { budget_duration: "1h", max_budget: 0 },
        { budget_duration: "24h", max_budget: null },
        { budget_duration: "", max_budget: 5 },
      ]),
    ).toEqual([{ budget_duration: "1h", max_budget: 0 }]);
  });

  it("budgetLimitsCreate omits empty or incomplete lists and returns valid windows", () => {
    expect(budgetLimitsCreate([])).toBeUndefined();
    expect(budgetLimitsCreate([{ budget_duration: "24h", max_budget: null }])).toBeUndefined();
    expect(
      budgetLimitsCreate([
        { budget_duration: "24h", max_budget: 25 },
        { budget_duration: "30d", max_budget: null },
      ]),
    ).toBeUndefined();
    expect(budgetLimitsCreate([{ budget_duration: "24h", max_budget: 25 }])).toEqual([
      { budget_duration: "24h", max_budget: 25 },
    ]);
  });

  it("budgetLimitsUpdate omits when unchanged, ignoring reset_at and order", () => {
    const stored = [
      { budget_duration: "30d", max_budget: 100, reset_at: "2026-12-31T00:00:00Z" },
      { budget_duration: "24h", max_budget: 10, reset_at: "2026-12-12T00:00:00Z" },
    ];
    expect(
      budgetLimitsUpdate(
        [
          { budget_duration: "24h", max_budget: 10 },
          { budget_duration: "30d", max_budget: 100 },
        ],
        stored,
      ),
    ).toBeUndefined();
    expect(budgetLimitsUpdate([], null)).toBeUndefined();
  });

  it("budgetLimitsUpdate sends [] when the last stored window is removed", () => {
    expect(budgetLimitsUpdate([], [{ budget_duration: "30d", max_budget: 100 }])).toEqual([]);
  });

  it("budgetLimitsUpdate sends updated windows when a cap or duration changes", () => {
    expect(
      budgetLimitsUpdate([{ budget_duration: "30d", max_budget: 250 }], [{ budget_duration: "30d", max_budget: 100 }]),
    ).toEqual([{ budget_duration: "30d", max_budget: 250 }]);
  });

  it("budgetLimitsUpdate omits instead of clearing when remaining rows are incomplete", () => {
    expect(
      budgetLimitsUpdate([{ budget_duration: "30d", max_budget: null }], [{ budget_duration: "30d", max_budget: 100 }]),
    ).toBeUndefined();
  });

  it("budgetLimitsUpdate refuses to drop an existing limit when one row has a blank cap alongside complete rows", () => {
    const edited = [
      { budget_duration: "24h", max_budget: null },
      { budget_duration: "30d", max_budget: 100 },
    ];
    const stored = [
      { budget_duration: "24h", max_budget: 25 },
      { budget_duration: "30d", max_budget: 100 },
    ];
    expect(hasIncompleteBudgetLimits(edited)).toBe(true);
    expect(hasIncompleteBudgetLimits(stored)).toBe(false);
    expect(budgetLimitsUpdate(edited, stored)).toBeUndefined();
  });
});
