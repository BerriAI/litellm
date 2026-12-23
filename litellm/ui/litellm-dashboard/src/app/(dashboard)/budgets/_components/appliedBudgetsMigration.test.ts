import { describe, expect, it } from "vitest";

import { isMigrating, nextModes, type AppliedBudgetsMigration } from "./appliedBudgetsMigration";

const migration = (
  use_applied_budgets: AppliedBudgetsMigration["use_applied_budgets"],
  phase: AppliedBudgetsMigration["phase"],
): AppliedBudgetsMigration => ({ use_applied_budgets, phase, live_workers: 2, workers_not_caught_up: 0 });

describe("nextModes", () => {
  it.each([
    ["off", "done", ["on"]],
    ["on", "copying_limits", ["rolled_back"]],
    ["on", "moving_spend", ["rolled_back"]],
    ["on", "done", ["rolled_back"]],
    ["rolled_back", "copying_back", []],
    ["rolled_back", "done", ["on", "off"]],
  ] as const)("offers from %s while %s exactly what the proxy accepts", (mode, phase, offered) => {
    expect(nextModes(migration(mode, phase))).toEqual(offered);
  });
});

describe("isMigrating", () => {
  it.each([
    ["moving_spend", 0, true],
    ["done", 2, true],
    ["done", 0, false],
  ] as const)("while %s with %i workers behind is %s", (phase, behind, expected) => {
    expect(isMigrating({ ...migration("on", phase), workers_not_caught_up: behind })).toBe(expected);
  });
});
