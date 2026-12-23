import type { components } from "@/lib/http/schema";

export type AppliedBudgetsMigration = components["schemas"]["AppliedBudgetsMigration"];
export type AppliedBudgetsMode = AppliedBudgetsMigration["use_applied_budgets"];

/**
 * The switches the proxy accepts from a state. Turning on is only undone by a rollback, and a rollback has to
 * finish copying budgets back before the next switch.
 */
export const nextModes = (migration: AppliedBudgetsMigration): AppliedBudgetsMode[] => {
  if (migration.use_applied_budgets === "off") {
    return ["on"];
  }
  if (migration.use_applied_budgets === "on") {
    return ["rolled_back"];
  }
  return migration.phase === "done" ? ["on", "off"] : [];
};

export const isMigrating = (migration: AppliedBudgetsMigration): boolean =>
  migration.phase !== "done" || migration.workers_not_caught_up > 0;
