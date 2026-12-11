import type { BudgetWindowEntry } from "./BudgetWindowsEditor";

export interface StoredBudgetLimit {
  budget_duration: string;
  max_budget: number;
  reset_at?: string | null;
}

export interface BudgetLimitUsage {
  current_spend: number;
}

export interface BudgetLimitPayloadEntry {
  budget_duration: string;
  max_budget: number;
}

export const budgetLimitsToEntries = (
  stored: readonly StoredBudgetLimit[] | null | undefined,
): BudgetWindowEntry[] =>
  Array.isArray(stored)
    ? stored.map(({ budget_duration, max_budget }) => ({ budget_duration, max_budget }))
    : [];

export const validBudgetLimits = (
  entries: readonly BudgetWindowEntry[],
): BudgetLimitPayloadEntry[] =>
  entries
    .filter(
      (w): w is BudgetWindowEntry & { max_budget: number } =>
        Boolean(w.budget_duration) && w.max_budget !== null && w.max_budget !== undefined && Number.isFinite(w.max_budget),
    )
    .map(({ budget_duration, max_budget }) => ({ budget_duration, max_budget }));

const windowSignature = (
  windows: readonly { budget_duration: string; max_budget: number | null | undefined }[] | null | undefined,
): string =>
  (Array.isArray(windows) ? windows : [])
    .filter(
      (w) =>
        Boolean(w.budget_duration) && w.max_budget !== null && w.max_budget !== undefined && Number.isFinite(w.max_budget),
    )
    .map((w) => `${w.budget_duration}:${Number(w.max_budget)}`)
    .sort()
    .join("|");

export const budgetLimitsCreate = (
  edited: readonly BudgetWindowEntry[],
): BudgetLimitPayloadEntry[] | undefined => {
  const valid = validBudgetLimits(edited);
  return valid.length > 0 ? valid : undefined;
};

export const budgetLimitsUpdate = (
  edited: readonly BudgetWindowEntry[],
  stored: readonly StoredBudgetLimit[] | null | undefined,
): BudgetLimitPayloadEntry[] | undefined => {
  const valid = validBudgetLimits(edited);
  if (windowSignature(stored) === windowSignature(valid)) {
    return undefined;
  }
  if (valid.length > 0) {
    return valid;
  }
  if (edited.length === 0) {
    return [];
  }
  return undefined;
};
