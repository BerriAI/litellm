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

export const budgetLimitsToEntries = (stored: readonly StoredBudgetLimit[] | null | undefined): BudgetWindowEntry[] =>
  Array.isArray(stored) ? stored.map(({ budget_duration, max_budget }) => ({ budget_duration, max_budget })) : [];

const isValidWindow = (w: {
  budget_duration: string;
  max_budget: number | null | undefined;
}): w is { budget_duration: string; max_budget: number } =>
  Boolean(w.budget_duration) && typeof w.max_budget === "number" && Number.isFinite(w.max_budget);

export const hasIncompleteBudgetLimits = (entries: readonly BudgetWindowEntry[]): boolean =>
  entries.some((entry) => !isValidWindow(entry));

export const validBudgetLimits = (entries: readonly BudgetWindowEntry[]): BudgetLimitPayloadEntry[] =>
  entries.filter(isValidWindow).map(({ budget_duration, max_budget }) => ({ budget_duration, max_budget }));

const windowSignature = (
  windows: readonly { budget_duration: string; max_budget: number | null | undefined }[] | null | undefined,
): string =>
  (Array.isArray(windows) ? windows : [])
    .filter(isValidWindow)
    .map((w) => `${w.budget_duration}:${Number(w.max_budget)}`)
    .sort()
    .join("|");

export const budgetLimitsCreate = (edited: readonly BudgetWindowEntry[]): BudgetLimitPayloadEntry[] | undefined => {
  if (hasIncompleteBudgetLimits(edited)) {
    return undefined;
  }
  const valid = validBudgetLimits(edited);
  return valid.length > 0 ? valid : undefined;
};

export const budgetLimitsUpdate = (
  edited: readonly BudgetWindowEntry[],
  stored: readonly StoredBudgetLimit[] | null | undefined,
): BudgetLimitPayloadEntry[] | undefined => {
  if (hasIncompleteBudgetLimits(edited)) {
    return undefined;
  }
  const valid = validBudgetLimits(edited);
  if (windowSignature(stored) === windowSignature(valid)) {
    return undefined;
  }
  return valid;
};
