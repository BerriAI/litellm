import type { BudgetScope, InheritedBudgetGate } from "@/components/shared/InheritedBudgetHint";

export interface AppliedBudget {
  scope: BudgetScope;
  name: string;
  maxBudget: number;
  spend: number | null;
  budgetDuration: string | null;
  resetAt?: string | null;
  window?: true;
}

interface KeyBudgetWindowsSource {
  budget_limits?: readonly { budget_duration: string; max_budget: number; reset_at?: string | null }[] | null;
  budget_limits_usage?: Readonly<Record<string, { current_spend: number }>> | null;
}

interface KeyBudgetSource extends KeyBudgetWindowsSource {
  max_budget: number | null;
  spend: number;
  budget_duration?: string | null;
}

export const keyBudgetWindows = (key: KeyBudgetWindowsSource, keyName: string): readonly AppliedBudget[] =>
  (key.budget_limits ?? []).map((window) => ({
    scope: "Key" as const,
    name: keyName,
    maxBudget: window.max_budget,
    spend: key.budget_limits_usage?.[window.budget_duration]?.current_spend ?? null,
    budgetDuration: window.budget_duration,
    resetAt: window.reset_at ?? null,
    window: true as const,
  }));

export const hasOwnKeyBudget = (key: KeyBudgetWindowsSource & { max_budget?: number | null }): boolean =>
  key.max_budget != null || (key.budget_limits?.length ?? 0) > 0;

export const appliedBudgets = (
  key: KeyBudgetSource,
  keyName: string,
  inherited: readonly InheritedBudgetGate[],
): readonly AppliedBudget[] => [
  ...(key.max_budget != null
    ? [
        {
          scope: "Key" as const,
          name: keyName,
          maxBudget: key.max_budget,
          spend: key.spend,
          budgetDuration: key.budget_duration ?? null,
        },
      ]
    : []),
  ...keyBudgetWindows(key, keyName),
  ...inherited.map((gate) => ({
    scope: gate.scope,
    name: gate.alias,
    maxBudget: gate.maxBudget,
    spend: gate.spend ?? null,
    budgetDuration: gate.budgetDuration,
  })),
];

export const budgetUsagePercent = (budget: AppliedBudget): number | null =>
  budget.spend == null || budget.maxBudget <= 0 ? null : (budget.spend / budget.maxBudget) * 100;

export const closestToLimit = (budgets: readonly AppliedBudget[]): AppliedBudget | null => {
  if (budgets.length < 2) return null;
  const measured = budgets.flatMap((budget) => {
    const usage = budgetUsagePercent(budget);
    return usage === null ? [] : [{ budget, usage }];
  });
  if (measured.length === 0) return null;
  return measured.reduce((closest, next) => (next.usage > closest.usage ? next : closest)).budget;
};

const outranks = (next: AppliedBudget, current: AppliedBudget): boolean => {
  const nextUsage = budgetUsagePercent(next) ?? -1;
  const currentUsage = budgetUsagePercent(current) ?? -1;
  return nextUsage === currentUsage ? next.maxBudget < current.maxBudget : nextUsage > currentUsage;
};

export const tightestBudgetWindow = (windows: readonly AppliedBudget[]): AppliedBudget | null =>
  windows.reduce<AppliedBudget | null>(
    (tightest, next) => (tightest === null || outranks(next, tightest) ? next : tightest),
    null,
  );

export const nextBudgetWindowReset = (key: KeyBudgetWindowsSource): string | null =>
  tightestBudgetWindow(keyBudgetWindows(key, ""))?.resetAt ?? null;
