import type { BudgetScope, InheritedBudgetGate } from "@/components/shared/InheritedBudgetHint";

export const NEAR_LIMIT_THRESHOLD_PERCENT = 85;

export interface AppliedBudget {
  scope: BudgetScope;
  name: string;
  maxBudget: number;
  spend: number | null;
  budgetDuration: string | null;
  budgetResetAt?: string | null;
}

interface KeyBudgetSource {
  max_budget: number | null;
  spend: number;
  budget_duration?: string | null;
  budget_reset_at?: string | null;
}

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
          ...(key.budget_reset_at ? { budgetResetAt: key.budget_reset_at } : {}),
        },
      ]
    : []),
  ...inherited.map((gate) => ({
    scope: gate.scope,
    name: gate.alias,
    maxBudget: gate.maxBudget,
    spend: gate.spend ?? null,
    budgetDuration: gate.budgetDuration,
    ...(gate.budgetResetAt ? { budgetResetAt: gate.budgetResetAt } : {}),
  })),
];

export const budgetUsagePercent = (budget: AppliedBudget): number | null =>
  budget.spend == null || budget.maxBudget <= 0 ? null : (budget.spend / budget.maxBudget) * 100;

export const hasParentSpendBelowKeySpend = (keySpend: number, budgets: readonly AppliedBudget[]): boolean =>
  budgets.some((budget) => {
    const isParentScope = budget.scope === "Team" || budget.scope === "Organization";
    return isParentScope && budget.spend != null && budget.spend + 1e-6 < keySpend;
  });

export const closestToLimit = (budgets: readonly AppliedBudget[]): AppliedBudget | null => {
  if (budgets.length < 2) return null;
  const measured = budgets.flatMap((budget) => {
    const usage = budgetUsagePercent(budget);
    return usage === null ? [] : [{ budget, usage }];
  });
  if (measured.length === 0) return null;
  return measured.reduce((closest, next) => (next.usage > closest.usage ? next : closest)).budget;
};
