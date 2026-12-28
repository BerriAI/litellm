import type { BudgetScope, InheritedBudgetGate } from "@/components/shared/InheritedBudgetHint";

export interface AppliedBudget {
  scope: BudgetScope;
  name: string;
  maxBudget: number;
  spend: number | null;
  budgetDuration: string | null;
  resetAt?: string | null;
}

export interface KeyBudgetWindowSource {
  budget_duration: string;
  max_budget: number | null | undefined;
  reset_at?: string | null;
  current_spend?: number | null;
}

export interface ResolvedKeyBudgetWindow {
  budgetDuration: string;
  maxBudget: number;
  spend: number | null;
  resetAt: string | null;
}

type KeyBudgetWindowUsageMap = Readonly<Record<string, { current_spend?: number | null } | null | undefined>>;

interface KeyBudgetSource {
  max_budget: number | null;
  spend: number;
  budget_duration?: string | null;
  budget_limits?: readonly KeyBudgetWindowSource[] | null;
  budget_limits_usage?: KeyBudgetWindowUsageMap | null;
}

export const keyBudgetWindows = (key: {
  budget_limits?: readonly KeyBudgetWindowSource[] | null;
  budget_limits_usage?: KeyBudgetWindowUsageMap | null;
}): readonly ResolvedKeyBudgetWindow[] => {
  if (!Array.isArray(key.budget_limits)) return [];
  return key.budget_limits.flatMap((window) => {
    if (!window.budget_duration || typeof window.max_budget !== "number" || !Number.isFinite(window.max_budget)) {
      return [];
    }
    const usageSpend = key.budget_limits_usage?.[window.budget_duration]?.current_spend;
    let spend: number | null = null;
    if (typeof usageSpend === "number" && Number.isFinite(usageSpend)) {
      spend = usageSpend;
    } else if (typeof window.current_spend === "number" && Number.isFinite(window.current_spend)) {
      spend = window.current_spend;
    }
    return [
      {
        budgetDuration: window.budget_duration,
        maxBudget: window.max_budget,
        spend,
        resetAt: window.reset_at ?? null,
      },
    ];
  });
};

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
  ...keyBudgetWindows(key).map((window) => ({
    scope: "Key" as const,
    name: `${keyName} (${window.budgetDuration})`,
    maxBudget: window.maxBudget,
    spend: window.spend,
    budgetDuration: window.budgetDuration,
    resetAt: window.resetAt,
  })),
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
