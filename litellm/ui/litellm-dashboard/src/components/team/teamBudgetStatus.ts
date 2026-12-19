import { NEAR_LIMIT_THRESHOLD_PERCENT } from "@/components/shared/appliedBudgets";

export type TeamBudgetLevel = "unlimited" | "ok" | "warning" | "over";

export interface TeamBudgetStatus {
  readonly level: TeamBudgetLevel;
  readonly spend: number;
  readonly maxBudget: number | null;
  readonly usagePercent: number | null;
  readonly remaining: number | null;
  readonly overage: number;
}

export const getTeamBudgetStatus = (
  spend: number | null | undefined,
  maxBudget: number | null | undefined,
  thresholdPercent: number = NEAR_LIMIT_THRESHOLD_PERCENT,
): TeamBudgetStatus => {
  const safeSpend = typeof spend === "number" && Number.isFinite(spend) ? spend : 0;
  if (maxBudget == null || !Number.isFinite(maxBudget)) {
    return {
      level: "unlimited",
      spend: safeSpend,
      maxBudget: null,
      usagePercent: null,
      remaining: null,
      overage: 0,
    };
  }

  if (maxBudget <= 0) {
    const isOver = safeSpend >= maxBudget;
    return {
      level: isOver ? "over" : "ok",
      spend: safeSpend,
      maxBudget,
      usagePercent: isOver ? 100 : 0,
      remaining: 0,
      overage: Math.max(0, safeSpend - maxBudget),
    };
  }

  const usagePercent = (safeSpend / maxBudget) * 100;
  const remaining = Math.max(0, maxBudget - safeSpend);
  const overage = Math.max(0, safeSpend - maxBudget);

  let level: TeamBudgetLevel = "ok";
  if (safeSpend >= maxBudget || usagePercent >= 100) {
    level = "over";
  } else if (usagePercent >= thresholdPercent) {
    level = "warning";
  }

  return {
    level,
    spend: safeSpend,
    maxBudget,
    usagePercent,
    remaining,
    overage,
  };
};
