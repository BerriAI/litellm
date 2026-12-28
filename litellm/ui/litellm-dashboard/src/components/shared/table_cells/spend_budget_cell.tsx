"use client";

import { useTranslation } from "react-i18next";

import { budgetUsagePercent, type AppliedBudget } from "@/components/shared/appliedBudgets";
import { InheritedBudgetHint, type InheritedBudgetGate } from "@/components/shared/InheritedBudgetHint";
import { Meter, MeterIndicator, MeterTrack } from "@/components/shared/Meter";
import i18n from "@/i18n/i18n";
import { formatNumberWithCommas, getSpendString } from "@/utils/dataUtils";

interface SpendBudgetCellProps {
  spend: number | null | undefined;
  maxBudget: number | null | undefined;
  budgetWindows?: readonly AppliedBudget[];
  teamMemberGate?: InheritedBudgetGate | null;
  inheritedGates?: readonly InheritedBudgetGate[];
  spendDecimals?: number;
  budgetDecimals?: number;
}

export const getSpendBudgetMeterTone = (pct: number): "default" | "warning" | "over" => {
  if (pct > 100) return "over";
  if (pct >= 80) return "warning";
  return "default";
};

const formatBudget = (budget: number, budgetDecimals: number | undefined): string => {
  if (budgetDecimals !== undefined || Number.isInteger(budget) || !Number.isFinite(budget))
    return formatNumberWithCommas(budget, budgetDecimals ?? 0);
  return budget.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 8 });
};

const tightestWindow = (windows: readonly AppliedBudget[]): AppliedBudget | null =>
  windows.reduce<AppliedBudget | null>(
    (tightest, next) =>
      tightest === null || (budgetUsagePercent(next) ?? -1) > (budgetUsagePercent(tightest) ?? -1) ? next : tightest,
    null,
  );

const getWindowLabel = (window: AppliedBudget, windowSpendText: string, budgetDecimals: number | undefined): string => {
  const values = { budget: formatBudget(window.maxBudget, budgetDecimals), duration: window.budgetDuration };
  return window.spend == null
    ? i18n.t("shared.tableCells.spendBudgetCell.windowLimit", values)
    : i18n.t("shared.tableCells.spendBudgetCell.windowBudget", { ...values, spend: windowSpendText });
};

const getBudgetLabel = (
  budget: number | null,
  usesTeamMemberBudget: boolean,
  memberSpendText: string,
  budgetDecimals: number | undefined,
): string => {
  if (budget === null) return i18n.t("shared.tableCells.spendBudgetCell.unlimited");
  const formattedBudget = formatBudget(budget, budgetDecimals);
  if (usesTeamMemberBudget)
    return i18n.t("shared.tableCells.spendBudgetCell.memberBudget", {
      spend: memberSpendText,
      budget: formattedBudget,
    });
  return i18n.t("shared.tableCells.spendBudgetCell.ofBudget", { budget: formattedBudget });
};

const getMeterValueText = (
  hasBudget: boolean,
  budget: number | null,
  meterSpendText: string,
  budgetDecimals: number | undefined,
): string => {
  if (!hasBudget || budget === null) return "";
  const formattedBudget = formatBudget(budget, budgetDecimals);
  return i18n.t("shared.tableCells.spendBudgetCell.meterValue", { spend: meterSpendText, budget: formattedBudget });
};

export function SpendBudgetCell({
  spend,
  maxBudget,
  budgetWindows = [],
  teamMemberGate = null,
  inheritedGates = [],
  spendDecimals = 4,
  budgetDecimals,
}: SpendBudgetCellProps) {
  const { t } = useTranslation();
  const spendValue = typeof spend === "number" && !Number.isNaN(spend) ? spend : 0;
  const ownBudget = maxBudget ?? null;
  const window = ownBudget === null ? tightestWindow(budgetWindows) : null;
  const budget = ownBudget ?? window?.maxBudget ?? teamMemberGate?.maxBudget ?? null;
  const usesTeamMemberBudget = ownBudget === null && window === null && teamMemberGate !== null;
  const memberSpendValue =
    typeof teamMemberGate?.spend === "number" && !Number.isNaN(teamMemberGate.spend) ? teamMemberGate.spend : 0;
  const meterSpendValue = window?.spend ?? (usesTeamMemberBudget ? memberSpendValue : spendValue);
  const windowSpendKnown = window === null || window.spend != null;
  const hasBudget = typeof budget === "number" && budget > 0 && windowSpendKnown;
  const pct = hasBudget ? (meterSpendValue / budget) * 100 : 0;

  const spendText = spendValue > 0 ? getSpendString(spendValue, spendDecimals) : "$0.00";
  const memberSpendText = memberSpendValue > 0 ? getSpendString(memberSpendValue, spendDecimals) : "$0.00";
  const windowSpendText = window?.spend ? getSpendString(window.spend, spendDecimals) : "$0.00";
  const budgetLabel = window
    ? getWindowLabel(window, windowSpendText, budgetDecimals)
    : getBudgetLabel(budget, usesTeamMemberBudget, memberSpendText, budgetDecimals);
  const meterSpendText = (() => {
    if (window) return windowSpendText;
    return usesTeamMemberBudget
      ? t("shared.tableCells.spendBudgetCell.memberSpend", { spend: memberSpendText })
      : spendText;
  })();
  const meterValueText = getMeterValueText(hasBudget, budget, meterSpendText, budgetDecimals);

  return (
    <div className="flex min-w-[130px] flex-col gap-1">
      <div className="whitespace-nowrap text-xs">
        <span className="font-medium tabular-nums text-foreground">{spendText}</span>{" "}
        <span className="text-muted-foreground">{budgetLabel}</span>
        {ownBudget === null && <InheritedBudgetHint gates={inheritedGates} />}
      </div>
      {hasBudget && (
        <Meter value={meterSpendValue} max={budget} aria-valuetext={meterValueText}>
          <MeterTrack>
            <MeterIndicator tone={getSpendBudgetMeterTone(pct)} />
          </MeterTrack>
        </Meter>
      )}
    </div>
  );
}
