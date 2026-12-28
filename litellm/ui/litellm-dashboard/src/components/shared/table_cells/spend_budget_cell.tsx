"use client";

import { useTranslation } from "react-i18next";

import type { ResolvedKeyBudgetWindow } from "@/components/shared/appliedBudgets";
import { InheritedBudgetHint, type InheritedBudgetGate } from "@/components/shared/InheritedBudgetHint";
import { Meter, MeterIndicator, MeterTrack } from "@/components/shared/Meter";
import i18n from "@/i18n/i18n";
import { formatNumberWithCommas, getSpendString } from "@/utils/dataUtils";

interface SpendBudgetCellProps {
  spend: number | null | undefined;
  maxBudget: number | null | undefined;
  budgetWindows?: readonly ResolvedKeyBudgetWindow[];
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

const formatSpendValue = (value: number, spendDecimals: number): string =>
  value > 0 ? getSpendString(value, spendDecimals) : "$0.00";

function BudgetWindowsCell({
  budgetWindows,
  spendText,
  spendDecimals,
  budgetDecimals,
}: {
  budgetWindows: readonly ResolvedKeyBudgetWindow[];
  spendText: string;
  spendDecimals: number;
  budgetDecimals: number | undefined;
}) {
  const { t } = useTranslation();
  const measuredWindows = budgetWindows.filter(
    (window): window is ResolvedKeyBudgetWindow & { spend: number } =>
      window.spend !== null && Number.isFinite(window.spend) && window.maxBudget > 0,
  );
  const tightestWindow =
    measuredWindows.length > 0
      ? measuredWindows.reduce((highest, next) =>
          next.spend / next.maxBudget > highest.spend / highest.maxBudget ? next : highest,
        )
      : null;
  const tightestPct = tightestWindow ? (tightestWindow.spend / tightestWindow.maxBudget) * 100 : 0;

  return (
    <div className="flex min-w-[130px] flex-col gap-1">
      {budgetWindows.map((window, index) => {
        const formattedLimit = formatBudget(window.maxBudget, budgetDecimals);
        if (window.spend !== null) {
          return (
            <div key={`${window.budgetDuration}-${index}`} className="whitespace-nowrap text-xs text-muted-foreground">
              <span className="font-medium tabular-nums text-foreground">
                {t("shared.tableCells.spendBudgetCell.windowOfBudget", {
                  spend: formatSpendValue(window.spend, spendDecimals),
                  budget: formattedLimit,
                  duration: window.budgetDuration,
                })}
              </span>
            </div>
          );
        }
        return (
          <div key={`${window.budgetDuration}-${index}`} className="whitespace-nowrap text-xs">
            {index === 0 && (
              <>
                <span className="font-medium tabular-nums text-foreground">{spendText}</span>{" "}
              </>
            )}
            <span className="text-muted-foreground">
              {t("shared.tableCells.spendBudgetCell.windowLimit", {
                budget: formattedLimit,
                duration: window.budgetDuration,
              })}
            </span>
          </div>
        );
      })}
      {tightestWindow && (
        <Meter
          value={tightestWindow.spend}
          max={tightestWindow.maxBudget}
          aria-valuetext={t("shared.tableCells.spendBudgetCell.windowMeterValue", {
            spend: formatSpendValue(tightestWindow.spend, spendDecimals),
            budget: formatBudget(tightestWindow.maxBudget, budgetDecimals),
            duration: tightestWindow.budgetDuration,
          })}
        >
          <MeterTrack>
            <MeterIndicator tone={getSpendBudgetMeterTone(tightestPct)} />
          </MeterTrack>
        </Meter>
      )}
    </div>
  );
}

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
  const spendText = formatSpendValue(spendValue, spendDecimals);

  if (ownBudget === null && budgetWindows.length > 0) {
    return (
      <BudgetWindowsCell
        budgetWindows={budgetWindows}
        spendText={spendText}
        spendDecimals={spendDecimals}
        budgetDecimals={budgetDecimals}
      />
    );
  }

  const budget = ownBudget ?? teamMemberGate?.maxBudget ?? null;
  const usesTeamMemberBudget = ownBudget === null && teamMemberGate !== null;
  const memberSpendValue =
    typeof teamMemberGate?.spend === "number" && !Number.isNaN(teamMemberGate.spend) ? teamMemberGate.spend : 0;
  const meterSpendValue = usesTeamMemberBudget ? memberSpendValue : spendValue;
  const hasBudget = typeof budget === "number" && budget > 0;
  const pct = hasBudget ? (meterSpendValue / budget) * 100 : 0;

  const memberSpendText = memberSpendValue > 0 ? getSpendString(memberSpendValue, spendDecimals) : "$0.00";
  const budgetLabel = getBudgetLabel(budget, usesTeamMemberBudget, memberSpendText, budgetDecimals);
  const meterSpendText = usesTeamMemberBudget
    ? t("shared.tableCells.spendBudgetCell.memberSpend", { spend: memberSpendText })
    : spendText;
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
