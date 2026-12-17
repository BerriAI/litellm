"use client";

import type { TFunction } from "i18next";
import { CircleAlert, TriangleAlert } from "lucide-react";
import { useTranslation } from "react-i18next";

import { Alert, AlertAction, AlertDescription, AlertTitle } from "@/components/shared/Alert";
import { BudgetPeriodTooltip } from "@/components/shared/BudgetPeriodTooltip";
import { Meter, MeterIndicator, MeterTrack } from "@/components/shared/Meter";
import { StatusBadge } from "@/components/shared/table_cells";
import { meterTone } from "@/components/templates/key_detail/budgetText";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { formatBudgetResetTime } from "@/utils/budgetUtils";
import { formatNumberWithCommas } from "@/utils/dataUtils";

import { getTeamBudgetStatus, type TeamBudgetLevel } from "./teamBudgetStatus";

export interface TeamBudgetOverviewProps {
  spend: number | null | undefined;
  maxBudget: number | null | undefined;
  budgetDuration: string | null | undefined;
  budgetResetAt: string | null | undefined;
  teamMemberMaxBudget?: number | null;
  canAdjustBudget: boolean;
  onAdjustBudget: () => void;
}

const formatTeamResetSentence = (
  budgetResetAt: string | null | undefined,
  budgetDuration: string | null | undefined,
  t: TFunction,
  language: string,
): string => {
  const formattedResetTime = formatBudgetResetTime(budgetResetAt, t, language);
  if (formattedResetTime) {
    return t("teams.teamInfo.overview.resetsAt", { time: formattedResetTime });
  }
  if (budgetDuration) {
    return t("teams.teamInfo.overview.resetsEvery", { duration: budgetDuration });
  }
  return t("teams.teamInfo.overview.noReset");
};

const cardClassForLevel = (level: TeamBudgetLevel): string => {
  if (level === "over") return "block border-destructive/50 p-6";
  if (level === "warning") return "block border-amber-500/50 p-6 dark:border-amber-400/50";
  return "block p-6";
};

const spendClassForLevel = (level: TeamBudgetLevel): string => {
  if (level === "over") return "text-lg font-semibold tabular-nums text-destructive";
  if (level === "warning") return "text-lg font-semibold tabular-nums text-amber-700 dark:text-amber-400";
  return "text-lg font-medium tabular-nums";
};

const statusTextClassForLevel = (level: TeamBudgetLevel): string => {
  if (level === "over") return "font-medium text-destructive";
  if (level === "warning") return "font-medium text-amber-700 dark:text-amber-400";
  return "text-muted-foreground";
};

export function TeamBudgetAlert({
  spend,
  maxBudget,
  budgetDuration,
  budgetResetAt,
  canAdjustBudget,
  onAdjustBudget,
}: Omit<TeamBudgetOverviewProps, "teamMemberMaxBudget">) {
  const { t, i18n } = useTranslation();
  const status = getTeamBudgetStatus(spend, maxBudget);
  if (status.level !== "over" && status.level !== "warning") return null;

  const reset = formatTeamResetSentence(budgetResetAt, budgetDuration, t, i18n.language);
  const formattedSpend = `$${formatNumberWithCommas(status.spend, 2)}`;
  const formattedLimit = status.maxBudget === null ? "" : `$${formatNumberWithCommas(status.maxBudget, 2)}`;

  if (status.level === "over") {
    const descriptionValues = {
      spend: formattedSpend,
      limit: formattedLimit,
      percent: Math.round(status.usagePercent ?? 100),
      overage: `$${formatNumberWithCommas(status.overage, 2)}`,
      reset,
    };
    return (
      <Alert variant="error" className="has-data-[slot=alert-action]:pr-4" data-testid="team-over-budget-alert">
        <CircleAlert aria-hidden />
        <AlertTitle>{t("teams.teamInfo.overview.overBudgetTitle")}</AlertTitle>
        <AlertDescription>
          {t("teams.teamInfo.overview.overBudgetDescription", descriptionValues)}
          {!canAdjustBudget ? ` ${t("teams.teamInfo.overview.askAdminToAdjust")}` : null}
        </AlertDescription>
        {canAdjustBudget ? (
          <AlertAction className="static col-start-2 mt-2 flex flex-wrap items-center gap-2">
            <Button variant="outline" size="sm" onClick={onAdjustBudget}>
              {t("teams.teamInfo.overview.adjustBudget")}
            </Button>
          </AlertAction>
        ) : null}
      </Alert>
    );
  }

  const warningValues = {
    remaining: `$${formatNumberWithCommas(status.remaining ?? 0, 2)}`,
    spend: formattedSpend,
    limit: formattedLimit,
    reset,
  };
  return (
    <Alert variant="warning" className="has-data-[slot=alert-action]:pr-4" data-testid="team-near-limit-alert">
      <TriangleAlert aria-hidden />
      <AlertTitle>
        {t("teams.teamInfo.overview.nearLimitTitle", { percent: Math.round(status.usagePercent ?? 0) })}
      </AlertTitle>
      <AlertDescription>
        {t("teams.teamInfo.overview.nearLimitDescription", warningValues)}
        {!canAdjustBudget ? ` ${t("teams.teamInfo.overview.askAdminToAdjust")}` : null}
      </AlertDescription>
      {canAdjustBudget ? (
        <AlertAction className="static col-start-2 mt-2 flex flex-wrap items-center gap-2">
          <Button variant="outline" size="sm" onClick={onAdjustBudget}>
            {t("teams.teamInfo.overview.adjustBudget")}
          </Button>
        </AlertAction>
      ) : null}
    </Alert>
  );
}

export function TeamBudgetStatusCard({
  spend,
  maxBudget,
  budgetDuration,
  budgetResetAt,
  teamMemberMaxBudget,
}: Omit<TeamBudgetOverviewProps, "canAdjustBudget" | "onAdjustBudget">) {
  const { t } = useTranslation();
  const status = getTeamBudgetStatus(spend, maxBudget);
  const usagePercent = status.usagePercent;
  const formattedOverage = `$${formatNumberWithCommas(status.overage, 2)}`;
  const formattedRemaining = status.remaining === null ? "" : `$${formatNumberWithCommas(status.remaining, 2)}`;

  const badge = (() => {
    if (status.level === "over") {
      return <StatusBadge tone="error" label={t("teams.teamInfo.overview.overBudgetBadge")} />;
    }
    if (status.level === "warning") {
      return <StatusBadge tone="warning" label={t("teams.teamInfo.overview.nearLimitBadge")} />;
    }
    return null;
  })();

  return (
    <Card className={cardClassForLevel(status.level)} data-testid="team-budget-status-card">
      <div className="flex items-center justify-between gap-2">
        <p className="m-0">
          {t("teams.teamInfo.overview.budgetStatus")}
          <BudgetPeriodTooltip
            spend={spend}
            maxBudget={maxBudget}
            budgetDuration={budgetDuration}
            budgetResetAt={budgetResetAt}
          />
        </p>
        {badge}
      </div>
      <div className="mt-2">
        <h3 className={spendClassForLevel(status.level)}>${formatNumberWithCommas(status.spend, 2)}</h3>
        <p className="m-0">
          {t("teams.teamInfo.overview.budgetOf", {
            budget:
              maxBudget == null
                ? t("teams.teamInfo.overview.unlimitedBudget")
                : `$${formatNumberWithCommas(maxBudget, 2)}`,
          })}
        </p>
        {usagePercent !== null && maxBudget != null ? (
          <div className="mt-3 space-y-1.5">
            <Meter
              value={Math.min(usagePercent, 100)}
              max={100}
              aria-label={t("teams.teamInfo.overview.budgetStatus")}
              aria-valuetext={`${Math.round(usagePercent)}%`}
            >
              <MeterTrack>
                <MeterIndicator tone={meterTone(usagePercent)} />
              </MeterTrack>
            </Meter>
            <div className="flex items-center justify-between gap-2 text-xs tabular-nums">
              <span className={statusTextClassForLevel(status.level)}>
                {status.level === "over"
                  ? t("teams.teamInfo.overview.overBy", { amount: formattedOverage })
                  : t("teams.teamInfo.overview.remaining", { amount: formattedRemaining })}
              </span>
              <span className="font-medium text-muted-foreground">{Math.round(usagePercent)}%</span>
            </div>
          </div>
        ) : null}
        {budgetDuration ? (
          <p className="mt-3 mb-0 text-xs text-muted-foreground">
            {t("teams.teamInfo.overview.reset")}
            {budgetDuration}
          </p>
        ) : null}
        {teamMemberMaxBudget != null ? (
          <p className="mt-2 mb-0 text-xs text-muted-foreground">
            {t("teams.teamInfo.overview.teamMemberBudget", {
              amount: formatNumberWithCommas(teamMemberMaxBudget, 2),
            })}
          </p>
        ) : null}
      </div>
    </Card>
  );
}
