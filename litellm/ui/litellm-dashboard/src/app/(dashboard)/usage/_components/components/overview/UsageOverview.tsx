"use client";

import { useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import type { DailyData } from "@/components/UsagePage/types";
import { ArrowUpRight, KeyRound, Users } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { OverviewTotals, UsageMetric } from "./overviewData";
import { Panel } from "./Primitives";
import UsageStatStrip from "./UsageStatStrip";
import UsageBreakdownChart from "./UsageBreakdownChart";
import SpendDisplayCurrency from "./SpendDisplayCurrency";
import TopModels from "./TopModels";

interface UsageOverviewProps {
  results: readonly DailyData[];
  totals: OverviewTotals;
  loading: boolean;
  requestCountsPending: boolean;
  ownBudget?: number | null;
  onOpenModels: () => void;
  onOpenKeys: () => void;
  onOpenUsers: () => void;
  onOpenErrors?: () => void;
  promptCachingAlert?: ReactNode;
  subscriptionCosts: ReactNode;
  topKeys: ReactNode;
  topUsers: ReactNode;
  topTeams?: ReactNode;
  gatewayByEndpoint: ReactNode;
  topAgents: ReactNode;
  providerBreakdown: ReactNode;
}

export default function UsageOverview({
  results,
  totals,
  loading,
  requestCountsPending,
  ownBudget,
  promptCachingAlert,
  subscriptionCosts,
  topKeys,
  topUsers,
  topTeams,
  gatewayByEndpoint,
  topAgents,
  providerBreakdown,
  onOpenModels,
  onOpenKeys,
  onOpenUsers,
  onOpenErrors,
}: UsageOverviewProps) {
  const { t } = useTranslation();
  const [metric, setMetric] = useState<UsageMetric>("spend");
  const viewAll = (onClick: () => void, label: string) => (
    <Button variant="ghost" size="sm" onClick={onClick} aria-label={label}>
      {t("usage.overview.viewAll")}
      <ArrowUpRight className="size-3.5" />
    </Button>
  );
  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-col gap-3">
        <UsageStatStrip
          results={results}
          totals={totals}
          loading={loading}
          requestCountsPending={requestCountsPending}
          budget={ownBudget ?? null}
          showBudgetHint={ownBudget !== undefined}
          metric={metric}
          onMetricChange={setMetric}
          onOpenErrors={onOpenErrors}
          spendDetails={<SpendDisplayCurrency usdSpend={totals.spend} loading={loading} />}
        />
        {promptCachingAlert}
      </div>
      <UsageBreakdownChart
        results={results}
        loading={loading}
        metric={metric}
        onMetricChange={setMetric}
        chartClassName="h-64"
        showLeaderboard={false}
      />
      <div className={topAgents ? "grid min-w-0 grid-cols-1 gap-x-4 gap-y-6 lg:grid-cols-2" : "grid min-w-0"}>
        <TopModels
          results={results}
          loading={loading}
          metric={metric}
          action={viewAll(onOpenModels, t("usage.overview.viewModels"))}
        />
        {topAgents}
      </div>
      <div
        className={
          topTeams
            ? "grid min-w-0 grid-cols-1 gap-x-4 gap-y-6 xl:grid-cols-3"
            : "grid min-w-0 grid-cols-1 gap-x-4 gap-y-6 lg:grid-cols-2"
        }
      >
        <Panel
          icon={KeyRound}
          title={t("usage.overview.topVirtualKeys")}
          action={viewAll(onOpenKeys, t("usage.overview.viewKeys"))}
        >
          {topKeys}
        </Panel>
        <Panel
          icon={Users}
          title={t("usage.overview.topUsersBySpend")}
          action={viewAll(onOpenUsers, t("usage.overview.viewUsers"))}
        >
          {topUsers}
        </Panel>
        {topTeams}
      </div>
      <div className={gatewayByEndpoint ? "grid min-w-0 grid-cols-1 gap-x-4 gap-y-6 lg:grid-cols-2" : "grid min-w-0"}>
        {providerBreakdown}
        {gatewayByEndpoint}
      </div>
      {subscriptionCosts}
    </div>
  );
}
