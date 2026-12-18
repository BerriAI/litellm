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

interface UsageOverviewProps {
  results: readonly DailyData[];
  totals: OverviewTotals;
  loading: boolean;
  requestCountsPending: boolean;
  onOpenModels: () => void;
  onOpenKeys: () => void;
  onOpenUsers: () => void;
  onOpenErrors?: () => void;
  promptCachingAlert?: ReactNode;
  subscriptionCosts: ReactNode;
  topKeys: ReactNode;
  topUsers: ReactNode;
  gatewayByEndpoint: ReactNode;
  topAgents: ReactNode;
  providerBreakdown: ReactNode;
}

export default function UsageOverview({
  results,
  totals,
  loading,
  requestCountsPending,
  promptCachingAlert,
  subscriptionCosts,
  topKeys,
  topUsers,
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
    <div className="flex flex-col gap-4">
      <UsageStatStrip
        results={results}
        totals={totals}
        loading={loading}
        requestCountsPending={requestCountsPending}
        budget={null}
        showBudgetHint={false}
        metric={metric}
        onMetricChange={setMetric}
        onOpenErrors={onOpenErrors}
        spendDetails={<SpendDisplayCurrency usdSpend={totals.spend} loading={loading} />}
      />
      {promptCachingAlert}

      <UsageBreakdownChart
        results={results}
        loading={loading}
        metric={metric}
        onMetricChange={setMetric}
        action={viewAll(onOpenModels, t("usage.overview.viewModels"))}
        chartClassName="h-64"
      />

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
      {providerBreakdown}
      {topAgents}
      {subscriptionCosts}
      {gatewayByEndpoint}
    </div>
  );
}
