"use client";

import { useMemo, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { Boxes } from "lucide-react";
import type { DailyData } from "@/components/UsagePage/types";
import { Leaderboard, useBreakdown } from "./BreakdownChart";
import { ChartSkeleton, Panel } from "./Primitives";
import { modelColorMap, type UsageMetric } from "./overviewData";

export default function TopModels({
  results,
  loading,
  metric,
  action,
}: {
  results: readonly DailyData[];
  loading: boolean;
  metric: UsageMetric;
  action: ReactNode;
}) {
  const { t } = useTranslation();
  const colors = useMemo(() => modelColorMap(results), [results]);
  const { series, ranking } = useBreakdown(results, { metric, dimension: "model_groups" }, 8, colors);
  return (
    <Panel icon={Boxes} title={t("usage.breakdownChart.topModels")} action={action}>
      {loading ? (
        <div role="status" aria-label={t("usage.breakdownChart.loadingTopModels")}>
          <ChartSkeleton className="h-40" />
        </div>
      ) : (
        <Leaderboard ranking={ranking} series={series} metric={metric} dimension="model_groups" colorByKey={colors} />
      )}
    </Panel>
  );
}
