"use client";

import { useId, useMemo, useState } from "react";
import type { ParseKeys } from "i18next";
import { useTranslation } from "react-i18next";
import type { DailyData } from "@/components/UsagePage/types";
import { StackedUsageChart, type StackedUsageScale } from "@/components/shared/charts";
import { Switch } from "@/components/ui/switch";
import { cn } from "@/lib/cva.config";
import { BreakdownControls, Leaderboard, useBreakdown, type BreakdownState } from "./BreakdownChart";
import {
  bucketSeries,
  bucketTotals,
  formatMetricValue,
  labelForDate,
  modelColorMap,
  type BreakdownDimension,
  type Granularity,
  type UsageMetric,
} from "./overviewData";
import { ChartSkeleton, Panel, PANEL_INSET_X, Segmented } from "./Primitives";
import {
  buildRoutingComparison,
  formatSignedAmount,
  ROUTING_COMPARISON_SERIES_KEY,
  type RoutingComparisonTotals,
} from "./routingComparison";

const METRIC_NOUN: Record<UsageMetric, ParseKeys> = {
  spend: "usage.breakdownChart.metricNoun.spend",
  tokens: "usage.breakdownChart.metricNoun.tokens",
  requests: "usage.breakdownChart.metricNoun.requests",
};
const GRANULARITY_OPTIONS = [
  { value: "day", labelKey: "usage.breakdownChart.granularityOptions.day" },
  { value: "week", labelKey: "usage.breakdownChart.granularityOptions.week" },
] as const satisfies readonly { value: Granularity; labelKey: ParseKeys }[];
const SCALE_OPTIONS = [
  { value: "linear", labelKey: "usage.breakdownChart.scaleOptions.linear" },
  { value: "log", labelKey: "usage.breakdownChart.scaleOptions.log" },
] as const satisfies readonly { value: StackedUsageScale; labelKey: ParseKeys }[];

interface UsageBreakdownChartProps {
  results: readonly DailyData[];
  loading: boolean;
  compact?: boolean;
  colorByModel?: ReadonlyMap<string, string>;
  dimension?: BreakdownDimension;
}

function savingsDeltaColor(savedSpend: number): string {
  if (savedSpend > 0) return "text-emerald-600 dark:text-emerald-400";
  if (savedSpend < 0) return "text-destructive";
  return "text-muted-foreground";
}

function RoutingComparisonFooter({ totals }: { totals: RoutingComparisonTotals }) {
  const { t } = useTranslation();
  const formatUsd = (val: number) => t("format.usd", { val });
  const roundedPercent = totals.savingsPercent === null ? null : Math.round(Math.abs(totals.savingsPercent));
  let percentText: string | null = null;
  if (roundedPercent !== null && totals.savedSpend > 0) {
    percentText = t("usage.breakdownChart.routingComparison.percentLower", { percent: roundedPercent });
  } else if (roundedPercent !== null && totals.savedSpend < 0) {
    percentText = t("usage.breakdownChart.routingComparison.percentHigher", { percent: roundedPercent });
  }
  const deltaColor = savingsDeltaColor(totals.savedSpend);

  return (
    <div
      data-slot="routing-comparison-footer"
      className={cn("grid grid-cols-1 gap-4 border-t py-3 sm:grid-cols-3", PANEL_INSET_X)}
    >
      <div>
        <div className="text-xs text-muted-foreground">{t("usage.breakdownChart.routingComparison.spend")}</div>
        <div className="mt-0.5 text-lg font-semibold tabular-nums text-foreground">{formatUsd(totals.actualSpend)}</div>
      </div>
      <div>
        <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
          <span
            aria-hidden="true"
            className="inline-block size-2.5 shrink-0 rounded-[2px] border border-dashed border-slate-400 bg-slate-100/80 dark:border-slate-500 dark:bg-slate-800/40"
          />
          <span>{t("usage.breakdownChart.routingComparison.withoutRouting")}</span>
        </div>
        <div className="mt-0.5 text-lg font-semibold tabular-nums text-muted-foreground">
          {formatUsd(totals.withoutRoutingSpend)}
        </div>
      </div>
      <div>
        <div className="text-xs text-muted-foreground">
          {t("usage.breakdownChart.routingComparison.savedByRouting")}
        </div>
        <div className="mt-0.5 flex items-baseline gap-2">
          <span className="text-lg font-semibold tabular-nums text-foreground">
            {formatSignedAmount(totals.savedSpend, formatUsd)}
          </span>
          {percentText && <span className={cn("text-xs font-medium tabular-nums", deltaColor)}>{percentText}</span>}
        </div>
      </div>
    </div>
  );
}

export default function UsageBreakdownChart({
  results,
  loading,
  compact = false,
  colorByModel,
  dimension = "model_groups",
}: UsageBreakdownChartProps) {
  const { t, i18n } = useTranslation();
  const compareSwitchId = useId();
  const [metric, setMetric] = useState<UsageMetric>("spend");
  const state: BreakdownState = { metric, dimension };
  const [granularity, setGranularity] = useState<Granularity>("day");
  const [scale, setScale] = useState<StackedUsageScale>("linear");
  const [compareNoRouting, setCompareNoRouting] = useState(false);
  const modelColors = useMemo(() => colorByModel ?? modelColorMap(results), [colorByModel, results]);
  const { series: dailySeries, ranking } = useBreakdown(results, state, 8, modelColors);
  const series = useMemo(
    () => bucketSeries(dailySeries, granularity, i18n.language, t),
    [dailySeries, granularity, i18n.language, t],
  );
  const totalsByBucket = useMemo(() => bucketTotals(series), [series]);
  const routingComparison = useMemo(
    () => buildRoutingComparison(results, series, granularity),
    [results, series, granularity],
  );
  const canCompareNoRouting = state.metric === "spend" && routingComparison.hasData;
  const showComparison = canCompareNoRouting && compareNoRouting;
  const format = (value: number) => formatMetricValue(value, state.metric);

  return (
    <Panel
      title={t("usage.breakdownChart.title", {
        granularity:
          granularity === "day"
            ? t("usage.breakdownChart.granularity.daily")
            : t("usage.breakdownChart.granularity.weekly"),
      })}
      subtitle={t("usage.breakdownChart.subtitle", {
        granularity:
          granularity === "day"
            ? t("usage.breakdownChart.granularity.daily")
            : t("usage.breakdownChart.granularity.weekly"),
        metric: t(METRIC_NOUN[state.metric]),
      })}
      action={
        <>
          {canCompareNoRouting && (
            <label
              htmlFor={compareSwitchId}
              className="flex cursor-pointer items-center gap-2 text-xs font-medium text-foreground select-none"
            >
              <Switch id={compareSwitchId} size="sm" checked={compareNoRouting} onCheckedChange={setCompareNoRouting} />
              <span>{t("usage.breakdownChart.routingComparison.toggle")}</span>
            </label>
          )}
          <BreakdownControls state={state} onChange={(next) => setMetric(next.metric)} showDimension={false} />
          <Segmented
            label={t("usage.breakdownChart.bucketSize")}
            value={granularity}
            options={GRANULARITY_OPTIONS.map(({ value, labelKey }) => ({ value, label: t(labelKey) }))}
            onChange={setGranularity}
          />
          <Segmented
            label={t("usage.breakdownChart.scaleLabel")}
            value={scale}
            options={SCALE_OPTIONS.map(({ value, labelKey }) => ({ value, label: t(labelKey) }))}
            onChange={setScale}
          />
        </>
      }
      bodyClassName="px-0 pt-4 pb-0"
    >
      <div className="px-2 pb-2">
        {loading ? (
          <ChartSkeleton className={cn("mx-3 w-auto", compact ? "h-56" : "h-[380px]")} />
        ) : (
          <StackedUsageChart
            data={showComparison ? routingComparison.data : series.data}
            series={series.keys}
            labels={series.labels}
            colors={series.colors}
            xKey="date"
            xLabel={(date) => labelForDate(series, date)}
            scale={scale}
            format={format}
            totalFor={(date) => totalsByBucket.get(date)}
            comparison={
              showComparison
                ? {
                    dataKey: ROUTING_COMPARISON_SERIES_KEY,
                    counterfactualLabel: t("usage.breakdownChart.routingComparison.withoutRouting"),
                    actualLabel: t("usage.breakdownChart.routingComparison.spent"),
                    savedLabel: t("usage.breakdownChart.routingComparison.saved"),
                    savingsFor: (date) => routingComparison.savingsByBucket.get(date),
                  }
                : undefined
            }
            className={compact ? "h-56" : undefined}
          />
        )}
      </div>
      {showComparison && !loading && <RoutingComparisonFooter totals={routingComparison.totals} />}
      <div className={cn("border-t pt-3 pb-2", PANEL_INSET_X)}>
        <h4 className="text-sm leading-5 font-medium text-foreground">{t("usage.breakdownChart.topModels")}</h4>
        {loading ? (
          <div role="status" aria-label={t("usage.breakdownChart.loadingTopModels")}>
            <ChartSkeleton className="my-2 h-20" />
          </div>
        ) : (
          <Leaderboard
            ranking={ranking}
            series={dailySeries}
            metric={state.metric}
            dimension={state.dimension}
            colorByKey={modelColors}
            columns={compact ? 1 : 2}
            limit={10}
          />
        )}
      </div>
    </Panel>
  );
}
