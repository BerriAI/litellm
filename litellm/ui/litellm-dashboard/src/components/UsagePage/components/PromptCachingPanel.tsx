import React, { type ReactNode, useMemo, useState } from "react";
import { Database } from "lucide-react";
import { useTranslation } from "react-i18next";
import {
  AreaChart,
  type ChartColor,
  type ChartTooltipProps,
  chartColorValue,
  CustomTooltip,
  formatCategoryName,
  LineChart,
} from "@/components/shared/charts";
import { Panel, Segmented } from "@/app/(dashboard)/usage/_components/components/overview/Primitives";
import { cn } from "@/lib/cva.config";
import {
  aggregateCacheHitRate,
  buildDailyCacheHitRateSeries,
  calculateCacheHitRate,
  type DailyCacheHitRatePoint,
  formatCacheHitRate,
  formatCacheHitRateTick,
} from "../cacheMetrics";
import type { ModelActivityData } from "../types";
import { valueFormatter } from "../utils/value_formatters";

const CACHE_CATEGORIES = ["metrics.cache_read_input_tokens", "metrics.cache_creation_input_tokens"] as const;
const CACHE_HIT_RATE_CATEGORIES = ["cache_hit_rate"] as const;
const CHART_CLASS = "mt-1 h-56";

type CacheViewMode = "tokens" | "hit_rate";

const SeriesKey = ({ categories, colors }: { categories: readonly string[]; colors: readonly ChartColor[] }) => {
  const { t } = useTranslation();
  return (
    <div className="flex flex-wrap items-center justify-end gap-x-3 gap-y-1">
      {categories.map((category, idx) => (
        <span key={category} className="flex items-center gap-1.5 text-xs text-muted-foreground">
          <span
            aria-hidden="true"
            className="size-2 shrink-0 rounded-[2px]"
            style={{ backgroundColor: chartColorValue(colors[idx % colors.length]) }}
          />
          {formatCategoryName(category, t)}
        </span>
      ))}
    </div>
  );
};

export const CacheHitRateTooltip = ({ active, payload, label }: ChartTooltipProps) => {
  const { t } = useTranslation();
  if (!active || !payload || payload.length === 0) return null;
  const point = payload[0]?.payload as DailyCacheHitRatePoint | undefined;
  if (!point) return null;

  const noDataLabel = t("activityMetrics.panels.cacheHitRateNoData");

  return (
    <div className="w-64 rounded-lg border border-border/50 bg-background p-2.5 text-xs shadow-xl">
      <p className="mb-1.5 font-medium text-foreground">{label == null ? "" : String(label)}</p>
      <div className="grid gap-1">
        <div className="flex items-center justify-between gap-4">
          <span className="font-medium text-muted-foreground">{t("activityMetrics.series.cacheHitRate")}</span>
          <span className="font-mono font-medium tabular-nums text-foreground">
            {formatCacheHitRate(point.cache_hit_rate, noDataLabel)}
          </span>
        </div>
        <div className="flex items-center justify-between gap-4">
          <span className="text-muted-foreground">{t("activityMetrics.panels.cacheReadLabel")}</span>
          <span className="font-mono tabular-nums text-foreground">
            {t("activityMetrics.panels.tokensCount", { tokens: point.cache_read_input_tokens.toLocaleString() })}
          </span>
        </div>
        <div className="flex items-center justify-between gap-4">
          <span className="text-muted-foreground">{t("activityMetrics.panels.cacheCreationLabel")}</span>
          <span className="font-mono tabular-nums text-foreground">
            {t("activityMetrics.panels.tokensCount", { tokens: point.cache_creation_input_tokens.toLocaleString() })}
          </span>
        </div>
        <div className="flex items-center justify-between gap-4">
          <span className="text-muted-foreground">{t("activityMetrics.panels.totalInputLabel")}</span>
          <span className="font-mono tabular-nums text-foreground">
            {t("activityMetrics.panels.tokensCount", { tokens: point.prompt_tokens.toLocaleString() })}
          </span>
        </div>
      </div>
      <p className="mt-2 border-t border-border/50 pt-1.5 text-[11px] text-muted-foreground">
        {t("activityMetrics.panels.cacheHitRateFormula")}
      </p>
    </div>
  );
};

export const PromptCachingPanel = ({ metrics }: { metrics: ModelActivityData }) => {
  const { t } = useTranslation();
  const [cacheView, setCacheView] = useState<CacheViewMode>("tokens");
  const dailyHitRateSeries = useMemo(() => buildDailyCacheHitRateSeries(metrics.daily_data), [metrics.daily_data]);
  const overallHitRate = useMemo(
    () =>
      metrics.daily_data.length > 0
        ? aggregateCacheHitRate(metrics.daily_data.map((day) => day.metrics))
        : calculateCacheHitRate(metrics.total_cache_read_input_tokens, metrics.prompt_tokens),
    [metrics.daily_data, metrics.prompt_tokens, metrics.total_cache_read_input_tokens],
  );
  const hasHitRateData = dailyHitRateSeries.some((point) => point.cache_hit_rate !== null);
  const noDataLabel = t("activityMetrics.panels.cacheHitRateNoData");
  const viewOptions: readonly { value: CacheViewMode; label: string }[] = [
    { value: "tokens", label: t("activityMetrics.panels.cacheViewTokens") },
    { value: "hit_rate", label: t("activityMetrics.panels.cacheViewHitRate") },
  ];

  let chartContent: ReactNode;
  if (cacheView === "tokens") {
    chartContent = (
      <AreaChart
        className={cn(CHART_CLASS, "mt-3")}
        data={metrics.daily_data}
        index="date"
        categories={CACHE_CATEGORIES}
        colors={["cyan", "purple"]}
        valueFormatter={valueFormatter}
        customTooltip={CustomTooltip}
        showLegend={false}
      />
    );
  } else if (!hasHitRateData) {
    chartContent = (
      <div className={cn("mt-3 flex w-full items-center justify-center rounded-lg border border-dashed", CHART_CLASS)}>
        <p className="text-sm text-muted-foreground">{noDataLabel}</p>
      </div>
    );
  } else {
    chartContent = (
      <LineChart
        className={cn(CHART_CLASS, "mt-3")}
        data={dailyHitRateSeries}
        index="date"
        categories={CACHE_HIT_RATE_CATEGORIES}
        colors={["cyan"]}
        valueFormatter={formatCacheHitRateTick}
        customTooltip={CacheHitRateTooltip}
        connectNulls={false}
        showDots={true}
        showLegend={false}
      />
    );
  }

  return (
    <Panel
      icon={Database}
      title={t("activityMetrics.panels.promptCaching")}
      subtitle={cacheView === "hit_rate" ? t("activityMetrics.panels.cacheHitRateFormula") : undefined}
      action={
        <div className="flex flex-wrap items-center justify-end gap-2">
          <SeriesKey
            categories={cacheView === "tokens" ? CACHE_CATEGORIES : CACHE_HIT_RATE_CATEGORIES}
            colors={cacheView === "tokens" ? ["cyan", "purple"] : ["cyan"]}
          />
          <Segmented
            label={t("activityMetrics.panels.cacheViewLabel")}
            value={cacheView}
            options={viewOptions}
            onChange={setCacheView}
          />
        </div>
      }
    >
      <div className="flex flex-wrap gap-x-4 gap-y-0.5 text-xs tabular-nums text-muted-foreground">
        <p>
          {t("activityMetrics.panels.cacheRead", {
            tokens: metrics.total_cache_read_input_tokens?.toLocaleString() || 0,
          })}
        </p>
        <p>
          {t("activityMetrics.panels.cacheCreation", {
            tokens: metrics.total_cache_creation_input_tokens?.toLocaleString() || 0,
          })}
        </p>
        <p>
          {t("activityMetrics.panels.cacheHitRate", {
            rate: formatCacheHitRate(overallHitRate, noDataLabel),
          })}
        </p>
      </div>
      {chartContent}
    </Panel>
  );
};
