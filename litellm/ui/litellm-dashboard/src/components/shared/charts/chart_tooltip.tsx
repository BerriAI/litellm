"use client";

import { currencySymbol } from "@/i18n/formats";
import * as React from "react";
import type { ParseKeys } from "i18next";
import { useTranslation } from "react-i18next";
import type { TooltipContentProps, TooltipValueType } from "recharts";

import i18n from "@/i18n/i18n";

export type ChartTooltipProps = Pick<
  TooltipContentProps<TooltipValueType, string | number>,
  "active" | "payload" | "label"
>;

export type ChartTooltipComponent = React.ComponentType<ChartTooltipProps>;

const METRIC_LABELS = new Map<string, ParseKeys>([
  ["metrics.spend", "activityMetrics.series.spend"],
  ["metrics.prompt_tokens", "activityMetrics.series.promptTokens"],
  ["metrics.completion_tokens", "activityMetrics.series.completionTokens"],
  ["metrics.total_tokens", "activityMetrics.series.totalTokens"],
  ["metrics.api_requests", "activityMetrics.series.apiRequests"],
  ["metrics.successful_requests", "activityMetrics.series.successfulRequests"],
  ["metrics.failed_requests", "activityMetrics.series.failedRequests"],
  ["metrics.avg_response_time_ms", "activityMetrics.series.avgResponseTimeMs"],
  ["metrics.cache_read_input_tokens", "activityMetrics.series.cacheReadInputTokens"],
  ["metrics.cache_creation_input_tokens", "activityMetrics.series.cacheCreationInputTokens"],
]);

export const formatCategoryName = (name: string, t = i18n.t): string => {
  const label = METRIC_LABELS.get(name);
  if (label) return t(label);
  return name
    .replace("metrics.", "")
    .replace(/_/g, " ")
    .split(" ")
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(" ");
};

export const ValueTooltip = ({
  active,
  payload,
  label,
  valueFormatter,
}: ChartTooltipProps & { valueFormatter?: (value: number) => string }) => {
  if (!active || !payload || payload.length === 0) return null;

  const formatValue = (value: unknown): string => {
    if (typeof value === "number") return valueFormatter ? valueFormatter(value) : value.toLocaleString();
    return value == null ? "" : String(value);
  };

  return (
    <div className="min-w-32 rounded-lg border border-border/50 bg-background px-2.5 py-1.5 text-xs shadow-xl">
      {label != null && <p className="mb-1.5 font-medium text-foreground">{String(label)}</p>}
      <div className="grid gap-1.5">
        {payload.map((item, idx) => (
          <div
            key={String(item.dataKey ?? item.name ?? idx)}
            className="flex w-full items-center justify-between gap-4"
          >
            <div className="flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 shrink-0 rounded-[2px]" style={{ backgroundColor: item.color }} />
              <span className="text-muted-foreground">{String(item.name ?? item.dataKey ?? "")}</span>
            </div>
            <span className="font-mono font-medium tabular-nums text-foreground">{formatValue(item.value)}</span>
          </div>
        ))}
      </div>
    </div>
  );
};

const rawMetricValue = (row: unknown, dataKey: string): number | undefined => {
  if (typeof row !== "object" || row === null || !("metrics" in row)) return undefined;
  const metrics = (row as { metrics: unknown }).metrics;
  if (typeof metrics !== "object" || metrics === null) return undefined;
  const metricKey = dataKey.substring(dataKey.indexOf(".") + 1);
  const value = (metrics as Record<string, unknown>)[metricKey];
  return typeof value === "number" ? value : undefined;
};

const formatMetricValue = (rawValue: number | undefined, isSpend: boolean): string => {
  if (rawValue === undefined) return i18n.t("shared.charts.chartTooltip.notAvailable");
  if (isSpend)
    return `${currencySymbol()}${rawValue.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  return rawValue.toLocaleString();
};

export const CustomTooltip = ({ active, payload, label }: ChartTooltipProps) => {
  const { t } = useTranslation();
  if (!active || !payload || payload.length === 0) return null;

  return (
    <div className="w-56 rounded-lg border border-border/50 bg-background p-2 text-xs shadow-xl">
      <p className="font-medium text-foreground">{label == null ? "" : String(label)}</p>
      {payload.map((item) => {
        const dataKey = item.dataKey?.toString();
        if (!dataKey || !item.payload) return null;

        const formattedValue = formatMetricValue(rawMetricValue(item.payload, dataKey), dataKey.includes("spend"));

        return (
          <div key={dataKey} className="flex items-center justify-between space-x-4">
            <div className="flex items-center space-x-2">
              <span
                className="h-2 w-2 shrink-0 rounded-full ring-2 ring-white drop-shadow-md"
                style={{ backgroundColor: item.color }}
              />
              <p className="font-medium text-muted-foreground">{formatCategoryName(dataKey, t)}</p>
            </div>
            <p className="font-medium text-foreground">{formattedValue}</p>
          </div>
        );
      })}
    </div>
  );
};
