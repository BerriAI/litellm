"use client";

import * as React from "react";
import { Bar, BarChart, CartesianGrid, XAxis, YAxis } from "recharts";
import { type ChartConfig, ChartContainer, ChartTooltip, ChartTooltipContent } from "@/components/ui/chart";
import i18n from "@/i18n/i18n";
import { cn } from "@/lib/cva.config";

const LOG_SCALE_DOMAIN: [number, "auto"] = [1, "auto"];
const LINEAR_SCALE_DOMAIN: [number, "auto"] = [0, "auto"];

export const STACKED_USAGE_PALETTE = [
  "#ec4899",
  "#a855f7",
  "#f59e0b",
  "#3b82f6",
  "#10b981",
  "#ef4444",
  "#14b8a6",
  "#84cc16",
  "#6366f1",
  "#f97316",
] as const;

export const stackedUsageColor = (index: number) => STACKED_USAGE_PALETTE[index % STACKED_USAGE_PALETTE.length];

export type StackedUsageScale = "linear" | "log";

export interface StackedUsageComparison {
  dataKey: string;
  counterfactualLabel: string;
  actualLabel: string;
  savedLabel: string;
  savingsFor: (xValue: string) => number | undefined;
}

export interface StackedUsageChartProps {
  data: readonly Record<string, unknown>[];
  /** Series keys, bottom of the stack first. */
  series: readonly string[];
  /** Display names for `series`, same order; defaults to the keys. */
  labels?: readonly string[];
  /** Overrides the palette per series, e.g. to grey out an "Other" bucket. */
  colors?: readonly string[];
  xKey: string;
  /** Turns an `xKey` value into its tick and tooltip text, e.g. an ISO date into "Oct 3". */
  xLabel?: (value: string) => string;
  format: (value: number) => string;
  /** Appended to the tooltip header as "· Total …" for the hovered bucket, looked up by its `xKey` value. */
  totalFor?: (xValue: string) => number | undefined;
  totalLabel?: string;
  scale?: StackedUsageScale;
  comparison?: StackedUsageComparison;
  className?: string;
}

interface GhostBarShapeProps {
  x?: number;
  y?: number;
  width?: number;
  height?: number;
}

function DashedGhostBar({ x = 0, y = 0, width = 0, height = 0 }: GhostBarShapeProps) {
  if (height <= 0 || width <= 0) return null;
  const inset = 0.75;
  const bx = x + inset;
  const by = y + inset;
  const bw = Math.max(0, width - inset * 2);
  const bh = Math.max(0, height - inset);
  const r = Math.min(3, bw / 2, bh);
  const outline = `M ${bx} ${by + bh} L ${bx} ${by + r} Q ${bx} ${by} ${bx + r} ${by} L ${bx + bw - r} ${by} Q ${bx + bw} ${by} ${bx + bw} ${by + r} L ${bx + bw} ${by + bh}`;
  const fillPath = `${outline} Z`;
  return (
    <g data-slot="comparison-ghost-bar">
      <path d={fillPath} className="fill-slate-100/80 dark:fill-slate-800/40" />
      <path
        d={outline}
        fill="none"
        strokeWidth={1.5}
        strokeDasharray="4 3"
        className="stroke-slate-400 dark:stroke-slate-500"
      />
    </g>
  );
}

function formatSignedValue(value: number, format: (amount: number) => string): string {
  if (value < 0) return `-${format(Math.abs(value))}`;
  return format(value);
}

function savingsColorClass(savings: number): string {
  if (savings > 0) return "text-emerald-600 dark:text-emerald-400";
  if (savings < 0) return "text-destructive";
  return "text-muted-foreground";
}

export function StackedUsageComparisonSummary({
  actual,
  savings,
  actualLabel,
  counterfactualLabel,
  savedLabel,
  format,
}: {
  actual: number;
  savings: number;
  actualLabel: string;
  counterfactualLabel: string;
  savedLabel: string;
  format: (value: number) => string;
}) {
  const counterfactual = actual + savings;
  const savedColorClass = savingsColorClass(savings);

  return (
    <div data-slot="comparison-tooltip-summary" className="mt-1 grid gap-1 border-t border-border/60 pt-1.5">
      <div className="flex items-center justify-between gap-4">
        <span className="text-muted-foreground">{actualLabel}</span>
        <span className="font-medium tabular-nums text-foreground">{format(actual)}</span>
      </div>
      <div className="flex items-center justify-between gap-4">
        <span className="text-muted-foreground">{counterfactualLabel}</span>
        <span className="font-medium tabular-nums text-muted-foreground">{format(counterfactual)}</span>
      </div>
      <div className="flex items-center justify-between gap-4">
        <span className="text-muted-foreground">{savedLabel}</span>
        <span className={cn("font-medium tabular-nums", savedColorClass)}>{formatSignedValue(savings, format)}</span>
      </div>
    </div>
  );
}

/**
 * One tooltip row: the default swatch layout, but the value goes through `format` and is held apart
 * from long series names. Zero rows render nothing, so a day lists only what it actually used.
 */
export function StackedUsageTooltipRow({
  value,
  name,
  color,
  format,
}: {
  value: number;
  name: string;
  color: string | undefined;
  format: (value: number) => string;
}) {
  if (value === 0) return null;
  return (
    <div className="flex w-full items-center gap-2">
      <span className="size-2.5 shrink-0 rounded-[2px]" style={{ backgroundColor: color }} />
      <span className="min-w-0 flex-1 truncate text-muted-foreground">{name}</span>
      <span className="ml-3 font-medium tabular-nums text-foreground">{format(value)}</span>
    </div>
  );
}

export interface StackedUsageTooltipPayloadEntry {
  dataKey?: unknown;
  value?: unknown;
  color?: string;
  payload?: Record<string, unknown>;
}

export function StackedUsageComparisonTooltip({
  active,
  payload,
  xKey,
  xLabel,
  series,
  labels,
  format,
  totalFor,
  comparison,
}: {
  active?: boolean;
  payload?: ReadonlyArray<StackedUsageTooltipPayloadEntry>;
  xKey: string;
  xLabel: (value: string) => string;
  series: readonly string[];
  labels?: readonly string[];
  format: (value: number) => string;
  totalFor?: (xValue: string) => number | undefined;
  comparison: StackedUsageComparison;
}) {
  if (!active || !payload?.length) return null;
  const xValue = String(payload[0]?.payload?.[xKey] ?? "");
  const actual = totalFor?.(xValue);
  const savings = comparison.savingsFor(xValue);
  const modelRows = payload.filter((item) => String(item.dataKey) !== comparison.dataKey);
  const nameOf = (index: number) => labels?.[index] ?? series[index];

  return (
    <div className="grid min-w-52 items-start gap-1.5 rounded-lg border border-border/50 bg-background px-2.5 py-1.5 text-xs shadow-xl">
      <div className="font-medium">{xLabel(xValue)}</div>
      <div className="grid gap-1.5">
        {modelRows.map((item) => {
          const key = String(item.dataKey ?? "");
          const idx = series.indexOf(key);
          return (
            <StackedUsageTooltipRow
              key={key}
              value={Number(item.value ?? 0)}
              name={idx >= 0 ? nameOf(idx) : key}
              color={item.color}
              format={format}
            />
          );
        })}
      </div>
      {actual !== undefined && savings !== undefined && (
        <StackedUsageComparisonSummary
          actual={actual}
          savings={savings}
          actualLabel={comparison.actualLabel}
          counterfactualLabel={comparison.counterfactualLabel}
          savedLabel={comparison.savedLabel}
          format={format}
        />
      )}
    </div>
  );
}

/** Daily usage stacked by series, with a tooltip listing each series and the bucket total. */
export function StackedUsageChart({
  data,
  series,
  labels,
  colors,
  xKey,
  xLabel = String,
  format,
  totalFor,
  totalLabel = i18n.t("shared.charts.stackedUsageChart.total"),
  scale = "linear",
  comparison,
  className,
}: StackedUsageChartProps) {
  const fill = (index: number) => colors?.[index] ?? stackedUsageColor(index);
  const nameOf = (index: number) => labels?.[index] ?? series[index];
  const config = Object.fromEntries(
    series.map((key, index) => [key, { label: nameOf(index), color: fill(index) }]),
  ) satisfies ChartConfig;
  const tooltipHeader = (_label: unknown, payload: readonly { payload?: Record<string, unknown> }[]) => {
    const xValue = String(payload?.[0]?.payload?.[xKey] ?? "");
    const total = totalFor?.(xValue);
    return total === undefined ? xLabel(xValue) : `${xLabel(xValue)} · ${totalLabel} ${format(total)}`;
  };

  const renderComparisonTooltip = (tooltipProps: {
    active?: boolean;
    payload?: ReadonlyArray<StackedUsageTooltipPayloadEntry>;
  }) => {
    if (!comparison) return null;
    return (
      <StackedUsageComparisonTooltip
        active={tooltipProps.active}
        payload={tooltipProps.payload}
        xKey={xKey}
        xLabel={xLabel}
        series={series}
        labels={labels}
        format={format}
        totalFor={totalFor}
        comparison={comparison}
      />
    );
  };

  return (
    <ChartContainer config={config} className={cn("aspect-auto h-[380px] w-full", className)}>
      <BarChart data={[...data]} margin={{ left: 8, right: 8 }} barCategoryGap="15%" maxBarSize={64}>
        <CartesianGrid vertical={false} />
        <XAxis
          dataKey={xKey}
          tickLine={false}
          axisLine={false}
          minTickGap={48}
          tickFormatter={(value) => xLabel(String(value))}
        />
        <YAxis
          scale={scale}
          domain={scale === "log" ? LOG_SCALE_DOMAIN : LINEAR_SCALE_DOMAIN}
          allowDataOverflow
          tickLine={false}
          axisLine={false}
          tickFormatter={(value) => format(Number(value))}
        />
        <ChartTooltip
          content={
            comparison ? (
              renderComparisonTooltip
            ) : (
              <ChartTooltipContent
                className="min-w-48"
                labelFormatter={tooltipHeader}
                formatter={(value, _name, item) => (
                  <StackedUsageTooltipRow
                    value={Number(value)}
                    name={nameOf(series.indexOf(String(item.dataKey)))}
                    color={item.color}
                    format={format}
                  />
                )}
              />
            )
          }
        />
        {series.map((key, index) => (
          <Bar
            key={key}
            dataKey={key}
            name={nameOf(index)}
            stackId="usage"
            fill={fill(index)}
            isAnimationActive={false}
          />
        ))}
        {comparison && (
          <Bar
            dataKey={comparison.dataKey}
            name={comparison.counterfactualLabel}
            stackId="usage"
            fill="transparent"
            isAnimationActive={false}
            shape={DashedGhostBar}
          />
        )}
      </BarChart>
    </ChartContainer>
  );
}
