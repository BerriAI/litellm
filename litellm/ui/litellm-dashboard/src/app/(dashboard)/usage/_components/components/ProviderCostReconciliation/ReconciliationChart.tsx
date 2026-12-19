"use client";

import { Bar, BarChart, CartesianGrid, Cell, ComposedChart, Line, ReferenceLine, XAxis, YAxis } from "recharts";
import { useTranslation } from "react-i18next";
import {
  type ChartConfig,
  ChartContainer,
  ChartLegend,
  ChartLegendContent,
  ChartTooltip,
  ChartTooltipContent,
} from "@/components/ui/chart";
import { CAPTURE_RATE_PROVIDER_NAMES, formatUsd, type CaptureRateProvider, type DailyChartRow } from "./captureRate";

const PROVIDER_COLORS: Record<CaptureRateProvider, string> = {
  openai: "#bfdbfe",
  bedrock: "#2563eb",
  azure: "#60a5fa",
  vertex_ai: "#1e3a8a",
  anthropic: "#93c5fd",
};
const BILLED_COLOR = "#f59e0b";
const TRACKED_MORE_COLOR = "#16a34a";
const BILLED_MORE_COLOR = "#dc2626";
const PENDING_OPACITY = 0.35;

const shortDay = (day: string): string =>
  new Date(`${day}T00:00:00Z`).toLocaleDateString("en-US", { month: "short", day: "numeric", timeZone: "UTC" });
const compactUsd = (value: number): string =>
  `${value < 0 ? "-" : ""}$${Intl.NumberFormat("en-US", { notation: "compact" }).format(Math.abs(value))}`;

export function ReconciliationChart({
  rows,
  providers,
}: {
  rows: readonly DailyChartRow[];
  providers: readonly CaptureRateProvider[];
}) {
  const { t } = useTranslation();
  const config = {
    billed: { label: t("spendCaptureRate.chart.billed"), color: BILLED_COLOR },
    difference: { label: t("spendCaptureRate.chart.difference") },
    ...Object.fromEntries(
      providers.map((provider) => [
        provider,
        {
          label: t("spendCaptureRate.chart.tracked", { provider: CAPTURE_RATE_PROVIDER_NAMES[provider] }),
          color: PROVIDER_COLORS[provider],
        },
      ]),
    ),
  } satisfies ChartConfig;
  const data = [...rows];
  const tooltip = (
    <ChartTooltip
      content={
        <ChartTooltipContent
          className="min-w-48"
          labelFormatter={(_label, payload) => shortDay(String(payload?.[0]?.payload?.date ?? ""))}
          formatter={(value, name) => (
            <div className="flex w-full items-center justify-between gap-3">
              <span className="text-muted-foreground">{config[name as keyof typeof config]?.label ?? name}</span>
              <span className="font-medium tabular-nums">{`${Number(value) < 0 ? "-" : ""}${formatUsd(Math.abs(Number(value)))}`}</span>
            </div>
          )}
        />
      }
    />
  );

  return (
    <div className="space-y-2">
      <ChartContainer config={config} className="aspect-auto h-[280px] w-full">
        <ComposedChart data={data} margin={{ left: 8, right: 8 }} barCategoryGap="15%" syncId="reconciliation">
          <CartesianGrid vertical={false} />
          <XAxis dataKey="date" hide />
          <YAxis tickLine={false} axisLine={false} width={56} tickFormatter={(value) => compactUsd(Number(value))} />
          {tooltip}
          <ChartLegend verticalAlign="top" content={<ChartLegendContent />} />
          {providers.map((provider) => (
            <Bar key={provider} dataKey={provider} stackId="tracked" fill={PROVIDER_COLORS[provider]}>
              {data.map((row) => (
                <Cell key={row.date} fillOpacity={row.pending ? PENDING_OPACITY : 1} />
              ))}
            </Bar>
          ))}
          <Line dataKey="billed" stroke={BILLED_COLOR} strokeWidth={2} dot={{ r: 2 }} isAnimationActive={false} />
        </ComposedChart>
      </ChartContainer>
      <ChartContainer config={config} className="aspect-auto h-[140px] w-full">
        <BarChart data={data} margin={{ left: 8, right: 8 }} barCategoryGap="15%" syncId="reconciliation">
          <CartesianGrid vertical={false} />
          <XAxis
            dataKey="date"
            tickLine={false}
            axisLine={false}
            minTickGap={32}
            tickFormatter={(value) => shortDay(String(value))}
          />
          <YAxis tickLine={false} axisLine={false} width={56} tickFormatter={(value) => compactUsd(Number(value))} />
          <ReferenceLine y={0} stroke="var(--border)" />
          {tooltip}
          <Bar dataKey="difference">
            {data.map((row) => (
              <Cell key={row.date} fill={(row.difference ?? 0) > 0 ? BILLED_MORE_COLOR : TRACKED_MORE_COLOR} />
            ))}
          </Bar>
        </BarChart>
      </ChartContainer>
      <p className="text-xs text-muted-foreground">{t("spendCaptureRate.chart.differenceNote")}</p>
    </div>
  );
}
