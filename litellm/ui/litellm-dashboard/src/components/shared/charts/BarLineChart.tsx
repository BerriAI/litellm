"use client";

import type { ReactNode } from "react";
import { Bar, CartesianGrid, ComposedChart, LabelList, Line, XAxis, YAxis } from "recharts";
import { type ChartConfig, ChartContainer, ChartTooltip, ChartTooltipContent } from "@/components/ui/chart";
import { cn } from "@/lib/cva.config";
import { evenTicks } from "./axisScale";
import { StackedUsageTooltipRow } from "./StackedUsageChart";

export interface BarLineSeries {
  key: string;
  label: string;
  color: string;
  format: (value: number) => string;
}

export interface BarLineChartProps<TDatum extends Record<string, unknown>> {
  data: readonly TDatum[];
  xKey: string;
  bar: BarLineSeries;
  line?: BarLineSeries;
  note?: ReactNode;
  className?: string;
}

const numbersOf = (data: readonly Record<string, unknown>[], key: string): number[] =>
  data.map((row) => row[key]).filter((value): value is number => typeof value === "number");

const marker = (r: number, fill: string) => ({ r, fill, stroke: "var(--card)", strokeWidth: 2 }) as const;

export function BarLineChart<TDatum extends Record<string, unknown>>({
  data,
  xKey,
  bar,
  line,
  note,
  className,
}: BarLineChartProps<TDatum>) {
  const series = line ? [bar, line] : [bar];
  const config = Object.fromEntries(
    series.map(({ key, label, color }) => [key, { label, color }]),
  ) satisfies ChartConfig;
  const barTicks = evenTicks(numbersOf(data, bar.key));
  const lineTicks = line ? evenTicks(numbersOf(data, line.key), 4, true) : [];

  return (
    <figure className="min-w-0">
      <figcaption className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 text-xs text-muted-foreground">
        <span className="flex flex-wrap items-center gap-x-4 gap-y-1">
          <span className="inline-flex items-center gap-1.5">
            <span aria-hidden="true" className="size-2.5 rounded-[2px]" style={{ backgroundColor: bar.color }} />
            {bar.label}
          </span>
          {line && (
            <span className="inline-flex items-center gap-1.5">
              <span aria-hidden="true" className="h-0.5 w-4 rounded-full" style={{ backgroundColor: line.color }} />
              {line.label}
            </span>
          )}
        </span>
        {note && <span>{note}</span>}
      </figcaption>
      <ChartContainer config={config} className={cn("mt-3 aspect-auto h-64 w-full", className)}>
        <ComposedChart data={[...data]} margin={{ top: 8, right: line ? 0 : 8, bottom: 0, left: 0 }}>
          <CartesianGrid yAxisId="bar" vertical={false} strokeDasharray="4 4" />
          <XAxis dataKey={xKey} tickLine={false} axisLine={false} tickMargin={8} />
          <YAxis
            yAxisId="bar"
            width={48}
            ticks={barTicks}
            domain={[0, barTicks.at(-1) ?? 0]}
            tickLine={false}
            axisLine={false}
            tickFormatter={bar.format}
          />
          {line && (
            <YAxis
              yAxisId="line"
              orientation="right"
              width={40}
              ticks={lineTicks}
              domain={[0, lineTicks.at(-1) ?? 0]}
              tickLine={false}
              axisLine={false}
              tickFormatter={line.format}
            />
          )}
          <ChartTooltip
            content={
              <ChartTooltipContent
                className="min-w-40"
                labelFormatter={(_label, payload) => String(payload?.[0]?.payload?.[xKey] ?? "")}
                formatter={(value, _name, item) => {
                  const match = series.find(({ key }) => key === item.dataKey) ?? bar;
                  return (
                    <StackedUsageTooltipRow
                      value={Number(value)}
                      name={match.label}
                      color={match.color}
                      format={match.format}
                    />
                  );
                }}
              />
            }
          />
          <Bar
            yAxisId="bar"
            dataKey={bar.key}
            name={bar.label}
            fill={bar.color}
            radius={[4, 4, 0, 0]}
            maxBarSize={48}
            isAnimationActive={false}
          />
          {line && (
            <Line
              yAxisId="line"
              dataKey={line.key}
              name={line.label}
              type="linear"
              stroke={line.color}
              strokeWidth={2}
              dot={marker(4, line.color)}
              activeDot={marker(5, line.color)}
              connectNulls
              isAnimationActive={false}
            >
              <LabelList
                dataKey={line.key}
                position="top"
                offset={10}
                formatter={(value: unknown) => (typeof value === "number" ? line.format(value) : "")}
                className="text-[13px] font-semibold tabular-nums"
                fill={line.color}
                stroke="var(--card)"
                strokeWidth={4}
                style={{ paintOrder: "stroke" }}
              />
            </Line>
          )}
        </ComposedChart>
      </ChartContainer>
    </figure>
  );
}
