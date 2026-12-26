"use client";

import { parseAsStringLiteral, useQueryState } from "nuqs";
import React, { useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";

import { AreaChart, BarChart, CustomLegend, DonutChart, SEQUENTIAL_COLOR_RAMP } from "@/components/shared/charts";
import AdvancedDatePicker from "@/components/shared/advanced_date_picker";
import { Card, CardAction, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import useCan from "@/app/(dashboard)/hooks/useCan";
import { getToolSpend, ToolSpendResponse } from "@/components/networking";
import {
  buildDailyToolSeries,
  formatRangeLabel,
  localIsoDay,
  MAX_POINTS_WITH_DOTS,
  SAVINGS_COLORS,
  SAVINGS_DRIVERS,
  SAVINGS_SERIES,
  SavingsAccumulation,
  SavingsPoint,
  savingsSeriesOf,
  shortDate,
  sumOverDays,
  toCumulative,
  topToolsBySpend,
  usd,
  withStartAnchor,
} from "./costOptimizationUtils";
import SavingsTiles from "@/components/shared/SavingsTiles";
import { DailyActivityRange } from "./useDailyActivityRange";

interface UsageTabProps {
  accessToken: string | null;
  activity: DailyActivityRange;
}

const EMPTY_TOOL_SPEND: ToolSpendResponse = {
  by_tool: [],
  daily: [],
  start_date: null,
  end_date: null,
};

const isoDay = (d: Date): string => d.toISOString().slice(0, 10);

const SAVINGS_VIEWS: readonly SavingsAccumulation[] = ["cumulative", "per-interval"];
const savingsViewParser = parseAsStringLiteral(SAVINGS_VIEWS).withDefault("cumulative");

const UsageTab: React.FC<UsageTabProps> = ({ accessToken, activity }) => {
  const { t, i18n } = useTranslation();
  const { dateValue, onDateChange, results, loading } = activity;

  const startTime = dateValue.from ?? null;
  const endTime = dateValue.to ?? null;

  const canViewProxyWideCostData = useCan("viewProxyWideCostData");
  const toolSpendEnabled = canViewProxyWideCostData && !!accessToken && !!startTime && !!endTime;
  const rangeKey = startTime && endTime ? `${isoDay(startTime)}|${isoDay(endTime)}` : "";
  const [toolSpendState, setToolSpendState] = useState<{ key: string; data: ToolSpendResponse } | null>(null);

  useEffect(() => {
    if (!canViewProxyWideCostData || !accessToken || !startTime || !endTime) return;
    let cancelled = false;
    getToolSpend(accessToken, isoDay(startTime), isoDay(endTime))
      .then((res) => {
        if (!cancelled) setToolSpendState({ key: rangeKey, data: res });
      })
      .catch(() => {
        if (!cancelled) setToolSpendState({ key: rangeKey, data: EMPTY_TOOL_SPEND });
      });
    return () => {
      cancelled = true;
    };
  }, [canViewProxyWideCostData, accessToken, startTime, endTime, rangeKey]);

  const toolSpend = toolSpendState?.key === rangeKey ? toolSpendState.data : null;
  const toolSpendLoading = toolSpendEnabled && toolSpend === null;

  const [accumulation, setAccumulation] = useQueryState("savings", savingsViewParser);

  const perInterval = useMemo<SavingsPoint[]>(() => savingsSeriesOf(results, i18n.language), [results, i18n.language]);

  // Cumulative anchors on a synthetic $0 point at the range start so a short
  // range (down to a single day) rises from zero instead of floating as one dot.
  const overTime = useMemo(() => {
    if (accumulation !== "cumulative") return perInterval;
    const startLabel = startTime ? shortDate(localIsoDay(startTime), i18n.language) : "";
    return withStartAnchor(toCumulative(perInterval), startLabel);
  }, [accumulation, perInterval, startTime, i18n.language]);

  const intervalLabel = t("costOptimization.usage.perDay");
  const savingsLabels = {
    Compression: t("costOptimization.usage.savings.drivers.compression"),
    "Prompt caching": t("costOptimization.usage.savings.drivers.promptCaching"),
    "Auto-router": t("costOptimization.usage.savings.drivers.autoRouter"),
  };
  const rangeLabel = formatRangeLabel(startTime ?? undefined, endTime ?? undefined, i18n.language);
  const savingsSubtitle = [
    accumulation === "cumulative"
      ? t("costOptimization.usage.savings.runningTotal")
      : t("costOptimization.usage.savings.savedPerInterval", { interval: intervalLabel.toLowerCase() }),
    rangeLabel && t("costOptimization.usage.savings.rangeUtc", { range: rangeLabel }),
  ]
    .filter(Boolean)
    .join(" \u00b7 ");

  // A driver can come out negative (auto-router pays a cold-cache write on every
  // model switch), and a negative slice has no meaning in a donut, so only drivers
  // that actually saved are plotted; the range total keeps the signed truth.
  const byDriver = useMemo(
    () =>
      SAVINGS_DRIVERS.map(({ name, color, of }) => ({
        driver: name,
        color,
        usd: sumOverDays(results, of),
      })).filter((d) => d.usd > 0),
    [results],
  );
  const plottedDriverTotal = useMemo(() => byDriver.reduce((sum, d) => sum + d.usd, 0), [byDriver]);
  const donutHasOverlap = useMemo(
    () =>
      byDriver.some((d) => d.driver === "Prompt caching") &&
      byDriver.some((d) => d.driver === "Auto-router"),
    [byDriver],
  );

  const topTools = useMemo(() => topToolsBySpend(toolSpend?.by_tool ?? []), [toolSpend]);
  const topToolNames = useMemo(() => topTools.map((t) => t.tool_name), [topTools]);
  const topToolsChart = useMemo<Record<string, string | number>[]>(
    () => topTools.map((t) => ({ tool_name: t.tool_name, spend: t.spend })),
    [topTools],
  );
  const dailyToolSeries = useMemo(
    () =>
      buildDailyToolSeries(toolSpend?.daily ?? [], topToolNames).map((point) => ({
        ...point,
        date: shortDate(String(point.date), i18n.language),
      })),
    [toolSpend, topToolNames, i18n.language],
  );
  const toolColors = useMemo(() => SEQUENTIAL_COLOR_RAMP.slice(0, Math.max(topToolNames.length, 1)), [topToolNames]);

  return (
    <div className="w-full space-y-6">
      <div className="flex flex-wrap items-center justify-end gap-4">
        <span className="text-sm text-muted-foreground">{t("costOptimization.usage.bucketedByUtcDay")}</span>
        <AdvancedDatePicker value={dateValue} onValueChange={onDateChange} />
      </div>

      <SavingsTiles results={results} isLoading={loading} />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          {/* CardHeader's own slots rather than hand-rolled rows: the action column is
              sized to its content and the title column takes the rest, so the subtitle
              never competes with the controls for width and neither moves when it grows.
              The controls wrap within their column instead of pushing past the card */}
          <CardHeader>
            <CardTitle>{t("costOptimization.usage.savings.title")}</CardTitle>
            <CardDescription>{savingsSubtitle}</CardDescription>
            <CardAction className="flex flex-wrap items-center justify-end gap-x-4 gap-y-2">
              <CustomLegend categories={SAVINGS_SERIES} categoryLabels={savingsLabels} colors={SAVINGS_COLORS} />
              <Tabs
                value={accumulation}
                onValueChange={(value) =>
                  void setAccumulation(value === "per-interval" ? "per-interval" : "cumulative")
                }
              >
                <TabsList>
                  <TabsTrigger value="cumulative">{t("costOptimization.usage.savings.cumulative")}</TabsTrigger>
                  <TabsTrigger value="per-interval">{intervalLabel}</TabsTrigger>
                </TabsList>
              </Tabs>
            </CardAction>
          </CardHeader>
          <CardContent>
            {accumulation === "cumulative" ? (
              <AreaChart
                data={overTime}
                index="date"
                categories={SAVINGS_SERIES}
                categoryLabels={savingsLabels}
                colors={SAVINGS_COLORS}
                valueFormatter={usd}
                showLegend={false}
                showDots={overTime.length <= MAX_POINTS_WITH_DOTS}
              />
            ) : (
              // Not stacked: a driver can be negative once a model switch is charged
              // for its cold cache, and stacking would draw that segment below the axis
              // while the remaining bar still read as the day's total
              <BarChart
                data={overTime}
                index="date"
                categories={SAVINGS_SERIES}
                categoryLabels={savingsLabels}
                colors={SAVINGS_COLORS}
                valueFormatter={usd}
                showLegend={false}
              />
            )}
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>{t("costOptimization.usage.savingsByDriver")}</CardTitle>
          </CardHeader>
          <CardContent>
            <DonutChart
              className="h-80"
              data={byDriver.map((driver) => ({ ...driver, driver: savingsLabels[driver.driver] }))}
              index="driver"
              category="usd"
              colors={byDriver.map((d) => d.color)}
              valueFormatter={usd}
              showLabel={!donutHasOverlap}
              label={donutHasOverlap ? undefined : usd(plottedDriverTotal)}
            />
          </CardContent>
        </Card>
      </div>

      {canViewProxyWideCostData && (
        <Card>
          <CardHeader>
            <CardTitle>{t("costOptimization.usage.toolSpend.title")}</CardTitle>
            <p className="text-sm text-muted-foreground">{t("costOptimization.usage.toolSpend.description")}</p>
          </CardHeader>
          <CardContent>
            {topTools.length === 0 ? (
              <p className="py-8 text-center text-sm text-muted-foreground">
                {toolSpendLoading
                  ? t("costOptimization.usage.toolSpend.loading")
                  : t("costOptimization.usage.toolSpend.empty")}
              </p>
            ) : (
              <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
                <div>
                  <p className="mb-2 text-sm font-medium text-muted-foreground">
                    {t("costOptimization.usage.toolSpend.totalByTool")}
                  </p>
                  <BarChart
                    data={topToolsChart}
                    index="tool_name"
                    categories={["spend"]}
                    categoryLabels={{ spend: t("activityMetrics.series.spend") }}
                    colors={toolColors}
                    colorByDatum
                    layout="vertical"
                    yAxisWidth={140}
                    maxBarSize={64}
                    showLegend={false}
                    valueFormatter={usd}
                  />
                </div>
                <div>
                  <p className="mb-2 text-sm font-medium text-muted-foreground">
                    {t("costOptimization.usage.toolSpend.dailyByTool")}
                  </p>
                  <CustomLegend categories={topToolNames} colors={toolColors} />
                  <BarChart
                    data={dailyToolSeries}
                    index="date"
                    categories={topToolNames}
                    colors={toolColors}
                    stack
                    maxBarSize={64}
                    valueFormatter={usd}
                    showLegend={false}
                  />
                </div>
              </div>
            )}
          </CardContent>
        </Card>
      )}
    </div>
  );
};

export default UsageTab;
