"use client";

import { type ReactNode, type Ref, useState } from "react";
import { useTranslation } from "react-i18next";
import { providerForModel } from "@/app/(dashboard)/usage/_components/components/overview/modelProvider";
import { Segmented } from "@/app/(dashboard)/usage/_components/components/overview/Primitives";
import { ProviderLogo } from "@/components/molecules/models/ProviderLogo";
import { StackedUsageChart } from "@/components/shared/charts";
import { cn } from "@/lib/cva.config";
import { type ActivityBreakdown, activityBreakdown, type ActivityMetric, OTHER_SERIES } from "./activitySeries";
import { ChartTable, SectionTitle } from "./CardParts";
import { exactUsd, formatCount, wholeUsd } from "./insightsFormat";
import type { ActivityDay, Period } from "./insightsTypes";
import { dayLabel, periodLabel } from "./periods";
import { useTaskLabel } from "./useTaskLabel";

export function ActivityCards({
  name,
  period,
  days,
  selectedTask,
  onSelectTask,
  sectionRef,
}: {
  name: string;
  period: Period;
  days: readonly ActivityDay[] | null;
  selectedTask: string | null;
  onSelectTask: (task: string) => void;
  sectionRef: Ref<HTMLElement>;
}) {
  const { t, i18n } = useTranslation();
  const taskLabel = useTaskLabel();
  const [metric, setMetric] = useState<ActivityMetric>("sessions");
  const title = t("lensSpendInsights.activity.title");
  return (
    <section ref={sectionRef} aria-label={title} className="scroll-mt-4">
      <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-2">
        <div className="flex flex-wrap items-baseline gap-x-2">
          <h2 className="text-lg leading-7 font-bold tracking-tight">{title}</h2>
          <p className="text-sm text-muted-foreground">
            {t("lensSpendInsights.activity.subtitle", { name, period: periodLabel(period, i18n.language, false) })}
          </p>
        </div>
        {days && (
          <Segmented
            label={t("lensSpendInsights.activity.metric")}
            value={metric}
            options={[
              { value: "sessions", label: t("lensSpendInsights.activity.sessions") },
              { value: "spend", label: t("lensSpendInsights.activity.spend") },
            ]}
            onChange={setMetric}
          />
        )}
      </div>
      {days ? (
        <div className="mt-3 grid gap-4 lg:grid-cols-2">
          <ActivityCard
            title={t(`lensSpendInsights.activity.byTask.${metric}`)}
            breakdown={activityBreakdown(days, "byTask", metric)}
            metric={metric}
            nameOf={taskLabel}
            selected={selectedTask}
            onSelect={onSelectTask}
          />
          <ActivityCard
            title={t(`lensSpendInsights.activity.byModel.${metric}`)}
            breakdown={activityBreakdown(days, "byModel", metric)}
            metric={metric}
            nameOf={(key) => (key === OTHER_SERIES ? taskLabel(key) : key)}
            logoOf={(key) => {
              const provider = providerForModel(key);
              return provider && <ProviderLogo provider={provider} className="size-4 shrink-0" />;
            }}
          />
        </div>
      ) : (
        <p className="mt-3 rounded-xl border bg-card px-5 py-10 text-center text-sm text-muted-foreground">
          {t("lensSpendInsights.activity.notConnected")}
        </p>
      )}
    </section>
  );
}

const DIMMED = "color-mix(in oklab, var(--muted-foreground) 22%, var(--card))";

function ActivityCard({
  title,
  breakdown,
  metric,
  nameOf,
  logoOf,
  selected = null,
  onSelect,
}: {
  title: string;
  breakdown: ActivityBreakdown;
  metric: ActivityMetric;
  nameOf: (key: string) => string;
  logoOf?: (key: string) => ReactNode;
  selected?: string | null;
  onSelect?: (key: string) => void;
}) {
  const { t, i18n } = useTranslation();
  const { series, days, total } = breakdown;
  const isSpend = metric === "spend";
  const format = isSpend ? exactUsd : formatCount;
  const focused = series.some(({ key }) => key === selected) ? selected : null;
  const colorOf = (key: string, color: string) => (focused === null || focused === key ? color : DIMMED);
  const totals = new Map(
    days.map((day) => [String(day.date), series.reduce((sum, { key }) => sum + Number(day[key] ?? 0), 0)]),
  );
  return (
    <div className="min-w-0 rounded-xl border bg-card px-5 py-4">
      <div className="mb-3 flex flex-wrap items-baseline justify-between gap-x-4">
        <SectionTitle>{title}</SectionTitle>
        <span className="text-sm text-muted-foreground">
          {isSpend
            ? exactUsd(total)
            : t("lensSpendInsights.teams.sessionCount", { count: total, total: formatCount(total) })}
        </span>
      </div>
      <div aria-hidden="true">
        <StackedUsageChart
          data={days}
          series={series.map(({ key }) => key)}
          labels={series.map(({ key }) => nameOf(key))}
          colors={series.map(({ key, color }) => colorOf(key, color))}
          xKey="date"
          xLabel={(day) => dayLabel(day, i18n.language)}
          format={isSpend ? wholeUsd : format}
          allowDecimals={isSpend}
          yAxisWidth={isSpend ? 52 : 28}
          evenXTicks
          totalFor={(day) => totals.get(day)}
          className="-ml-2 h-52"
        />
      </div>
      <ChartTable
        caption={title}
        columns={[t("lensSpendInsights.activity.day"), ...series.map(({ key }) => nameOf(key))]}
        rows={days.map((day) => [
          dayLabel(String(day.date), i18n.language),
          ...series.map(({ key }) => format(Number(day[key] ?? 0))),
        ])}
      />
      <ul className="-mx-2 mt-2 grid gap-x-4 sm:grid-cols-2">
        {series.map(({ key, total: value, color }) => {
          const cells = (
            <>
              <span
                aria-hidden="true"
                className="size-3 shrink-0 rounded-[2px]"
                style={{ backgroundColor: colorOf(key, color) }}
              />
              {logoOf?.(key)}
              <span className="min-w-0 flex-1 truncate" title={nameOf(key)}>
                {nameOf(key)}
              </span>
              <span className="font-bold">{format(value)}</span>
            </>
          );
          return (
            <li key={key}>
              {onSelect && key !== OTHER_SERIES ? (
                <button
                  type="button"
                  aria-pressed={focused === key}
                  onClick={() => onSelect(key)}
                  className={cn(
                    "flex h-8 w-full items-center gap-2 rounded-md px-2 text-left text-sm outline-none hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring",
                    focused === key && "bg-muted",
                  )}
                >
                  {cells}
                </button>
              ) : (
                <div className="flex h-8 items-center gap-2 px-2 text-sm">{cells}</div>
              )}
            </li>
          );
        })}
      </ul>
    </div>
  );
}
