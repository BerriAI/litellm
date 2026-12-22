"use client";

import { type Ref, useState } from "react";
import { useTranslation } from "react-i18next";
import { Segmented } from "@/app/(dashboard)/usage/_components/components/overview/Primitives";
import { useLensView } from "@/components/lens/lensView";
import { StackedUsageChart } from "@/components/shared/charts";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/cva.config";
import { InsightsFrame, SectionTitle } from "./InsightsFrame";
import type { SelectScope } from "./insightsRoute";
import {
  activityBreakdown,
  type ActivityBreakdown,
  type ActivityMetric,
  dayLabel,
  exactUsd,
  formatWholeUsd,
  OTHER_SERIES,
} from "./spendInsightsData";
import { demoActivity } from "./spendInsightsDemo";
import { sessionCount } from "./sessionCount";
import type { ResolvedScope } from "./useResolvedScope";
import { useTaskLabel } from "./useTaskLabel";

export function WorkSection({
  scope,
  task,
  isDemo,
  sectionRef,
  onSelect,
}: {
  scope: ResolvedScope;
  task: string | null;
  isDemo: boolean;
  sectionRef: Ref<HTMLElement>;
  onSelect: SelectScope;
}) {
  const { t } = useTranslation();
  const taskLabel = useTaskLabel();
  const [, setLensView] = useLensView();
  const [metric, setMetric] = useState<ActivityMetric>("sessions");
  const { team, person, subject, company } = scope;
  const name =
    person && team ? t("lensSpendInsights.work.person", { name: person.name, team: team.name }) : subject.name;
  const days = isDemo ? demoActivity(team?.id ?? null, person?.id ?? null) : null;
  const byTask = days && activityBreakdown(days, "by_task", metric);
  const byModel = days && activityBreakdown(days, "by_model", metric);
  const focused = byTask?.series.find(({ key }) => key === task);
  const format = (value: number) => (metric === "spend" ? exactUsd(value) : value.toLocaleString("en-US"));
  const total = ({ total: value }: ActivityBreakdown) =>
    metric === "spend" ? exactUsd(value) : sessionCount(value, t);
  const scopedTotal = (breakdown: ActivityBreakdown) =>
    t("lensSpendInsights.work.scopedTotal", { name: subject.name, total: total(breakdown) });
  const focusTask = (key: string) =>
    onSelect({ teamId: team?.id ?? company.id, personId: person?.id, task: key === task ? null : key });
  const openTraces = (
    <Button variant="outline" size="sm" onClick={() => setLensView("traces")}>
      {t("lensSpendInsights.actions.openTraces")}
    </Button>
  );

  return (
    <InsightsFrame
      sectionRef={sectionRef}
      title={t("lensSpendInsights.work.title")}
      scope={name}
      subtitle={
        subject.sessions === null
          ? t("lensSpendInsights.work.subtitleUnavailable")
          : t("lensSpendInsights.work.subtitle", { sessions: sessionCount(subject.sessions, t) })
      }
      actions={
        <>
          {team && (
            <Button variant="ghost" size="sm" onClick={() => onSelect({ teamId: company.id })}>
              {t("lensSpendInsights.actions.showAllTeams")}
            </Button>
          )}
          {days && (
            <Segmented
              label={t("lensSpendInsights.work.metric")}
              value={metric}
              options={[
                { value: "sessions", label: t("lensSpendInsights.teams.sessions") },
                { value: "spend", label: t("lensSpendInsights.teams.spend") },
              ]}
              onChange={setMetric}
            />
          )}
        </>
      }
    >
      {byTask && byModel ? (
        <>
          <div className="grid gap-px border-t bg-border lg:grid-cols-2">
            <ActivityPanel
              title={t(`lensSpendInsights.work.byTask.${metric}`)}
              total={scopedTotal(byTask)}
              breakdown={byTask}
              metric={metric}
              format={format}
              nameOf={taskLabel}
              focused={focused?.key ?? null}
              onFocus={focusTask}
            />
            <ActivityPanel
              title={t(`lensSpendInsights.work.byModel.${metric}`)}
              total={scopedTotal(byModel)}
              breakdown={byModel}
              metric={metric}
              format={format}
              nameOf={(key) => (key === OTHER_SERIES ? taskLabel(key) : key)}
            />
          </div>
          <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-3 border-t px-5 py-4">
            <p className="text-sm">
              {focused
                ? t("lensSpendInsights.work.focus", {
                    task: taskLabel(focused.key),
                    value: format(focused.total),
                    total: total(byTask),
                    name: subject.name,
                  })
                : t("lensSpendInsights.work.focusHint")}
            </p>
            {openTraces}
          </div>
        </>
      ) : (
        <div className="flex flex-col items-center gap-3 border-t px-5 py-10">
          <p className="text-center text-sm text-muted-foreground">{t("lensSpendInsights.work.unavailable")}</p>
          {openTraces}
        </div>
      )}
    </InsightsFrame>
  );
}

const DIMMED = "color-mix(in oklab, var(--muted-foreground) 22%, var(--card))";

function ActivityPanel({
  title,
  total,
  breakdown,
  metric,
  format,
  nameOf,
  focused = null,
  onFocus,
}: {
  title: string;
  total: string;
  breakdown: ActivityBreakdown;
  metric: ActivityMetric;
  format: (value: number) => string;
  nameOf: (key: string) => string;
  focused?: string | null;
  onFocus?: (key: string) => void;
}) {
  const { i18n } = useTranslation();
  const { series, days } = breakdown;
  const colorOf = (key: string, color: string) => (focused === null || focused === key ? color : DIMMED);
  const totals = new Map(
    days.map((day) => [String(day.date), series.reduce((sum, { key }) => sum + Number(day[key] ?? 0), 0)]),
  );
  return (
    <div className="min-w-0 bg-card px-5 pt-5 pb-4">
      <div className="mb-3 flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <SectionTitle>{title}</SectionTitle>
        <span className="text-xs text-muted-foreground tabular-nums">{total}</span>
      </div>
      <StackedUsageChart
        data={days}
        series={series.map(({ key }) => key)}
        labels={series.map(({ key }) => nameOf(key))}
        colors={series.map(({ key, color }) => colorOf(key, color))}
        xKey="date"
        xLabel={(day) => dayLabel(day, i18n.language)}
        format={metric === "spend" ? formatWholeUsd : format}
        allowDecimals={metric === "spend"}
        yAxisWidth={metric === "spend" ? 52 : 28}
        evenXTicks
        totalFor={(day) => totals.get(day)}
        className="-ml-2 h-56"
      />
      <ul className="-mx-2 mt-3 grid gap-x-4 sm:grid-cols-2">
        {series.map(({ key, total: value, color }) => {
          const cells = (
            <>
              <span
                aria-hidden="true"
                className="size-2.5 shrink-0 rounded-[2px]"
                style={{ backgroundColor: colorOf(key, color) }}
              />
              <span className="min-w-0 flex-1 truncate" title={nameOf(key)}>
                {nameOf(key)}
              </span>
              <span className="font-medium tabular-nums">{format(value)}</span>
            </>
          );
          return (
            <li key={key}>
              {onFocus && key !== OTHER_SERIES ? (
                <button
                  type="button"
                  aria-pressed={focused === key}
                  onClick={() => onFocus(key)}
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
