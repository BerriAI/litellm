"use client";

import { Fragment, useMemo, useState } from "react";
import { ChevronRight } from "lucide-react";
import { useTranslation } from "react-i18next";
import { Bar, CartesianGrid, ComposedChart, Line, XAxis, YAxis } from "recharts";
import {
  formatCompact,
  formatCompactUsd,
  OTHER_COLOR,
} from "@/app/(dashboard)/usage/_components/components/overview/overviewData";
import { ChartSkeleton, Panel, Stat } from "@/app/(dashboard)/usage/_components/components/overview/Primitives";
import { CHART_COLOR_HEX } from "@/components/shared/charts";
import { Badge } from "@/components/ui/badge";
import { ChartContainer, ChartTooltip, ChartTooltipContent } from "@/components/ui/chart";
import { cn } from "@/lib/cva.config";
import { uiHref } from "@/utils/uiHref";
import {
  type OptimizeItem,
  type SpendInsights as Insights,
  type TaskSpendMap,
  type InsightsRange,
  useTeamPeople,
} from "./spendInsightsApi";
import {
  cellIntensity,
  exactUsd,
  heatmapMax,
  monthLabel,
  roi,
  spendKpis,
  spendSummary,
  spendUsd,
  type TaskShare,
  taskShares,
  UNLABELED,
  withUnlabeled,
} from "./spendInsightsData";
import { lowerFirst, useTaskLabel } from "./useTaskLabel";

const SPEND_COLOR = CHART_COLOR_HEX.blue;
const PR_COLOR = CHART_COLOR_HEX.emerald;
const usd = (value: number | null) => (value === null ? "—" : spendUsd(value));

export function SpendInsights({
  data,
  loading,
  range,
  isDemo = false,
}: {
  data: Insights | undefined;
  loading: boolean;
  range: InsightsRange;
  isDemo?: boolean;
}) {
  const { t } = useTranslation();
  const shares = useMemo(() => (data ? taskShares(data) : []), [data]);
  if (loading || !data) {
    return (
      <div className="grid gap-3">
        <ChartSkeleton className="h-64" />
        <ChartSkeleton className="h-64" />
      </div>
    );
  }
  return (
    <div className="grid gap-3">
      {isDemo && (
        <p className="flex flex-wrap items-center gap-2 rounded-lg border bg-card px-4 py-3 text-sm text-muted-foreground">
          <Badge variant="outline">{t("lensSpendInsights.demo.badge")}</Badge>
          {t("lensSpendInsights.demo.notice")}
        </p>
      )}
      <SpendCard data={data} shares={shares} />
      <TeamCard data={data} shares={shares} range={range} isDemo={isDemo} />
      <RoiCard data={data} />
      <OptimizeCard items={data.optimize ?? []} />
    </div>
  );
}

function SummaryLine({ data }: { data: Insights }) {
  const { t } = useTranslation();
  const taskLabel = useTaskLabel();
  const summary = spendSummary(data);
  if (!summary) return null;
  const spend = spendUsd(summary.totalSpend);
  if (summary.kind === "single") {
    return (
      <p className="mt-4 text-sm text-foreground">
        {t("lensSpendInsights.spend.summarySingle", { task: taskLabel(summary.task), share: summary.share, spend })}
      </p>
    );
  }
  const topTwo = {
    first: taskLabel(summary.first),
    second: lowerFirst(taskLabel(summary.second)),
    share: summary.share,
    spend,
  };
  const text = t("lensSpendInsights.spend.summaryTopTwo", topTwo);
  return <p className="mt-4 text-sm text-foreground">{text}</p>;
}

function SpendCard({ data, shares }: { data: Insights; shares: TaskShare[] }) {
  const { t } = useTranslation();
  const taskLabel = useTaskLabel();
  const kpis = spendKpis(data);
  return (
    <Panel title={t("lensSpendInsights.spend.title")}>
      <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
        <Stat label={t("lensSpendInsights.spend.aiSpend")} value={exactUsd(kpis.spend)} size="lg" />
        <Stat label={t("lensSpendInsights.spend.aiTokens")} value={formatCompact(kpis.tokens)} size="lg" />
        <Stat label={t("lensSpendInsights.spend.costPerSession")} value={usd(kpis.costPerSession)} size="lg" />
        <Stat
          label={t("lensSpendInsights.spend.costPerMillionTokens")}
          value={usd(kpis.costPerMillionTokens)}
          size="lg"
        />
      </div>
      <h4 className="mt-6 text-xs font-medium text-muted-foreground">{t("lensSpendInsights.spend.byTask")}</h4>
      {shares.length === 0 ? (
        <p className="py-6 text-sm text-muted-foreground">{t("lensSpendInsights.spend.empty")}</p>
      ) : (
        <ol className="mt-2 grid gap-1.5">
          {shares.map((row) => (
            <li key={row.task} className="grid grid-cols-[12rem_minmax(0,1fr)_5rem_3rem] items-center gap-3 text-sm">
              <span className="truncate">{taskLabel(row.task)}</span>
              <span className="h-2 rounded-full bg-muted">
                <span
                  className="block h-2 rounded-full"
                  style={{
                    width: `${row.share}%`,
                    backgroundColor: row.task === UNLABELED ? OTHER_COLOR : SPEND_COLOR,
                  }}
                />
              </span>
              <span className="text-right tabular-nums">{spendUsd(row.spend)}</span>
              <span className="text-right text-muted-foreground tabular-nums">{Math.round(row.share)}%</span>
            </li>
          ))}
        </ol>
      )}
      <SummaryLine data={data} />
      <p className="mt-3 text-xs text-muted-foreground">{t("lensSpendInsights.spend.footer")}</p>
    </Panel>
  );
}

function HeatCells({ byTask, tasks, max }: { byTask: TaskSpendMap; tasks: TaskShare[]; max: number }) {
  const { t } = useTranslation();
  const taskLabel = useTaskLabel();
  return tasks.map(({ task }) => {
    const spend = byTask[task];
    const intensity = cellIntensity(spend, max);
    return (
      <td key={task} className="p-0.5">
        <div
          title={t("lensSpendInsights.teams.cell", { task: taskLabel(task), spend: usd(spend ?? 0) })}
          className={cn(
            "flex h-8 items-center justify-center rounded text-xs tabular-nums",
            intensity > 0.55 ? "text-white" : "text-foreground",
          )}
          style={{ backgroundColor: intensity ? `rgb(59 130 246 / ${intensity})` : undefined }}
        >
          {spend ? spendUsd(spend) : ""}
        </div>
      </td>
    );
  });
}

function TeamPeopleRows({
  teamId,
  tasks,
  range,
  isDemo,
}: {
  teamId: string;
  tasks: TaskShare[];
  range: InsightsRange;
  isDemo: boolean;
}) {
  const { t } = useTranslation();
  const { data: people, isLoading, isError } = useTeamPeople(teamId, range, isDemo);
  const rows = useMemo(
    () => (people ?? []).map((person) => ({ ...person, by_task: withUnlabeled(person.by_task, person.spend) })),
    [people],
  );
  const max = useMemo(() => heatmapMax(rows), [rows]);
  if (isLoading || isError || rows.length === 0) {
    const emptyKey = isError ? "peopleError" : "noPeople";
    const message = t(`lensSpendInsights.teams.${isLoading ? "loadingPeople" : emptyKey}`);
    return (
      <tr>
        <td colSpan={tasks.length + 2} className="py-2 pl-8 text-xs text-muted-foreground">
          {message}
        </td>
      </tr>
    );
  }
  return rows.map((person) => (
    <tr key={person.user_id} className="bg-muted/30">
      <td className="truncate py-1 pr-3 pl-8 text-xs">{person.user_email ?? person.user_id}</td>
      <td className="pr-3 text-right text-xs tabular-nums">{spendUsd(person.spend)}</td>
      <HeatCells byTask={person.by_task} tasks={tasks} max={max} />
    </tr>
  ));
}

function TeamCard({
  data,
  shares,
  range,
  isDemo,
}: {
  data: Insights;
  shares: TaskShare[];
  range: InsightsRange;
  isDemo: boolean;
}) {
  const { t } = useTranslation();
  const taskLabel = useTaskLabel();
  const [expanded, setExpanded] = useState<string | null>(null);
  const teams = useMemo(
    () => data.by_team.map((team) => ({ ...team, by_task: withUnlabeled(team.by_task, team.spend) })),
    [data.by_team],
  );
  const max = useMemo(() => heatmapMax(teams), [teams]);
  if (data.by_team.length === 0 || shares.length === 0) return null;
  return (
    <Panel title={t("lensSpendInsights.teams.title")} subtitle={t("lensSpendInsights.teams.subtitle")}>
      <div className="overflow-x-auto">
        <table className="w-full table-fixed border-separate border-spacing-0 text-sm">
          <thead>
            <tr className="text-xs text-muted-foreground">
              <th className="w-56 pb-2 text-left font-normal">{t("lensSpendInsights.teams.team")}</th>
              <th className="w-20 pr-3 pb-2 text-right font-normal">{t("lensSpendInsights.teams.spend")}</th>
              {shares.map((row) => (
                <th key={row.task} className="truncate px-0.5 pb-2 text-center font-normal" title={taskLabel(row.task)}>
                  {taskLabel(row.task)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {teams.map((team) => {
              const open = expanded === team.team_id;
              return (
                <Fragment key={team.team_id}>
                  <tr>
                    <td className="py-0.5">
                      <button
                        type="button"
                        aria-expanded={open}
                        onClick={() => setExpanded(open ? null : team.team_id)}
                        className="flex w-full items-center gap-1 truncate text-left font-medium hover:text-primary"
                      >
                        <ChevronRight
                          aria-hidden="true"
                          className={cn(
                            "size-4 shrink-0 text-muted-foreground transition-transform",
                            open && "rotate-90",
                          )}
                        />
                        {team.team_alias ?? team.team_id}
                      </button>
                    </td>
                    <td className="pr-3 text-right tabular-nums">{spendUsd(team.spend)}</td>
                    <HeatCells byTask={team.by_task} tasks={shares} max={max} />
                  </tr>
                  {open && <TeamPeopleRows teamId={team.team_id} tasks={shares} range={range} isDemo={isDemo} />}
                </Fragment>
              );
            })}
          </tbody>
        </table>
      </div>
    </Panel>
  );
}

function RoiCard({ data }: { data: Insights }) {
  const { t, i18n } = useTranslation();
  const { mergedPrs, costPerMergedPr } = roi(data.by_month);
  const months = data.by_month.map((month) => ({ ...month, label: monthLabel(month.month, i18n.language) }));
  const tracked = mergedPrs !== null;
  const chartConfig = {
    spend: { label: t("lensSpendInsights.spend.aiSpend"), color: SPEND_COLOR },
    merged_prs: { label: t("lensSpendInsights.roi.mergedPrs"), color: PR_COLOR },
  };
  return (
    <Panel title={t("lensSpendInsights.roi.title")}>
      {tracked && (
        <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
          <Stat label={t("lensSpendInsights.roi.mergedPrs")} value={formatCompact(mergedPrs)} size="lg" />
          <Stat label={t("lensSpendInsights.roi.costPerMergedPr")} value={usd(costPerMergedPr)} size="lg" />
        </div>
      )}
      <ChartContainer config={chartConfig} className="mt-4 aspect-auto h-56 w-full">
        <ComposedChart data={months} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
          <CartesianGrid vertical={false} />
          <XAxis dataKey="label" tickLine={false} axisLine={false} />
          <YAxis yAxisId="spend" tickLine={false} axisLine={false} width={56} tickFormatter={formatCompactUsd} />
          {tracked && (
            <YAxis
              yAxisId="prs"
              orientation="right"
              domain={[0, (dataMax: number) => dataMax]}
              allowDecimals={false}
              tickLine={false}
              axisLine={false}
              width={40}
            />
          )}
          <ChartTooltip content={<ChartTooltipContent />} />
          <Bar yAxisId="spend" dataKey="spend" fill="var(--color-spend)" radius={4} maxBarSize={48} />
          {tracked && (
            <Line
              yAxisId="prs"
              dataKey="merged_prs"
              stroke="var(--color-merged_prs)"
              strokeWidth={2}
              dot={{ r: 3 }}
              connectNulls
            />
          )}
        </ComposedChart>
      </ChartContainer>
      {!tracked && (
        <p className="mt-2 text-xs text-muted-foreground">
          <a className="text-primary hover:underline" href={`${uiHref("lens")}?section=traces`}>
            {t("lensSpendInsights.roi.connectGithub")}
          </a>
        </p>
      )}
    </Panel>
  );
}

const optimizeAction = (item: OptimizeItem): { labelKey: "routerSettings" | "viewLogs"; href: string } | null => {
  if (item.kind === "routine_on_expensive_model")
    return { labelKey: "routerSettings", href: uiHref("router-settings") };
  if (item.kind === "low_cache_hit_rate") {
    const query = item.team_id ? `?team_id=${encodeURIComponent(item.team_id)}` : "";
    return { labelKey: "viewLogs", href: `${uiHref("logs")}${query}` };
  }
  return null;
};

function OptimizeCard({ items }: { items: readonly OptimizeItem[] }) {
  const { t } = useTranslation();
  if (items.length === 0) return null;
  return (
    <Panel title={t("lensSpendInsights.optimize.title")}>
      <ul className="divide-y divide-border/60">
        {items.map((item) => {
          const action = optimizeAction(item);
          return (
            <li key={`${item.kind}-${item.title}`} className="flex items-start justify-between gap-4 py-3">
              <div className="min-w-0">
                <p className="text-sm font-medium">{item.title}</p>
                <p className="mt-0.5 text-sm text-muted-foreground">{item.detail}</p>
              </div>
              <div className="flex shrink-0 flex-col items-end gap-1">
                <span className="text-sm font-medium text-success tabular-nums">
                  {t("lensSpendInsights.optimize.save", { amount: formatCompactUsd(item.monthly_savings) })}
                </span>
                {action && (
                  <a className="text-xs text-primary hover:underline" href={action.href}>
                    {t(`lensSpendInsights.optimize.${action.labelKey}`)}
                  </a>
                )}
              </div>
            </li>
          );
        })}
      </ul>
    </Panel>
  );
}
