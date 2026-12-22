"use client";

import { useRef } from "react";
import { useTranslation } from "react-i18next";
import { ChartSkeleton } from "@/app/(dashboard)/usage/_components/components/overview/Primitives";
import { ErrorState } from "@/components/shared/ErrorState";
import { Button } from "@/components/ui/button";
import { ActivityCards } from "./ActivityCards";
import { OUTSIDE_GATEWAY_CLIENT } from "./clientCatalog";
import { FilterBar } from "./FilterBar";
import { hasFacets, type InsightsFilters, type InsightsSelection } from "./insightsFilters";
import type { InsightsSource, RowSelection, TeamRow } from "./insightsTypes";
import { OutcomesCard } from "./OutcomesCard";
import { type ResolvedRow, TeamsCard } from "./TeamsCard";
import type { InsightsState } from "./useInsightsSource";

const findRow = (teams: readonly TeamRow[], selection: RowSelection | null): ResolvedRow | null => {
  const team = teams.find(({ id }) => id === selection?.teamId);
  if (!team) return null;
  const person = team.people.rows.find(({ id }) => id === selection?.personId) ?? null;
  return selection?.personId && !person && team.people.status === "ready" ? null : { team, person };
};

const resolveRow = (
  { report, defaultSelection }: InsightsSource,
  selected: RowSelection | null,
): ResolvedRow | null => {
  const [topTeam] = report.teams;
  return (
    findRow(report.teams, selected) ??
    findRow(report.teams, defaultSelection) ??
    (topTeam ? { team: topTeam, person: null } : null)
  );
};

export function SpendInsights({
  state,
  filters,
  selection,
}: {
  state: InsightsState;
  filters: InsightsFilters;
  selection: InsightsSelection;
}) {
  const { t } = useTranslation();
  if (state.status === "loading") return <ChartSkeleton className="h-[36rem] rounded-xl" />;
  if (state.status === "error") {
    return <ErrorState title={t("lensSpendInsights.loadFailed")} onRetry={state.retry} />;
  }
  return <InsightsPage source={state.source} filters={filters} selection={selection} />;
}

function InsightsPage({
  source,
  filters,
  selection,
}: {
  source: InsightsSource;
  filters: InsightsFilters;
  selection: InsightsSelection;
}) {
  const { t } = useTranslation();
  const activityRef = useRef<HTMLElement>(null);
  const { report } = source;
  const row = resolveRow(source, selection.row);
  const hasSpend = report.company.spend > 0;
  const outsideGateway = filters.facets.client.includes(OUTSIDE_GATEWAY_CLIENT);
  const ignoresFacets = source.facetOptions === null && hasFacets(filters.facets);
  const toggleTask = (task: string) => selection.selectTask(task === selection.task ? null : task);
  const showTask = (task: string) => {
    toggleTask(task);
    activityRef.current?.scrollIntoView({ block: "nearest" });
  };
  return (
    <div className="grid gap-5">
      <div className="grid gap-2">
        <FilterBar source={source} filters={filters} />
        {outsideGateway && (
          <p className="text-sm text-muted-foreground">{t("lensSpendInsights.filters.copilotExcluded")}</p>
        )}
        {ignoresFacets && (
          <p role="status" className="text-sm text-muted-foreground">
            {t("lensSpendInsights.filters.ignored")}
          </p>
        )}
      </div>
      {hasSpend && <OutcomesCard report={report} selectedTask={selection.task} onSelectTask={showTask} />}
      {row && (
        <>
          <TeamsCard
            report={report}
            isDemo={source.isDemo}
            row={row}
            selectedTask={selection.task}
            onSelectRow={selection.selectRow}
            onSelectTask={showTask}
          />
          <ActivityCards
            name={(row.person ?? row.team).name}
            period={report.period}
            days={source.activity({ teamId: row.team.id, personId: row.person?.id ?? null })}
            selectedTask={selection.task}
            onSelectTask={toggleTask}
            sectionRef={activityRef}
          />
        </>
      )}
      {!hasSpend && (
        <div className="flex flex-col items-center gap-3 rounded-xl border bg-card px-5 py-16 text-center">
          <p className="text-lg font-bold">{t("lensSpendInsights.noMatches.title")}</p>
          <p className="text-sm text-muted-foreground">{t("lensSpendInsights.noMatches.detail")}</p>
          <Button variant="outline" onClick={filters.clear}>
            {t("lensSpendInsights.filters.clear")}
          </Button>
        </div>
      )}
    </div>
  );
}
