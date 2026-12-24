import { useMemo, useState } from "react";
import { type PeopleState, peopleRows, reportFromApi } from "./apiReport";
import { createDemoSource } from "./demo/demoSource";
import type { FacetFilters, InsightsSource, Period, RowSelection } from "./insightsTypes";
import { trailingMonths } from "./periods";
import { useApiInsights, useApiTeamPeople } from "./spendInsightsApi";

const WINDOW_MONTHS = 6;

export type InsightsState =
  | { status: "loading" }
  | { status: "error"; retry: () => void }
  | { status: "ready"; source: InsightsSource };

const peopleState = ({ data, isError }: ReturnType<typeof useApiTeamPeople>): PeopleState => {
  if (isError) return { status: "error", rows: [] };
  return data ? { status: "ready", rows: peopleRows(data) } : { status: "loading", rows: [] };
};

const spendIn = ({ data }: ReturnType<typeof useApiInsights>): number => data?.total_spend ?? 0;

const useLiveSpend = (recent: Period, selected: Period, hasChosenDates: boolean) => {
  const probe = useApiInsights(recent, true);
  const hasRecentSpend = spendIn(probe) > 0;
  const readsSelected = hasRecentSpend || (probe.data !== undefined && hasChosenDates);
  const live = useApiInsights(selected, readsSelected);
  const hasRealSpend = hasRecentSpend || spendIn(live) > 0;
  const foundNothing = probe.data ? !readsSelected || live.data !== undefined : probe.errorUpdatedAt > 0;
  return { live, hasRealSpend, isDemo: !hasRealSpend && foundNothing };
};

export const useInsightsSource = (
  period: Period | null,
  facets: FacetFilters,
  row: RowSelection | null,
): InsightsState => {
  const [today] = useState(() => new Date().toISOString().slice(0, 10));
  const probePeriod = useMemo(() => trailingMonths(today, WINDOW_MONTHS), [today]);
  const selectedPeriod = period ?? probePeriod;
  const { live, hasRealSpend, isDemo } = useLiveSpend(probePeriod, selectedPeriod, period !== null);
  const topTeam = live.data?.by_team.toSorted((a, b) => b.spend - a.spend).at(0)?.team_id;
  const openTeam = live.data?.by_team.find(({ team_id }) => team_id === row?.teamId)?.team_id ?? topTeam ?? null;
  const people = useApiTeamPeople(hasRealSpend ? openTeam : null, selectedPeriod);
  const demo = useMemo(() => (isDemo ? createDemoSource(facets, period) : null), [isDemo, facets, period]);

  if (demo) return { status: "ready", source: demo };
  if (live.isError) return { status: "error", retry: () => void live.refetch() };
  if (!hasRealSpend || !live.data) return { status: "loading" };
  const peopleOf = (teamId: string): PeopleState =>
    teamId === openTeam ? peopleState(people) : { status: "loading", rows: [] };
  return {
    status: "ready",
    source: {
      isDemo: false,
      today,
      facetOptions: null,
      defaultSelection: null,
      report: reportFromApi(live.data, selectedPeriod, peopleOf),
      activity: () => null,
    },
  };
};
