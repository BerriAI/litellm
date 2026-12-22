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

export const useInsightsSource = (
  period: Period | null,
  facets: FacetFilters,
  row: RowSelection | null,
): InsightsState => {
  const [today] = useState(() => new Date().toISOString().slice(0, 10));
  const probePeriod = useMemo(() => trailingMonths(today, WINDOW_MONTHS), [today]);
  const probe = useApiInsights(probePeriod, true);
  const isDemo = probe.isError || (probe.data !== undefined && !(probe.data.total_spend > 0));
  const connected = probe.data !== undefined && !isDemo;
  const selectedPeriod = period ?? probePeriod;
  const live = useApiInsights(selectedPeriod, connected);
  const topTeam = live.data?.by_team.toSorted((a, b) => b.spend - a.spend).at(0)?.team_id;
  const openTeam = live.data?.by_team.find(({ team_id }) => team_id === row?.teamId)?.team_id ?? topTeam ?? null;
  const people = useApiTeamPeople(connected ? openTeam : null, selectedPeriod);
  const demo = useMemo(() => (isDemo ? createDemoSource(facets, period) : null), [isDemo, facets, period]);

  if (demo) return { status: "ready", source: demo };
  if (live.isError) return { status: "error", retry: () => void live.refetch() };
  if (!connected || !live.data) return { status: "loading" };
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
