import type { InsightsReport, Measure, Period, SpendRow, TaskSpend, TeamRow } from "./insightsTypes";
import type { ApiSpendInsights, ApiTeamPerson } from "./spendInsightsApi";

export const UNLABELED = "unlabeled";

const NOT_CONNECTED: Measure = { kind: "unavailable", reason: "notConnected" };

const value = (amount: number | null): Measure =>
  amount === null ? { kind: "unavailable", reason: "noData" } : { kind: "value", value: amount, previous: null };

const sum = (values: readonly number[]): number => values.reduce((total, amount) => total + amount, 0);

const withUnlabeled = (rows: readonly TaskSpend[], total: number): TaskSpend[] => {
  const labeled = rows.filter(({ spend }) => spend > 0).toSorted((a, b) => b.spend - a.spend);
  const remainder = total - sum(labeled.map(({ spend }) => spend));
  return remainder >= 0.005 ? [...labeled, { task: UNLABELED, spend: remainder }] : labeled;
};

const spendRow = (id: string, name: string, row: ApiTeamPerson | ApiSpendInsights["by_team"][number]): SpendRow => ({
  id,
  name,
  spend: row.spend,
  gatewaySpend: row.spend,
  subscriptionSpend: null,
  sessions: null,
  mergedPrs: value(row.merged_prs),
  tasks: withUnlabeled(
    Object.entries(row.by_task).map(([task, spend]) => ({ task, spend })),
    row.spend,
  ),
});

export type PeopleState = TeamRow["people"];

export const peopleRows = (people: readonly ApiTeamPerson[]): SpendRow[] =>
  people
    .map((person) => spendRow(person.user_id, person.user_email ?? person.user_id, person))
    .sort((a, b) => b.spend - a.spend);

export const reportFromApi = (
  data: ApiSpendInsights,
  period: Period,
  peopleOf: (teamId: string) => PeopleState,
): InsightsReport => {
  const tracked = data.by_month.filter((month) => month.merged_prs !== null);
  const prs = tracked.length > 0 ? sum(tracked.map((month) => month.merged_prs ?? 0)) : null;
  const trackedSpend = sum(tracked.map((month) => month.spend));
  const costPerMillionTokens = value(data.total_tokens > 0 ? (data.total_spend / data.total_tokens) * 1_000_000 : null);
  return {
    period,
    previousPeriod: null,
    outcomes: {
      scopeName: null,
      spend: value(data.total_spend),
      tokens: value(data.total_tokens),
      costPerMillionTokens,
      mergedPrs: prs === null ? NOT_CONNECTED : value(prs),
      cycleHours: NOT_CONNECTED,
      defects: NOT_CONNECTED,
      costPerPr: prs === null ? NOT_CONNECTED : value(prs > 0 ? trackedSpend / prs : null),
      usageUnit: "spend",
      months: data.by_month.map(({ month, spend, merged_prs }) => ({ month, usage: spend, mergedPrs: merged_prs })),
      sameDaysEachMonth: false,
      tasks: withUnlabeled(data.by_task, data.total_spend),
      classifiedSpend: data.labeled_spend,
      subscriptionSpend: null,
      delivery: {
        deploymentsPerDay: NOT_CONNECTED,
        changeFailureRate: NOT_CONNECTED,
        leadTimeHours: NOT_CONNECTED,
        recoveryMinutes: NOT_CONNECTED,
      },
      cache: null,
      isNarrowed: false,
      unlinkedPrs: 0,
    },
    company: {
      spend: data.total_spend,
      gatewaySpend: null,
      tokens: data.total_tokens,
      sessions: data.sessions,
      costPerSession: value(data.sessions > 0 ? data.total_spend / data.sessions : null),
      costPerMillionTokens,
      cache: null,
    },
    teams: data.by_team
      .map((team) => ({
        ...spendRow(team.team_id, team.team_alias ?? team.team_id, team),
        people: peopleOf(team.team_id),
      }))
      .sort((a, b) => b.spend - a.spend),
  };
};
