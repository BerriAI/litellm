import type {
  ActivityCount,
  ActivityDay,
  EngineeringOutcomes,
  SpendInsights,
  TaskSpendMap,
  TeamPerson,
} from "./spendInsightsApi";

const ENGINEERING = "team-engineering";
const ASTRA = "gpt-6.2-astra";
const SOL = "gpt-6.2-sol";
const ASTRA_COST_PER_SOL_SESSION = 1.6;

interface DemoPerson {
  team: string;
  name: string;
  spendCents: number;
  subscriptionCents: number;
  sessions: number;
  mergedPrs: number | null;
  taskCents: Readonly<Record<string, number>>;
}

const TEAMS = [
  { id: ENGINEERING, name: "Engineering" },
  { id: "team-operations", name: "Operations" },
  { id: "team-product", name: "Product & design" },
  { id: "team-success", name: "Customer success" },
] as const;

const PEOPLE: readonly DemoPerson[] = [
  {
    team: ENGINEERING,
    name: "Developer 4",
    spendCents: 946169,
    subscriptionCents: 13900,
    sessions: 121,
    mergedPrs: 112,
    taskCents: { code_review: 338251, debugging: 266232, feature: 209300, testing: 118486 },
  },
  {
    team: ENGINEERING,
    name: "Developer 2",
    spendCents: 456742,
    subscriptionCents: 13900,
    sessions: 110,
    mergedPrs: 63,
    taskCents: { code_review: 164582, debugging: 114359, feature: 111802, testing: 52099 },
  },
  {
    team: ENGINEERING,
    name: "Developer",
    spendCents: 253208,
    subscriptionCents: 13900,
    sessions: 93,
    mergedPrs: 32,
    taskCents: { code_review: 75502, debugging: 61302, feature: 57002, testing: 45502 },
  },
  {
    team: ENGINEERING,
    name: "Developer 3",
    spendCents: 156092,
    subscriptionCents: 13900,
    sessions: 80,
    mergedPrs: 31,
    taskCents: { code_review: 40740, debugging: 50482, feature: 31371, testing: 19599 },
  },
  {
    team: "team-operations",
    name: "Operations lead",
    spendCents: 64021,
    subscriptionCents: 4000,
    sessions: 82,
    mergedPrs: null,
    taskCents: { infra: 27021, incident: 19000, data: 14000 },
  },
  {
    team: "team-operations",
    name: "Operations analyst",
    spendCents: 51290,
    subscriptionCents: 3000,
    sessions: 64,
    mergedPrs: null,
    taskCents: { data: 25290, docs: 14000, infra: 9000 },
  },
  {
    team: "team-operations",
    name: "Operations analyst 2",
    spendCents: 37272,
    subscriptionCents: 3000,
    sessions: 48,
    mergedPrs: null,
    taskCents: { infra: 15272, docs: 10000, incident: 9000 },
  },
  {
    team: "team-product",
    name: "Product manager",
    spendCents: 70215,
    subscriptionCents: 4000,
    sessions: 84,
    mergedPrs: null,
    taskCents: { research: 35215, docs: 21000, data: 10000 },
  },
  {
    team: "team-product",
    name: "Designer",
    spendCents: 49835,
    subscriptionCents: 3000,
    sessions: 61,
    mergedPrs: null,
    taskCents: { research: 21835, docs: 15000, data: 10000 },
  },
  {
    team: "team-product",
    name: "Product manager 2",
    spendCents: 31290,
    subscriptionCents: 3000,
    sessions: 40,
    mergedPrs: null,
    taskCents: { docs: 14290, research: 14000 },
  },
  {
    team: "team-success",
    name: "Support lead",
    spendCents: 26854,
    subscriptionCents: 5000,
    sessions: 88,
    mergedPrs: null,
    taskCents: { research: 12854, docs: 9000 },
  },
  {
    team: "team-success",
    name: "Support specialist",
    spendCents: 18624,
    subscriptionCents: 5000,
    sessions: 59,
    mergedPrs: null,
    taskCents: { research: 8624, docs: 5000 },
  },
];

const sum = (values: readonly number[]): number => values.reduce((total, value) => total + value, 0);
const dollars = (cents: number): number => Math.round(cents) / 100;
const personId = ({ name }: DemoPerson): string => name.toLowerCase().replaceAll(" ", "-");
const taskNames = (people: readonly DemoPerson[]): string[] => [
  ...new Set(people.flatMap(({ taskCents }) => Object.keys(taskCents))),
];

const taskSpend = (people: readonly DemoPerson[]): TaskSpendMap =>
  Object.fromEntries(
    taskNames(people).map((task) => [task, dollars(sum(people.map(({ taskCents }) => taskCents[task] ?? 0)))]),
  );

const taskRows = (people: readonly DemoPerson[]) =>
  Object.entries(taskSpend(people)).map(([task, spend]) => ({ task, spend }));

const totals = (people: readonly DemoPerson[]) => {
  const spendCents = sum(people.map((person) => person.spendCents));
  return {
    spend: dollars(spendCents),
    gateway_spend: dollars(spendCents - sum(people.map((person) => person.subscriptionCents))),
    sessions: sum(people.map((person) => person.sessions)),
    by_task: taskSpend(people),
  };
};

const membersOf = (teamId: string) => PEOPLE.filter(({ team }) => team === teamId);
const ENGINEERS = membersOf(ENGINEERING);
const MERGED_PRS = sum(ENGINEERS.map(({ mergedPrs }) => mergedPrs ?? 0));

const MONTHS: EngineeringOutcomes["by_month"] = [
  { month: "2026-07", total_tokens: 5_200_000_000, merged_prs: 168 },
  { month: "2026-08", total_tokens: 6_300_000_000, merged_prs: 180 },
  { month: "2026-09", total_tokens: 6_000_000_000, merged_prs: 177 },
  { month: "2026-10", total_tokens: 7_200_000_000, merged_prs: 202 },
  { month: "2026-11", total_tokens: 8_200_000_000, merged_prs: 216 },
  { month: "2026-12", total_tokens: 9_880_000_000, merged_prs: MERGED_PRS },
];

const engineeringTotals = totals(ENGINEERS);

const OUTCOMES: EngineeringOutcomes = {
  team_id: ENGINEERING,
  spend: engineeringTotals.spend,
  gateway_spend: engineeringTotals.gateway_spend,
  total_tokens: 9_880_000_000,
  merged_prs: MERGED_PRS,
  median_cycle_hours: 17,
  post_release_defects: 6,
  previous: {
    spend: 15_999.12,
    total_tokens: 8_200_000_000,
    merged_prs: 216,
    median_cycle_hours: 21,
    post_release_defects: 8,
  },
  by_task: taskRows(ENGINEERS),
  by_month: MONTHS,
  delivery: { deployments_per_day: 3.2, change_failure_rate: 0.04, lead_time_hours: 21, recovery_minutes: 42 },
  cache: { read_share: 0.757, improvable_sessions: 43 },
};

const companyTotals = totals(PEOPLE);

export const DEMO_INSIGHTS: SpendInsights = {
  total_spend: companyTotals.spend,
  gateway_spend: companyTotals.gateway_spend,
  labeled_spend: companyTotals.gateway_spend,
  total_tokens: 13_540_000_000,
  sessions: companyTotals.sessions,
  by_task: taskRows(PEOPLE),
  by_team: TEAMS.map(({ id, name }) => ({
    team_id: id,
    team_alias: name,
    merged_prs: id === ENGINEERING ? MERGED_PRS : null,
    ...totals(membersOf(id)),
  })),
  by_month: [],
  period: { start: "2026-12-01", end: "2026-12-16", previous_start: "2026-11-01", previous_end: "2026-11-16" },
  outcomes: OUTCOMES,
  cache: { read_share: 0.756, improvable_sessions: 103 },
};

export const demoTeamPeople = (teamId: string): TeamPerson[] =>
  membersOf(teamId).map((person) => ({
    user_id: personId(person),
    user_email: person.name,
    merged_prs: person.mergedPrs,
    ...totals([person]),
  }));

const DAYS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16] as const;
const DEVELOPER_DAILY_SESSIONS: Readonly<Record<string, readonly number[]>> = {
  code_review: [2, 4, 3, 1, 0, 3, 1, 3, 3, 1, 0, 0, 1, 4, 1, 0],
  testing: [2, 1, 2, 0, 0, 2, 3, 0, 2, 1, 0, 0, 3, 3, 2, 3],
  debugging: [2, 1, 2, 0, 0, 1, 1, 4, 1, 3, 0, 0, 3, 1, 1, 2],
  feature: [2, 1, 0, 0, 0, 1, 3, 2, 1, 1, 0, 0, 3, 2, 3, 1],
};
const DEVELOPER_DAILY_ASTRA = [2, 3, 1, 0, 0, 4, 2, 7, 5, 4, 0, 0, 5, 7, 5, 3] as const;
const DAY_SHAPE = [8, 7, 7, 1, 0, 7, 8, 9, 7, 6, 0, 0, 10, 10, 7, 6] as const;

const apportion = (total: number, weights: readonly number[]): number[] => {
  const weightSum = sum(weights);
  const exact = weights.map((weight) => (weight / weightSum) * total);
  const missing = total - sum(exact.map(Math.floor));
  const byRemainder = exact.map((_, i) => i).sort((a, b) => (exact[b] % 1) - (exact[a] % 1) || a - b);
  const topped = new Set(byRemainder.slice(0, missing));
  return exact.map((value, i) => Math.floor(value) + (topped.has(i) ? 1 : 0));
};

const dailySessions = (person: DemoPerson): Readonly<Record<string, readonly number[]>> => {
  if (person.name === "Developer") return DEVELOPER_DAILY_SESSIONS;
  const tasks = Object.keys(person.taskCents);
  const perTask = apportion(person.sessions, Object.values(person.taskCents));
  return Object.fromEntries(
    tasks.map((task, i) => [
      task,
      apportion(
        perTask[i],
        DAY_SHAPE.map((shape, day) => shape * (1 + ((day * 5 + i * 3 + person.sessions) % 4))),
      ),
    ]),
  );
};

const personActivity = (person: DemoPerson): ActivityDay[] => {
  const daily = dailySessions(person);
  return DAYS.map((day, i) => {
    const by_task = Object.fromEntries(
      Object.entries(daily).map(([task, sessions]): [string, ActivityCount] => [
        task,
        { sessions: sessions[i], spend: (person.taskCents[task] / 100 / sum(sessions)) * sessions[i] },
      ]),
    );
    const sessions = sum(Object.values(by_task).map((count) => count.sessions));
    const spend = sum(Object.values(by_task).map((count) => count.spend));
    const astra = person.name === "Developer" ? DEVELOPER_DAILY_ASTRA[i] : Math.round(sessions * 0.52);
    const weighted = astra * ASTRA_COST_PER_SOL_SESSION;
    const astraSpend = sessions > 0 ? spend * (weighted / (weighted + sessions - astra)) : 0;
    return {
      date: `2026-12-${String(day).padStart(2, "0")}`,
      by_task,
      by_model: {
        [ASTRA]: { sessions: astra, spend: astraSpend },
        [SOL]: { sessions: sessions - astra, spend: spend - astraSpend },
      },
    };
  });
};

const mergeCounts = (counts: readonly Readonly<Record<string, ActivityCount>>[]): Record<string, ActivityCount> => {
  const names = [...new Set(counts.flatMap(Object.keys))];
  return Object.fromEntries(
    names.map((name) => [
      name,
      {
        sessions: sum(counts.map((count) => count[name]?.sessions ?? 0)),
        spend: sum(counts.map((count) => count[name]?.spend ?? 0)),
      },
    ]),
  );
};

export const demoActivity = (teamId: string | null, userId: string | null): ActivityDay[] => {
  const people = (teamId ? membersOf(teamId) : PEOPLE)
    .filter((person) => !userId || personId(person) === userId)
    .map(personActivity);
  return DAYS.map((_, i) => ({
    date: `2026-12-${String(i + 1).padStart(2, "0")}`,
    by_task: mergeCounts(people.map((days) => days[i].by_task)),
    by_model: mergeCounts(people.map((days) => days[i].by_model)),
  }));
};
