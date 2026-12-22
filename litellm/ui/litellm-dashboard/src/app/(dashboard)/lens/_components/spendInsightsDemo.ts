import type { SpendInsights, TaskSpendMap, TeamPerson } from "./spendInsightsApi";

/**
 * Built-in Acme dataset shown until the proxy returns labeled spend, so the page shows
 * its value on first click. Every total adds up: tasks + unlabeled = total_spend = months.
 */
const TASKS = [
  "feature",
  "debugging",
  "code_review",
  "testing",
  "refactor",
  "incident",
  "infra",
  "research",
  "data",
  "docs",
];

const byTask = (values: readonly number[]): TaskSpendMap =>
  Object.fromEntries(TASKS.flatMap((task, i) => (values[i] ? [[task, values[i]]] : [])));

const sum = (values: readonly number[]) => values.reduce((total, value) => total + value, 0);

// [team_id, alias, labeled spend per task, unlabeled spend, merged PRs]
const TEAMS = [
  ["team-eng", "Engineering", [9100, 4200, 3600, 2100, 1900, 700, 600, 900, 100, 300], 1300, 412],
  ["team-platform", "Platform", [2100, 1800, 900, 600, 1500, 1300, 2400, 300, 200, 200], 700, 138],
  ["team-data", "Data Science", [900, 700, 300, 400, 200, 100, 200, 1900, 2600, 300], 400, 61],
  ["team-support", "Support", [200, 900, 100, 100, 50, 600, 100, 1200, 300, 1400], 250, 9],
  ["team-product", "Product", [600, 200, 300, 100, 50, 50, 50, 900, 500, 1100], 200, 14],
] as const;

// Share of the team's spend and merged PRs each person accounts for.
const PEOPLE: Readonly<Record<string, readonly (readonly [string, number])[]>> = {
  "team-eng": [
    ["maya", 0.3],
    ["jon", 0.26],
    ["priya", 0.24],
    ["alex", 0.2],
  ],
  "team-platform": [
    ["sam", 0.45],
    ["lee", 0.35],
    ["kai", 0.2],
  ],
  "team-data": [
    ["ana", 0.55],
    ["omar", 0.45],
  ],
  "team-support": [
    ["rita", 0.6],
    ["ben", 0.4],
  ],
  "team-product": [
    ["noa", 0.5],
    ["eli", 0.5],
  ],
};

const MONTH_SPEND = [5800, 7000, 8400, 9700, 11100, 12050];
const MONTH_PRS = [98, 117, 131, 149, 171, 186];

const monthsEnding = (endDate: string): string[] => {
  const [year, month] = endDate.split("-").map(Number);
  return MONTH_SPEND.map((_, i) => {
    const date = new Date(Date.UTC(year, month - 1 - (MONTH_SPEND.length - 1 - i), 1));
    return date.toISOString().slice(0, 7);
  });
};

export interface DemoText {
  routineTitle: string;
  routineDetail: string;
  cacheTitle: string;
  cacheDetail: string;
}

export const demoInsights = (endDate: string, text: DemoText): SpendInsights => {
  const byTeam = TEAMS.map(([team_id, team_alias, values, unlabeled, merged_prs]) => ({
    team_id,
    team_alias,
    spend: sum(values) + unlabeled,
    merged_prs,
    by_task: byTask(values),
  }));
  const months = monthsEnding(endDate);
  return {
    total_spend: sum(byTeam.map((team) => team.spend)),
    labeled_spend: sum(TEAMS.map(([, , values]) => sum(values))),
    total_tokens: 9_840_000_000,
    sessions: 18_420,
    by_task: TASKS.map((task, i) => ({ task, spend: sum(TEAMS.map(([, , values]) => values[i])) })),
    by_team: byTeam,
    by_month: months.map((month, i) => ({ month, spend: MONTH_SPEND[i], merged_prs: MONTH_PRS[i] })),
    optimize: [
      {
        kind: "routine_on_expensive_model",
        title: text.routineTitle,
        detail: text.routineDetail,
        monthly_savings: 1840,
      },
      {
        kind: "low_cache_hit_rate",
        title: text.cacheTitle,
        detail: text.cacheDetail,
        monthly_savings: 960,
        team_id: "team-platform",
      },
    ],
  };
};

export const demoTeamPeople = (teamId: string): TeamPerson[] => {
  const team = TEAMS.find(([id]) => id === teamId);
  if (!team) return [];
  const [, , values, unlabeled, prs] = team;
  return (PEOPLE[teamId] ?? []).map(([name, weight]) => {
    const tasks = values.map((value) => Math.round(value * weight));
    return {
      user_id: `u-${name}`,
      user_email: `${name}@acme.example`,
      spend: sum(tasks) + Math.round(unlabeled * weight),
      merged_prs: Math.round(prs * weight),
      by_task: byTask(tasks),
    };
  });
};
