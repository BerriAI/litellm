import {
  formatCompactUsd,
  formatUsd,
  OTHER_COLOR,
} from "@/app/(dashboard)/usage/_components/components/overview/overviewData";
import type {
  ActivityDay,
  CacheUse,
  EngineeringOutcomes,
  SpendInsights,
  TeamPerson,
  TeamRow,
} from "./spendInsightsApi";

export const spendUsd = (value: number): string =>
  value > 0 && value < 0.01 ? `$${value.toPrecision(3)}` : formatCompactUsd(value);

export const exactUsd = (value: number): string =>
  value > 0 && value < 0.01 ? `$${value.toPrecision(3)}` : formatUsd(value);

export const headlineUsd = (value: number): string => (value >= 10_000 ? formatUsd(value, 0) : exactUsd(value));

export const formatWholeUsd = (value: number): string => formatUsd(value, value > 0 && value < 10 ? 2 : 0);

export const formatTokens = (value: number): string =>
  Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 2 }).format(value);

const SIGNED_PERCENT = {
  style: "percent",
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
  signDisplay: "exceptZero",
} as const;

export const signedPercent = (ratio: number): string => Intl.NumberFormat("en-US", SIGNED_PERCENT).format(ratio);

export const UNLABELED = "unlabeled";

export interface TaskShare {
  task: string;
  spend: number;
  share: number;
}

export const unlabeledSpend = (total: number, labeled: number): number => Math.max(0, total - labeled);

type TaskSpendSource = Pick<SpendInsights, "total_spend" | "by_task"> & { gateway_spend?: number | null };

export const taskShares = ({ total_spend, gateway_spend, by_task }: TaskSpendSource): TaskShare[] => {
  const base = gateway_spend ?? total_spend;
  if (base <= 0) return [];
  const labeled = by_task.filter((row) => row.spend > 0).sort((a, b) => b.spend - a.spend);
  const remainder = unlabeledSpend(
    base,
    labeled.reduce((sum, row) => sum + row.spend, 0),
  );
  const rows = remainder >= 0.005 ? [...labeled, { task: UNLABELED, spend: remainder }] : labeled;
  return rows.map((row) => ({ task: row.task, spend: row.spend, share: (row.spend / base) * 100 }));
};

export const OTHER_TASKS = "other_tasks";

export const foldTasks = (shares: readonly TaskShare[], limit: number): TaskShare[] => {
  const labeled = labeledShares(shares);
  if (labeled.length <= limit) return [...shares];
  const rest = labeled.slice(limit - 1);
  const other = {
    task: OTHER_TASKS,
    spend: rest.reduce((sum, row) => sum + row.spend, 0),
    share: rest.reduce((sum, row) => sum + row.share, 0),
  };
  return [...labeled.slice(0, limit - 1), other, ...shares.filter((row) => row.task === UNLABELED)];
};

export const labeledShares = (shares: readonly TaskShare[]): TaskShare[] =>
  shares.filter((row) => row.task !== UNLABELED);

export interface SpendKpis {
  spend: number;
  tokens: number;
  costPerSession: number | null;
  costPerMillionTokens: number | null;
}

export const perMillion = (spend: number, tokens: number): number | null =>
  tokens > 0 ? (spend / tokens) * 1_000_000 : null;

export const spendKpis = ({ total_spend, gateway_spend, total_tokens, sessions }: SpendInsights): SpendKpis => {
  const gateway = gateway_spend ?? total_spend;
  return {
    spend: total_spend,
    tokens: total_tokens,
    costPerSession: sessions > 0 ? gateway / sessions : null,
    costPerMillionTokens: perMillion(gateway, total_tokens),
  };
};

export interface Roi {
  mergedPrs: number | null;
  costPerMergedPr: number | null;
}

export const roi = (byMonth: SpendInsights["by_month"]): Roi => {
  const tracked = byMonth.filter((month) => month.merged_prs !== null);
  if (tracked.length === 0) return { mergedPrs: null, costPerMergedPr: null };
  const mergedPrs = tracked.reduce((sum, month) => sum + (month.merged_prs ?? 0), 0);
  const spend = tracked.reduce((sum, month) => sum + month.spend, 0);
  return { mergedPrs, costPerMergedPr: mergedPrs > 0 ? spend / mergedPrs : null };
};

export interface OutcomeMonth {
  month: string;
  usage: number;
  mergedPrs: number | null;
}

export interface OutcomeDeltas {
  spend: number;
  tokens: number;
  mergedPrs: number;
  cycleHours: number;
  defects: number;
  costPerPr: number;
}

export interface OutcomesModel {
  teamId: string | null;
  spend: number;
  gatewaySpend: number | null;
  tokens: number;
  costPerMillionTokens: number | null;
  mergedPrs: number | null;
  cycleHours: number | null;
  defects: number | null;
  costPerPr: number | null;
  deltas: OutcomeDeltas | null;
  usageUnit: "tokens" | "spend";
  months: OutcomeMonth[];
  tasks: TaskShare[];
  delivery: EngineeringOutcomes["delivery"] | null;
  cache: CacheUse | null;
}

const change = (now: number, before: number): number => (before > 0 ? (now - before) / before : 0);

const measuredOutcomes = (outcomes: EngineeringOutcomes): OutcomesModel => {
  const { previous } = outcomes;
  const costPerPr = outcomes.spend / outcomes.merged_prs;
  return {
    teamId: outcomes.team_id,
    spend: outcomes.spend,
    gatewaySpend: outcomes.gateway_spend,
    tokens: outcomes.total_tokens,
    costPerMillionTokens: perMillion(outcomes.gateway_spend, outcomes.total_tokens),
    mergedPrs: outcomes.merged_prs,
    cycleHours: outcomes.median_cycle_hours,
    defects: outcomes.post_release_defects,
    costPerPr,
    deltas: {
      spend: change(outcomes.spend, previous.spend),
      tokens: change(outcomes.total_tokens, previous.total_tokens),
      mergedPrs: change(outcomes.merged_prs, previous.merged_prs),
      cycleHours: change(outcomes.median_cycle_hours, previous.median_cycle_hours),
      defects: change(outcomes.post_release_defects, previous.post_release_defects),
      costPerPr: change(costPerPr, previous.spend / previous.merged_prs),
    },
    usageUnit: "tokens",
    months: outcomes.by_month.map((row) => ({
      month: row.month,
      usage: row.total_tokens,
      mergedPrs: row.merged_prs,
    })),
    tasks: taskShares({ ...outcomes, total_spend: outcomes.spend }),
    delivery: outcomes.delivery,
    cache: outcomes.cache,
  };
};

export const outcomesModel = (data: SpendInsights): OutcomesModel => {
  if (data.outcomes) return measuredOutcomes(data.outcomes);
  const { mergedPrs, costPerMergedPr } = roi(data.by_month);
  const hasTokens = data.by_month.length > 0 && data.by_month.every((row) => row.total_tokens != null);
  return {
    teamId: null,
    spend: data.total_spend,
    gatewaySpend: data.gateway_spend ?? null,
    tokens: data.total_tokens,
    costPerMillionTokens: spendKpis(data).costPerMillionTokens,
    mergedPrs,
    cycleHours: null,
    defects: null,
    costPerPr: costPerMergedPr,
    deltas: null,
    usageUnit: hasTokens ? "tokens" : "spend",
    months: data.by_month.map((row) => ({
      month: row.month,
      usage: hasTokens ? row.total_tokens ?? 0 : row.spend,
      mergedPrs: row.merged_prs,
    })),
    tasks: taskShares(data),
    delivery: null,
    cache: data.cache ?? null,
  };
};

export interface Takeaway {
  prs: number;
  hours: number;
  costPerPr: number;
}

export const takeaway = ({ previous, ...now }: EngineeringOutcomes): Takeaway => ({
  prs: now.merged_prs - previous.merged_prs,
  hours: now.median_cycle_hours - previous.median_cycle_hours,
  costPerPr: now.spend / now.merged_prs - previous.spend / previous.merged_prs,
});

export interface Subject {
  id: string;
  name: string;
  spend: number;
  gatewaySpend: number | null;
  sessions: number | null;
  mergedPrs: number | null;
  tasks: TaskShare[];
}

export const costPerPr = ({ spend, mergedPrs }: Pick<Subject, "spend" | "mergedPrs">): number | null =>
  mergedPrs ? spend / mergedPrs : null;

const subjectFrom = (id: string, name: string, row: TeamRow | TeamPerson): Subject => ({
  id,
  name,
  spend: row.spend,
  gatewaySpend: row.gateway_spend ?? null,
  sessions: row.sessions ?? null,
  mergedPrs: row.merged_prs,
  tasks: taskShares({
    total_spend: row.spend,
    gateway_spend: row.gateway_spend,
    by_task: Object.entries(row.by_task).map(([task, spend]) => ({ task, spend })),
  }),
});

export const teamSubject = (team: TeamRow): Subject => subjectFrom(team.team_id, team.team_alias ?? team.team_id, team);

export const personSubject = (person: TeamPerson): Subject =>
  subjectFrom(person.user_id, person.user_email ?? person.user_id, person);

export const companySubject = (data: SpendInsights, id: string, name: string): Subject => {
  const tracked = data.by_team.filter((team) => team.merged_prs !== null);
  return {
    id,
    name,
    spend: data.total_spend,
    gatewaySpend: data.gateway_spend ?? null,
    sessions: data.sessions,
    mergedPrs: tracked.length > 0 ? tracked.reduce((sum, team) => sum + (team.merged_prs ?? 0), 0) : null,
    tasks: taskShares(data),
  };
};

export const heatWeight = (value: number | null, max: number): number =>
  value && value > 0 && max > 0 ? Math.round(12 + 88 * Math.min(1, value / max) ** 0.75) : 0;

export type ActivityMetric = "sessions" | "spend";
export type ActivityDimension = "by_task" | "by_model";

export interface ActivitySeries {
  key: string;
  total: number;
  color: string;
}

export interface ActivityBreakdown {
  series: ActivitySeries[];
  days: Record<string, string | number>[];
  total: number;
}

export const OTHER_SERIES = "other_series";
const SERIES_COLORS = [1, 2, 3, 4, 5, 6].map((slot) => `var(--insight-${slot})`);
const PINNED_TASKS = ["code_review", "testing", "debugging", "feature"];

const taskColors = (tasks: readonly string[]): ReadonlyMap<string, string> => {
  const pinnedColor = (task: string) => SERIES_COLORS[PINNED_TASKS.indexOf(task)];
  const taken = new Set(tasks.map(pinnedColor));
  const spare = [...SERIES_COLORS.slice(PINNED_TASKS.length), ...SERIES_COLORS.slice(0, PINNED_TASKS.length)].filter(
    (color) => !taken.has(color),
  );
  const unpinned = tasks.filter((task) => !PINNED_TASKS.includes(task)).toSorted();
  return new Map(tasks.map((task) => [task, pinnedColor(task) ?? spare[unpinned.indexOf(task)]]));
};

const modelColors = (models: readonly string[]): ReadonlyMap<string, string> =>
  new Map(models.toSorted().map((model, i) => [model, SERIES_COLORS[i]]));

export const activityBreakdown = (
  days: readonly ActivityDay[],
  dimension: ActivityDimension,
  metric: ActivityMetric,
): ActivityBreakdown => {
  const names = [...new Set(days.flatMap((day) => Object.keys(day[dimension])))];
  const totalOf = (name: string) => days.reduce((sum, day) => sum + (day[dimension][name]?.[metric] ?? 0), 0);
  const sessionsOf = (name: string) => days.reduce((sum, day) => sum + (day[dimension][name]?.sessions ?? 0), 0);
  const ranked = names.toSorted((a, b) => sessionsOf(b) - sessionsOf(a));
  const fits = ranked.length <= SERIES_COLORS.length;
  const shown = fits ? ranked : ranked.slice(0, SERIES_COLORS.length);
  const folded = fits ? [] : ranked.slice(SERIES_COLORS.length);
  const colors = dimension === "by_task" ? taskColors(shown) : modelColors(shown);
  const valueOn = (day: ActivityDay, name: string) => day[dimension][name]?.[metric] ?? 0;
  const series = shown.map((key) => ({ key, total: totalOf(key), color: colors.get(key) ?? OTHER_COLOR }));
  const other = { key: OTHER_SERIES, total: folded.reduce((sum, name) => sum + totalOf(name), 0), color: OTHER_COLOR };
  return {
    series: folded.length > 0 ? [...series, other] : series,
    days: days.map((day) => ({
      date: day.date,
      ...Object.fromEntries(shown.map((name) => [name, valueOn(day, name)])),
      ...(folded.length > 0 && { [OTHER_SERIES]: folded.reduce((sum, name) => sum + valueOn(day, name), 0) }),
    })),
    total: names.reduce((sum, name) => sum + totalOf(name), 0),
  };
};

const isoDay = (date: Date): string => date.toISOString().slice(0, 10);

export const insightsWindow = (now: Date, months = 6): { start_date: string; end_date: string } => ({
  start_date: isoDay(new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth() - (months - 1), 1))),
  end_date: isoDay(now),
});

const utcDay = (day: string): Date => new Date(`${day}T00:00:00Z`);

export const dayLabel = (day: string, language: string): string =>
  utcDay(day).toLocaleDateString(language, { month: "short", day: "numeric", timeZone: "UTC" });

export const periodLabel = (start: string, end: string, language: string, withYear = true): string => {
  const options = { month: "short", day: "numeric", year: withYear ? "numeric" : undefined, timeZone: "UTC" } as const;
  return new Intl.DateTimeFormat(language, options).formatRange(utcDay(start), utcDay(end));
};

export const monthLabel = (month: string, language: string): string => {
  const [year, monthIndex] = month.split("-").map(Number);
  if (!year || !monthIndex) return month;
  return new Date(Date.UTC(year, monthIndex - 1, 1)).toLocaleString(language, { month: "short", timeZone: "UTC" });
};
