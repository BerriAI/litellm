import { formatCompactUsd } from "@/app/(dashboard)/usage/_components/components/overview/overviewData";
import type { SpendInsights, TaskSpendMap } from "./spendInsightsApi";

/** Sub-cent spend keeps three significant digits so a handful of requests still reads as a change. */
export const spendUsd = (value: number): string =>
  value > 0 && value < 0.01 ? `$${value.toPrecision(3)}` : formatCompactUsd(value);

export interface TaskShare {
  task: string;
  spend: number;
  share: number;
}

export const taskShares = (byTask: SpendInsights["by_task"]): TaskShare[] => {
  const total = byTask.reduce((sum, row) => sum + row.spend, 0);
  if (total <= 0) return [];
  return byTask
    .filter((row) => row.spend > 0)
    .map((row) => ({ task: row.task, spend: row.spend, share: (row.spend / total) * 100 }))
    .sort((a, b) => b.spend - a.spend);
};

export interface SpendKpis {
  spend: number;
  tokens: number;
  costPerSession: number | null;
  costPerMillionTokens: number | null;
}

export const spendKpis = ({ total_spend, total_tokens, sessions }: SpendInsights): SpendKpis => ({
  spend: total_spend,
  tokens: total_tokens,
  costPerSession: sessions > 0 ? total_spend / sessions : null,
  costPerMillionTokens: total_tokens > 0 ? (total_spend / total_tokens) * 1_000_000 : null,
});

export type SpendSummary =
  | { kind: "single"; task: string; labeledSpend: number }
  | { kind: "top_two"; first: string; second: string; share: number; labeledSpend: number };

export const spendSummary = (insights: SpendInsights): SpendSummary | null => {
  const [first, second] = taskShares(insights.by_task);
  if (!first) return null;
  if (!second) return { kind: "single", task: first.task, labeledSpend: insights.labeled_spend };
  return {
    kind: "top_two",
    first: first.task,
    second: second.task,
    share: Math.round(first.share + second.share),
    labeledSpend: insights.labeled_spend,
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

export const heatmapMax = (rows: readonly { by_task: TaskSpendMap }[]): number =>
  Math.max(0, ...rows.flatMap((row) => Object.values(row.by_task)));

/** Cell opacity in [0, 1]; empty cells stay blank and any spend stays visible. */
export const cellIntensity = (spend: number | undefined, max: number): number => {
  if (!spend || spend <= 0 || max <= 0) return 0;
  return Math.max(0.08, Math.min(1, spend / max));
};

const isoDay = (date: Date): string => date.toISOString().slice(0, 10);

/** The fixed window the page reports on: the current month plus the five before it. */
export const insightsWindow = (now: Date, months = 6): { start_date: string; end_date: string } => ({
  start_date: isoDay(new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth() - (months - 1), 1))),
  end_date: isoDay(now),
});

export const monthLabel = (month: string, language: string): string => {
  const [year, monthIndex] = month.split("-").map(Number);
  if (!year || !monthIndex) return month;
  return new Date(Date.UTC(year, monthIndex - 1, 1)).toLocaleString(language, {
    month: "short",
    year: "2-digit",
    timeZone: "UTC",
  });
};
