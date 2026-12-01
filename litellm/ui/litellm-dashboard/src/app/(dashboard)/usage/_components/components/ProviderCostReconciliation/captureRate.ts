import { productNames } from "@/i18n/untranslated/productNames";
import type { components } from "@/lib/http/schema";

export type CaptureRateReport = components["schemas"]["CaptureRateReport"];
export type CaptureRateProvider = CaptureRateReport["provider"];
export const CAPTURE_RATE_PROVIDERS = [
  "openai",
  "bedrock",
  "azure",
  "vertex_ai",
] as const satisfies readonly CaptureRateProvider[];
export const CAPTURE_RATE_PROVIDER_NAMES: Record<CaptureRateProvider, string> = {
  openai: productNames.openAI,
  bedrock: productNames.amazonBedrock,
  azure: productNames.azure,
  vertex_ai: productNames.vertexAI,
};
export type CaptureRateStatus = "healthy" | "below" | "above" | "no_bill";

export const DEFAULT_THRESHOLD = 0.9;
export const DEFAULT_UPPER_THRESHOLD = 1.1;
export const DEFAULT_SETTLE_DAYS = 3;
export const DEFAULT_WINDOW_DAYS = 30;
export const WINDOW_PRESETS = [7, 30, 90] as const;
const DAY_MS = 24 * 60 * 60 * 1000;

const utcDay = (date: Date): string => date.toISOString().slice(0, 10);
const shiftDay = (day: string, days: number): string =>
  utcDay(new Date(Date.parse(`${day}T00:00:00Z`) + days * DAY_MS));

export const isUtcDay = (value: string): boolean => {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(value)) return false;
  const date = new Date(`${value}T00:00:00Z`);
  return Number.isFinite(date.getTime()) && utcDay(date) === value;
};

/** The `days` UTC days ending today. */
export const defaultWindow = (now: Date, days: number = DEFAULT_WINDOW_DAYS): { start: string; end: string } => {
  const end = utcDay(now);
  return { start: shiftDay(end, 1 - days), end };
};

/** The last UTC day whose provider bill has settled. */
export const lastFinalDay = (now: Date, settleDays: number): string => shiftDay(utcDay(now), -settleDays);

export const dayStatus = (rate: number | null, threshold: number, upperThreshold: number | null): CaptureRateStatus => {
  if (rate === null) return "no_bill";
  if (rate < threshold) return "below";
  if (upperThreshold !== null && rate > upperThreshold) return "above";
  return "healthy";
};

export const formatRate = (rate: number | null): string => (rate === null ? "-" : `${(rate * 100).toFixed(1)}%`);

export const formatUsd = (value: number): string =>
  `$${value.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;

/** Which side of a billed-minus-tracked gap is larger, once it is rounded to the cent that is displayed. */
export const gapDirection = (difference: number): "billedMore" | "trackedMore" | "none" => {
  if (Math.abs(difference) < 0.005) return "none";
  return difference > 0 ? "billedMore" : "trackedMore";
};

const GAP_SIGNS = { billedMore: "+", trackedMore: "-", none: "" } as const;

/** Signed dollars, e.g. `+$12.00` when the provider billed more than LiteLLM tracked; a matched bill has no sign. */
export const formatSignedUsd = (value: number): string =>
  `${GAP_SIGNS[gapDirection(value)]}${formatUsd(Math.abs(value))}`;

export interface ProviderOutcome {
  provider: CaptureRateProvider;
  /** Absent while the bill cannot be read, e.g. the provider has no billing access configured. */
  report?: CaptureRateReport;
}

export interface ReconciledTotals {
  tracked: number;
  billed: number;
  /** Billed minus tracked: positive when the provider billed more than LiteLLM tracked. */
  difference: number;
  rate: number | null;
}

const totalsOf = (days: readonly { captured_spend: number; provider_spend: number }[]): ReconciledTotals => {
  const tracked = days.reduce((sum, day) => sum + day.captured_spend, 0);
  const billed = days.reduce((sum, day) => sum + day.provider_spend, 0);
  return { tracked, billed, difference: billed - tracked, rate: billed > 0 ? tracked / billed : null };
};

/** Totals over the settled days only, so a bill that is still filling in does not read as a gap. */
export const finalTotals = (report: CaptureRateReport, finalDay: string): ReconciledTotals =>
  totalsOf(report.days.filter((day) => day.date <= finalDay));

export const overallTotals = (outcomes: readonly ProviderOutcome[], finalDay: string): ReconciledTotals =>
  totalsOf(outcomes.flatMap(({ report }) => report?.days.filter((day) => day.date <= finalDay) ?? []));

export const pendingDays = (
  start: string,
  end: string,
  finalDay: string,
): { first: string; last: string; count: number } | null => {
  if (end <= finalDay) return null;
  const first = start > finalDay ? start : shiftDay(finalDay, 1);
  return { first, last: end, count: (Date.parse(end) - Date.parse(first)) / DAY_MS + 1 };
};

export type DailyChartRow = { date: string; pending: boolean; billed: number; difference: number | null } & Partial<
  Record<CaptureRateProvider, number>
>;

/** One row per UTC day: tracked spend per connected provider, the summed bill, and billed minus tracked. */
export const dailyChartRows = (outcomes: readonly ProviderOutcome[], finalDay: string): DailyChartRow[] => {
  const rows = new Map<string, DailyChartRow>();
  for (const { provider, report } of outcomes) {
    for (const day of report?.days ?? []) {
      const pending = day.date > finalDay;
      const row = rows.get(day.date) ?? { date: day.date, pending, billed: 0, difference: pending ? null : 0 };
      row[provider] = day.captured_spend;
      row.billed += day.provider_spend;
      if (row.difference !== null) row.difference += day.provider_spend - day.captured_spend;
      rows.set(day.date, row);
    }
  }
  return [...rows.values()].sort((a, b) => a.date.localeCompare(b.date));
};

export interface CaptureRateQuery {
  provider: CaptureRateProvider;
  start_date: string;
  end_date: string;
  threshold: number;
  upper_threshold?: number;
}

export const toCaptureRateQuery = (input: {
  start: string;
  end: string;
  threshold: number;
  upper: number | null;
}): Omit<CaptureRateQuery, "provider"> | null => {
  if (!isUtcDay(input.start) || !isUtcDay(input.end) || input.start > input.end) return null;
  if (!(input.threshold > 0 && input.threshold <= 1)) return null;
  if (input.upper !== null && !(input.upper > 1)) return null;
  return {
    start_date: input.start,
    end_date: input.end,
    threshold: input.threshold,
    ...(input.upper !== null && { upper_threshold: input.upper }),
  };
};
