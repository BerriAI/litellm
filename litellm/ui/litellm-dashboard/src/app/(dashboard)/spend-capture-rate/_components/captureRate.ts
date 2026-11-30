import { productNames } from "@/i18n/untranslated/productNames";
import type { components } from "@/lib/http/schema";

export type CaptureRateReport = components["schemas"]["CaptureRateReport"];
export type CaptureRateProvider = CaptureRateReport["provider"];
export const CAPTURE_RATE_PROVIDERS = ["openai", "bedrock", "azure"] as const satisfies readonly CaptureRateProvider[];
export const CAPTURE_RATE_PROVIDER_NAMES: Record<CaptureRateProvider, string> = {
  openai: productNames.openAI,
  bedrock: productNames.amazonBedrock,
  azure: productNames.azure,
};
export type CaptureRateStatus = "healthy" | "below" | "above" | "no_bill";

export const DEFAULT_THRESHOLD = 0.9;
const DEFAULT_WINDOW_DAYS = 7;
const DAY_MS = 24 * 60 * 60 * 1000;

const utcDay = (date: Date): string => date.toISOString().slice(0, 10);

export const isUtcDay = (value: string): boolean => {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(value)) return false;
  const date = new Date(`${value}T00:00:00Z`);
  return Number.isFinite(date.getTime()) && utcDay(date) === value;
};

export const defaultWindow = (now: Date): { start: string; end: string } => {
  const end = new Date(now.getTime() - DAY_MS);
  return { start: utcDay(new Date(end.getTime() - (DEFAULT_WINDOW_DAYS - 1) * DAY_MS)), end: utcDay(end) };
};

export const captureRateStatus = (
  report: Pick<CaptureRateReport, "capture_rate" | "below_threshold" | "above_threshold">,
): CaptureRateStatus => {
  if (report.capture_rate === null) return "no_bill";
  if (report.below_threshold) return "below";
  if (report.above_threshold) return "above";
  return "healthy";
};

export const dayStatus = (rate: number | null, threshold: number, upperThreshold: number | null): CaptureRateStatus => {
  if (rate === null) return "no_bill";
  if (rate < threshold) return "below";
  if (upperThreshold !== null && rate > upperThreshold) return "above";
  return "healthy";
};

export const formatRate = (rate: number | null): string => (rate === null ? "-" : `${(rate * 100).toFixed(1)}%`);

export const formatUsd = (value: number): string =>
  `$${value.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;

export const spendGap = (report: Pick<CaptureRateReport, "captured_spend" | "provider_spend">) => {
  const untracked = report.provider_spend - report.captured_spend;
  return { direction: untracked < 0 ? ("over" as const) : ("under" as const), amount: formatUsd(Math.abs(untracked)) };
};

export interface CaptureRateQuery {
  provider: CaptureRateProvider;
  start_date: string;
  end_date: string;
  threshold: number;
  upper_threshold?: number;
}

export const toCaptureRateQuery = (input: {
  provider: CaptureRateProvider;
  start: string;
  end: string;
  threshold: number;
  upper: number | null;
}): CaptureRateQuery | null => {
  if (!isUtcDay(input.start) || !isUtcDay(input.end) || input.start > input.end) return null;
  if (!(input.threshold > 0 && input.threshold <= 1)) return null;
  if (input.upper !== null && !(input.upper > 1)) return null;
  return {
    provider: input.provider,
    start_date: input.start,
    end_date: input.end,
    threshold: input.threshold,
    ...(input.upper !== null && { upper_threshold: input.upper }),
  };
};
