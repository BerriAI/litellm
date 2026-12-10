import type { DailyData } from "@/components/UsagePage/types";
import type { Granularity, Series, SeriesDay } from "./overviewData";

export const ROUTING_COMPARISON_SERIES_KEY = "__routing_comparison_delta";

const DAY_MS = 86_400_000;
const SAVINGS_EPSILON = 1e-9;

export interface RoutingComparisonTotals {
  actualSpend: number;
  withoutRoutingSpend: number;
  savedSpend: number;
  /** Signed percentage vs without-routing spend: positive = % lower, negative = % higher. */
  savingsPercent: number | null;
}

export interface RoutingComparisonSeries {
  data: SeriesDay[];
  savingsByBucket: ReadonlyMap<string, number>;
  totals: RoutingComparisonTotals;
  hasData: boolean;
}

function bucketDateFor(isoDate: string, originMs: number | null, granularity: Granularity): string {
  if (granularity === "day" || originMs === null) return isoDate;
  const parsed = Date.parse(`${isoDate}T00:00:00Z`);
  if (Number.isNaN(parsed)) return isoDate;
  const index = Math.floor((parsed - originMs) / (7 * DAY_MS));
  return new Date(originMs + index * 7 * DAY_MS).toISOString().slice(0, 10);
}

/**
 * Projects daily `autorouter_savings_spend` onto a daily or weekly `Series` so the chart
 * can stack a dashed counterfactual bar above each spend bucket and summarize total savings.
 */
export function buildRoutingComparison(
  results: readonly DailyData[],
  series: Series,
  granularity: Granularity,
): RoutingComparisonSeries {
  const originMs =
    granularity === "week" && series.data.length > 0 ? Date.parse(`${series.data[0].date}T00:00:00Z`) : null;
  const validOriginMs = originMs !== null && !Number.isNaN(originMs) ? originMs : null;

  const savingsAccumulator = new Map<string, number>();
  let actualSpend = 0;
  let savedSpend = 0;
  let hasData = false;

  for (const day of results) {
    const daySpend = day.metrics.spend ?? 0;
    const daySavings = day.metrics.autorouter_savings_spend ?? 0;
    actualSpend += daySpend;
    savedSpend += daySavings;
    if (Math.abs(daySavings) > SAVINGS_EPSILON) {
      hasData = true;
    }
    const bucket = bucketDateFor(day.date, validOriginMs, granularity);
    savingsAccumulator.set(bucket, (savingsAccumulator.get(bucket) ?? 0) + daySavings);
  }

  const savingsByBucket = new Map<string, number>();
  const data: SeriesDay[] = series.data.map((row) => {
    const savings = savingsAccumulator.get(row.date) ?? 0;
    savingsByBucket.set(row.date, savings);
    return {
      ...row,
      [ROUTING_COMPARISON_SERIES_KEY]: savings > 0 ? savings : 0,
    };
  });

  const withoutRoutingSpend = actualSpend + savedSpend;
  const savingsPercent = withoutRoutingSpend > 0 ? (savedSpend / withoutRoutingSpend) * 100 : null;

  return {
    data,
    savingsByBucket,
    totals: {
      actualSpend,
      withoutRoutingSpend,
      savedSpend,
      savingsPercent,
    },
    hasData,
  };
}

export function formatSignedAmount(value: number, formatPositive: (amount: number) => string): string {
  if (value < 0) return `-${formatPositive(Math.abs(value))}`;
  return formatPositive(value);
}
