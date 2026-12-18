import { describe, expect, it } from "vitest";
import type { DailyData } from "@/components/UsagePage/types";
import { bucketSeries, seriesBy } from "./overviewData";
import { buildRoutingComparison, formatSignedAmount, ROUTING_COMPARISON_SERIES_KEY } from "./routingComparison";

const day = (date: string, spend: number, autorouterSavings?: number): DailyData =>
  ({
    date,
    metrics: {
      spend,
      autorouter_savings_spend: autorouterSavings,
      prompt_tokens: 0,
      completion_tokens: 0,
      total_tokens: 0,
      api_requests: 1,
      successful_requests: 1,
      failed_requests: 0,
      cache_read_input_tokens: 0,
      cache_creation_input_tokens: 0,
    },
    breakdown: {
      models: {},
      model_groups: {
        "claude-haiku-4-5": {
          metrics: {
            spend,
            prompt_tokens: 0,
            completion_tokens: 0,
            total_tokens: 0,
            api_requests: 1,
            successful_requests: 1,
            failed_requests: 0,
            cache_read_input_tokens: 0,
            cache_creation_input_tokens: 0,
          },
          metadata: {},
          api_key_breakdown: {},
        },
      },
      mcp_servers: {},
      providers: {},
      api_keys: {},
      entities: {},
    },
  }) as unknown as DailyData;

describe("buildRoutingComparison", () => {
  it("reports hasData as false when no day has routing savings", () => {
    const results = [day("2026-10-01", 10, 0), day("2026-10-02", 20)];
    const series = seriesBy(results, "model_groups", "spend");
    const comparison = buildRoutingComparison(results, series, "day");

    expect(comparison.hasData).toBe(false);
    const expectedTotals = {
      actualSpend: 30,
      withoutRoutingSpend: 30,
      savedSpend: 0,
      savingsPercent: 0,
    };
    expect(comparison.totals).toEqual(expectedTotals);
    expect(comparison.data[0][ROUTING_COMPARISON_SERIES_KEY]).toBe(0);
    expect(comparison.data[1][ROUTING_COMPARISON_SERIES_KEY]).toBe(0);
  });

  it("attaches positive savings deltas per day and computes counterfactual totals", () => {
    const results = [day("2026-10-02", 40, 20), day("2026-10-01", 10, 5)];
    const series = seriesBy(results, "model_groups", "spend");
    const comparison = buildRoutingComparison(results, series, "day");

    expect(comparison.hasData).toBe(true);
    expect(comparison.data.map((row) => row.date)).toEqual(["2026-10-01", "2026-10-02"]);
    expect(comparison.data[0][ROUTING_COMPARISON_SERIES_KEY]).toBe(5);
    expect(comparison.data[1][ROUTING_COMPARISON_SERIES_KEY]).toBe(20);
    expect(comparison.savingsByBucket.get("2026-10-01")).toBe(5);
    expect(comparison.savingsByBucket.get("2026-10-02")).toBe(20);
    expect(comparison.totals.actualSpend).toBe(50);
    expect(comparison.totals.savedSpend).toBe(25);
    expect(comparison.totals.withoutRoutingSpend).toBe(75);
    expect(comparison.totals.savingsPercent).toBeCloseTo(33.3333, 3);
  });

  it("clamps negative daily savings to 0 for the ghost bar while preserving signed savings in totals and buckets", () => {
    const results = [day("2026-10-01", 10, -2), day("2026-10-02", 20, 8)];
    const series = seriesBy(results, "model_groups", "spend");
    const comparison = buildRoutingComparison(results, series, "day");

    expect(comparison.hasData).toBe(true);
    expect(comparison.data[0][ROUTING_COMPARISON_SERIES_KEY]).toBe(0);
    expect(comparison.data[1][ROUTING_COMPARISON_SERIES_KEY]).toBe(8);
    expect(comparison.savingsByBucket.get("2026-10-01")).toBe(-2);
    expect(comparison.savingsByBucket.get("2026-10-02")).toBe(8);
    expect(comparison.totals.actualSpend).toBe(30);
    expect(comparison.totals.savedSpend).toBe(6);
    expect(comparison.totals.withoutRoutingSpend).toBe(36);
  });

  it("sums routing savings into 7-day weekly buckets matching bucketSeries", () => {
    const results = [day("2026-10-01", 10, 4), day("2026-10-03", 15, 6), day("2026-10-08", 20, 10)];
    const daily = seriesBy(results, "model_groups", "spend");
    const weekly = bucketSeries(daily, "week");
    const comparison = buildRoutingComparison(results, weekly, "week");

    expect(comparison.data).toHaveLength(2);
    expect(comparison.data[0].date).toBe("2026-10-01");
    expect(comparison.data[0][ROUTING_COMPARISON_SERIES_KEY]).toBe(10);
    expect(comparison.savingsByBucket.get("2026-10-01")).toBe(10);
    expect(comparison.data[1].date).toBe("2026-10-08");
    expect(comparison.data[1][ROUTING_COMPARISON_SERIES_KEY]).toBe(10);
    expect(comparison.savingsByBucket.get("2026-10-08")).toBe(10);
    expect(comparison.totals.savedSpend).toBe(20);
    expect(comparison.totals.withoutRoutingSpend).toBe(65);
  });
});

describe("formatSignedAmount", () => {
  const usd = (n: number) => `$${n.toFixed(2)}`;

  it("formats positive, zero, and negative amounts cleanly", () => {
    expect(formatSignedAmount(12.5, usd)).toBe("$12.50");
    expect(formatSignedAmount(0, usd)).toBe("$0.00");
    expect(formatSignedAmount(-3.25, usd)).toBe("-$3.25");
  });
});
