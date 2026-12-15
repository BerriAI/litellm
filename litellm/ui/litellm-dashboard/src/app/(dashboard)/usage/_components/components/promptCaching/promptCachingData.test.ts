import { describe, expect, it } from "vitest";
import type { DailyData, KeyMetadata, SpendMetrics } from "@/components/UsagePage/types";
import { computePromptCachingAnalytics } from "./promptCachingData";
import { computeCacheLeakage } from "@/app/(dashboard)/cost-optimization/_components/costOptimizationUtils";
import { colorForModel, formatDayLabel, modelColorMap } from "../overview/overviewData";

function makeMetrics(overrides: Partial<SpendMetrics> = {}): SpendMetrics {
  return {
    spend: 10,
    prompt_tokens: 1_000_000,
    completion_tokens: 100_000,
    total_tokens: 1_100_000,
    api_requests: 100,
    successful_requests: 100,
    failed_requests: 0,
    cache_read_input_tokens: 0,
    cache_creation_input_tokens: 0,
    prompt_caching_savings_spend: 0,
    ...overrides,
  };
}

function makeDay(
  date: string,
  modelGroups: Record<
    string,
    {
      metrics: Partial<SpendMetrics>;
      api_key_breakdown?: Record<string, { metrics: Partial<SpendMetrics>; metadata: Partial<KeyMetadata> }>;
    }
  >,
): DailyData {
  const entries = Object.fromEntries(
    Object.entries(modelGroups).map(([name, cfg]) => [
      name,
      {
        metrics: makeMetrics(cfg.metrics),
        metadata: {},
        api_key_breakdown: Object.fromEntries(
          Object.entries(cfg.api_key_breakdown ?? {}).map(([key, value]) => [
            key,
            {
              metrics: makeMetrics(value.metrics),
              metadata: { key_alias: null, team_id: null, ...value.metadata },
            },
          ]),
        ),
      },
    ]),
  );

  return {
    date,
    metrics: makeMetrics(),
    breakdown: {
      models: entries,
      model_groups: entries,
      mcp_servers: {},
      providers: {},
      api_keys: {},
      entities: {},
    },
  };
}

describe("computePromptCachingAnalytics", () => {
  it("should flag low hit-rate models, new launches, and regressions", () => {
    const days: DailyData[] = [
      makeDay("2026-11-20", {
        "claude-sonnet-5-5": {
          metrics: { prompt_tokens: 1_000_000, cache_read_input_tokens: 800_000, prompt_caching_savings_spend: 2.0 },
        },
        "gemini-3.8-flash": {
          metrics: { prompt_tokens: 1_000_000, cache_read_input_tokens: 700_000, prompt_caching_savings_spend: 0.5 },
        },
      }),
      makeDay("2026-11-21", {
        "claude-sonnet-5-5": {
          metrics: { prompt_tokens: 1_000_000, cache_read_input_tokens: 820_000, prompt_caching_savings_spend: 2.1 },
        },
        "gemini-3.8-flash": {
          metrics: { prompt_tokens: 1_000_000, cache_read_input_tokens: 680_000, prompt_caching_savings_spend: 0.45 },
        },
      }),
      makeDay("2026-11-22", {
        "claude-sonnet-5-5": {
          metrics: { prompt_tokens: 1_000_000, cache_read_input_tokens: 790_000, prompt_caching_savings_spend: 1.9 },
        },
        "gemini-3.8-flash": {
          metrics: { prompt_tokens: 1_000_000, cache_read_input_tokens: 650_000, prompt_caching_savings_spend: 0.4 },
        },
      }),
      makeDay("2026-11-23", {
        "claude-sonnet-5-5": {
          metrics: { prompt_tokens: 1_000_000, cache_read_input_tokens: 810_000, prompt_caching_savings_spend: 2.0 },
        },
        "gemini-3.8-flash": {
          metrics: { prompt_tokens: 1_000_000, cache_read_input_tokens: 200_000, prompt_caching_savings_spend: 0.1 },
        },
      }),
      makeDay("2026-11-24", {
        "claude-sonnet-5-5": {
          metrics: { prompt_tokens: 1_000_000, cache_read_input_tokens: 800_000, prompt_caching_savings_spend: 2.0 },
        },
        "gemini-3.8-flash": {
          metrics: { prompt_tokens: 1_000_000, cache_read_input_tokens: 180_000, prompt_caching_savings_spend: 0.08 },
        },
        "gemini-hydrogen": {
          metrics: { prompt_tokens: 2_000_000, cache_read_input_tokens: 30_000, cache_creation_input_tokens: 10_000 },
          api_key_breakdown: {
            "key-hash-1": {
              metrics: { prompt_tokens: 1_500_000, cache_read_input_tokens: 15_000 },
              metadata: { key_alias: "prod-search-agent" },
            },
          },
        },
      }),
      makeDay("2026-11-25", {
        "claude-sonnet-5-5": {
          metrics: { prompt_tokens: 1_000_000, cache_read_input_tokens: 810_000, prompt_caching_savings_spend: 2.0 },
        },
        "gemini-3.8-flash": {
          metrics: { prompt_tokens: 1_000_000, cache_read_input_tokens: 150_000, prompt_caching_savings_spend: 0.07 },
        },
        "gemini-hydrogen": {
          metrics: { prompt_tokens: 2_000_000, cache_read_input_tokens: 40_000, cache_creation_input_tokens: 10_000 },
          api_key_breakdown: {
            "key-hash-1": {
              metrics: { prompt_tokens: 1_500_000, cache_read_input_tokens: 20_000 },
              metadata: { key_alias: "prod-search-agent" },
            },
          },
        },
      }),
    ];

    const analytics = computePromptCachingAnalytics(days, "model_groups", 20);

    expect(analytics.rows.map((r) => r.model)).toEqual(["gemini-hydrogen", "gemini-3.8-flash", "claude-sonnet-5-5"]);

    const hydrogen = analytics.rows[0];
    expect(hydrogen.provider).toBe("gemini");
    expect(hydrogen.isLow).toBe(true);
    expect(hydrogen.isNew).toBe(true);
    expect(hydrogen.isFlagged).toBe(true);
    expect(hydrogen.hitRate).toBe(1.8);
    expect(hydrogen.topKeys[0]?.keyAlias).toBe("prod-search-agent");
    expect(hydrogen.estMissedSavings).toBeGreaterThan(0);

    const flash = analytics.rows[1];
    expect(flash.isRegression).toBe(true);
    expect(flash.isFlagged).toBe(true);
    expect(flash.deltaPct).not.toBeNull();
    expect(flash.deltaPct!).toBeLessThan(-40);

    const claude = analytics.rows[2];
    expect(claude.provider).toBe("anthropic");
    expect(claude.isFlagged).toBe(false);

    expect(analytics.flaggedRows.map((r) => r.model)).toEqual(["gemini-hydrogen", "gemini-3.8-flash"]);
    expect(analytics.rows.filter((r) => r.isNew && r.isLow).map((r) => r.model)).toEqual(["gemini-hydrogen"]);
    expect(analytics.rows.filter((r) => r.isRegression).map((r) => r.model)).toEqual(["gemini-3.8-flash"]);
  });

  it("should re-evaluate low-cache flags when thresholdPct changes", () => {
    const days: DailyData[] = [
      makeDay("2026-11-25", {
        "o4-mini": {
          metrics: { prompt_tokens: 1_000_000, cache_read_input_tokens: 250_000 },
        },
      }),
    ];

    const strict = computePromptCachingAnalytics(days, "model_groups", 30);
    const relaxed = computePromptCachingAnalytics(days, "model_groups", 20);

    expect(strict.rows[0]?.isLow).toBe(true);
    expect(relaxed.rows[0]?.isLow).toBe(false);
  });

  it("keeps the read rate but does not flag low cache when writes bring coverage above the threshold", () => {
    const day = makeDay("2026-11-25", {
      "write-heavy": {
        metrics: {
          prompt_tokens: 100_000,
          cache_read_input_tokens: 13_000,
          cache_creation_input_tokens: 25_000,
          prompt_caching_savings_spend: 38,
        },
      },
    });

    const analytics = computePromptCachingAnalytics([day]);

    const expected = { hitRate: 13, uncachedTokens: 62_000, estMissedSavings: 62, isLow: false };
    expect(analytics.rows[0]).toMatchObject(expected);
    expect(analytics.flaggedRows).toEqual([]);
    expect(analytics.dailySparklines[0]).toMatchObject({ flaggedModels: 0 });
  });

  it("flags a large drop only when the later share is below the alert threshold", () => {
    const days = [0, 1, 2, 3].map((index) =>
      makeDay(`2026-11-${20 + index}`, {
        "stays-above": { metrics: { cache_read_input_tokens: index < 2 ? 1_000_000 : 790_000 } },
        "exactly-at-threshold": { metrics: { cache_read_input_tokens: index < 2 ? 410_000 : 200_000 } },
        "falls-below": { metrics: { cache_read_input_tokens: index < 2 ? 400_000 : 190_000 } },
      }),
    );

    const analytics = computePromptCachingAnalytics(days);

    expect(analytics.rows.find((row) => row.model === "stays-above")).toMatchObject({
      deltaPct: -21,
      isRegression: false,
    });
    expect(analytics.rows.find((row) => row.model === "exactly-at-threshold")).toMatchObject({
      deltaPct: -21,
      isRegression: false,
    });
    expect(analytics.flaggedRows).toMatchObject([{ model: "falls-below", deltaPct: -21, isRegression: true }]);
  });

  it("does not flag a read-rate drop when recent cache writes keep coverage above the threshold", () => {
    const days = [0, 1, 2, 3].map((index) =>
      makeDay(`2026-11-${20 + index}`, {
        "write-heavy": {
          metrics: {
            cache_read_input_tokens: index < 2 ? 700_000 : 100_000,
            cache_creation_input_tokens: index < 2 ? 0 : 200_000,
            prompt_caching_savings_spend: 5,
          },
        },
      }),
    );

    const analytics = computePromptCachingAnalytics(days);

    expect(analytics.rows[0]).toMatchObject({ hitRate: 40, deltaPct: -60, isRegression: false });
    expect(analytics.summary.regressionCount).toBe(0);
    expect(analytics.flaggedRows).toEqual([]);
  });

  it("suppresses alerts when estimated missed savings round below one dollar", () => {
    const day = makeDay("2026-11-25", {
      benchmark: {
        metrics: { prompt_tokens: 1_000_000, cache_read_input_tokens: 1_000_000, prompt_caching_savings_spend: 10 },
      },
      "under-one-dollar": { metrics: { prompt_tokens: 8_000 } },
      "one-dollar": { metrics: { prompt_tokens: 100_000 } },
    });

    const analytics = computePromptCachingAnalytics([day]);

    expect(analytics.rows.find((row) => row.model === "under-one-dollar")).toMatchObject({
      estMissedSavings: 0.08,
      isFlagged: false,
    });
    expect(analytics.flaggedRows).toMatchObject([{ model: "one-dollar", estMissedSavings: 1 }]);
    expect(analytics.dailySparklines[0]).toMatchObject({ flaggedModels: 1 });
  });

  it("should preserve date and label aliases in chart values and model labels", () => {
    const days = [
      makeDay("2026-11-25", {
        date: { metrics: { prompt_tokens: 100, cache_read_input_tokens: 10 } },
        label: { metrics: { prompt_tokens: 100, cache_read_input_tokens: 40 } },
        "deployment/model.with.dots": { metrics: { prompt_tokens: 100, cache_read_input_tokens: 70 } },
      }),
    ];

    const analytics = computePromptCachingAnalytics(days);
    const point = analytics.trend.data[0];
    const colors = modelColorMap(days);

    expect(point.date).toBe(days[0].date);
    expect(point.label).toBe(formatDayLabel(days[0].date));
    expect(new Set(analytics.trend.labels)).toEqual(new Set(Object.keys(days[0].breakdown.model_groups)));
    for (const [index, model] of analytics.trend.labels.entries()) {
      const row = analytics.rows.find((entry) => entry.model === model);
      expect(point[analytics.trend.keys[index]]).toBe(row?.hitRate);
      expect(analytics.trend.colors[index]).toBe(colorForModel(model, colors));
    }
  });

  it("should use model groups and a 20 percent alert threshold when options are omitted", () => {
    const day = makeDay("2026-11-25", {
      low: { metrics: { prompt_tokens: 100, cache_read_input_tokens: 19 } },
      boundary: { metrics: { prompt_tokens: 100, cache_read_input_tokens: 20 } },
    });
    day.breakdown.models = {
      deployment: { metrics: makeMetrics(), metadata: {}, api_key_breakdown: {} },
    };

    const analytics = computePromptCachingAnalytics([day]);

    expect(analytics.rows.map((row) => row.model)).toEqual(["low", "boundary"]);
    expect(analytics.flaggedRows.map((row) => row.model)).toEqual(["low"]);
    expect(computePromptCachingAnalytics([day], "models").rows[0]?.model).toBe("deployment");
  });

  it("should agree with cost optimization on blended savings and uncached tokens", () => {
    const days = [
      makeDay("2026-11-25", {
        cached: {
          metrics: {
            prompt_tokens: 2000,
            cache_read_input_tokens: 800,
            cache_creation_input_tokens: 200,
            prompt_caching_savings_spend: 2,
          },
        },
        uncached: { metrics: { prompt_tokens: 500 } },
      }),
    ];
    const analytics = computePromptCachingAnalytics(days);
    const leakage = computeCacheLeakage(days, "model");

    for (const row of analytics.rows) {
      const existing = leakage.rows.find((entry) => entry.id === row.model);
      expect(row.uncachedTokens).toBe(existing?.uncachedPromptTokens);
      expect(row.hitRate).toBe((existing?.cacheHitRatio ?? 0) * 100);
      expect(row.estMissedSavings).toBe(existing?.potentialSavings);
    }
    expect(analytics.summary.totalEstMissedSavings).toBe(3);
  });

  it.each([0, -1])("should leave estimates unavailable when net savings are %s", (savings) => {
    const days = [
      makeDay("2026-11-25", {
        writer: {
          metrics: {
            prompt_tokens: 2000,
            cache_read_input_tokens: 100,
            cache_creation_input_tokens: 1500,
            prompt_caching_savings_spend: savings,
          },
        },
        uncached: { metrics: { prompt_tokens: 500 } },
      }),
    ];

    const analytics = computePromptCachingAnalytics(days);

    expect(analytics.rows.every((row) => row.estMissedSavings === null)).toBe(true);
    expect(analytics.summary.totalEstMissedSavings).toBe(0);
  });

  it("should return empty analytics without cache usage or model data", () => {
    const analytics = computePromptCachingAnalytics([]);

    expect(analytics.rows).toEqual([]);
    expect(analytics.flaggedRows).toEqual([]);
    expect(analytics.trend.data).toEqual([]);
    expect(analytics.summary.overallHitRate).toBe(0);
    expect(analytics.summary.deltaPct).toBeNull();
  });
});
