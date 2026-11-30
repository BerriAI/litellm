import { describe, expect, it } from "vitest";
import type { DailyData, SpendMetrics } from "@/components/UsagePage/types";
import { computePromptCachingAnalytics } from "./promptCachingData";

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
      api_key_breakdown?: Record<string, { metrics: Partial<SpendMetrics>; metadata: { key_alias?: string } }>;
    }
  >,
): DailyData {
  const entries = Object.fromEntries(
    Object.entries(modelGroups).map(([name, cfg]) => [
      name,
      {
        metrics: makeMetrics(cfg.metrics),
        metadata: {},
        ...(cfg.api_key_breakdown
          ? {
              api_key_breakdown: Object.fromEntries(
                Object.entries(cfg.api_key_breakdown).map(([k, v]) => [
                  k,
                  { metrics: makeMetrics(v.metrics), metadata: v.metadata },
                ]),
              ),
            }
          : {}),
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
  it("flags low hit-rate models, new launches, and regressions with provider logos", () => {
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

    expect(analytics.rows.map((r) => r.model)).toEqual([
      "gemini-hydrogen",
      "gemini-3.8-flash",
      "claude-sonnet-5-5",
    ]);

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

  it("re-evaluates low-cache flags when thresholdPct changes", () => {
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

  it("avoids duplicating provider prefix in configSnippet when model already includes provider", () => {
    const days: DailyData[] = [
      makeDay("2026-11-25", {
        "gemini/gemini-hydrogen": {
          metrics: { prompt_tokens: 1_000_000, cache_read_input_tokens: 10_000 },
        },
      }),
    ];

    const analytics = computePromptCachingAnalytics(days, "models", 20);
    expect(analytics.rows[0]?.configSnippet).toContain("model: gemini/gemini-hydrogen");
    expect(analytics.rows[0]?.configSnippet).not.toContain("gemini/gemini/");
    expect(analytics.dailySparklines).toHaveLength(1);
    expect(analytics.dailySparklines[0]?.flaggedModels).toBe(1);
  });
});
