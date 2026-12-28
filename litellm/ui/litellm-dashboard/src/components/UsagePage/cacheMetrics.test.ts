import { describe, expect, it } from "vitest";
import {
  aggregateCacheHitRate,
  buildDailyCacheHitRateSeries,
  cacheHitRatio,
  calculateCacheHitRate,
  formatCacheHitRate,
  formatCacheHitRateTick,
  netCacheSavingsRate,
  positiveCacheSavingsRate,
  uncachedPromptRatio,
  uncachedPromptTokens,
} from "./cacheMetrics";

describe("cacheMetrics", () => {
  it("computes hit rate from reads and uncached share after subtracting reads and writes", () => {
    expect(cacheHitRatio(10000, 5450)).toBeCloseTo(0.545, 6);
    expect(uncachedPromptTokens(10000, 5450, 2000)).toBe(2550);
    expect(uncachedPromptRatio(10000, 5450, 2000)).toBeCloseTo(0.255, 6);
  });

  it("returns zero ratios when total input is zero", () => {
    expect(cacheHitRatio(0, 0)).toBe(0);
    expect(uncachedPromptTokens(0, 0, 0)).toBe(0);
    expect(uncachedPromptRatio(0, 0, 0)).toBe(0);
  });

  it("clamps uncached tokens and ratio to zero when reads and writes cover or exceed input", () => {
    expect(uncachedPromptTokens(5000, 0, 5000)).toBe(0);
    expect(uncachedPromptRatio(5000, 0, 5000)).toBe(0);
    expect(uncachedPromptTokens(5000, 4000, 2000)).toBe(0);
    expect(uncachedPromptRatio(5000, 4000, 2000)).toBe(0);
  });

  it("returns null savings rate when there are no cached tokens or savings are non-positive", () => {
    expect(netCacheSavingsRate(0, 10)).toBeNull();
    expect(positiveCacheSavingsRate(1000, 0)).toBeNull();
    expect(positiveCacheSavingsRate(1000, -0.5)).toBeNull();
    expect(positiveCacheSavingsRate(1000, 2.5)).toBeCloseTo(0.0025, 6);
  });

  it("computes cache hit rate from cache read input tokens over prompt tokens", () => {
    expect(calculateCacheHitRate(500, 2000)).toBe(25);
    expect(calculateCacheHitRate(0, 2000)).toBe(0);
    expect(calculateCacheHitRate(2000, 2000)).toBe(100);
  });

  it("returns null when prompt tokens are zero or non-positive", () => {
    expect(calculateCacheHitRate(500, 0)).toBeNull();
    expect(calculateCacheHitRate(0, 0)).toBeNull();
    expect(calculateCacheHitRate(100, -50)).toBeNull();
    expect(calculateCacheHitRate(100, Number.NaN)).toBeNull();
  });

  it("uses weighted aggregation across entries rather than averaging percentages", () => {
    const rate = aggregateCacheHitRate([
      { cache_read_input_tokens: 950, prompt_tokens: 1000, completion_tokens: 5000 },
      { cache_read_input_tokens: 4500, prompt_tokens: 9000, completion_tokens: 20000 },
    ]);

    expect(rate).toBeCloseTo(54.5, 6);
    expect(formatCacheHitRate(rate)).toBe("54.5%");
  });

  it("excludes completion tokens from the denominator", () => {
    const series = buildDailyCacheHitRateSeries([
      {
        date: "2026-12-01",
        metrics: {
          prompt_tokens: 1000,
          completion_tokens: 9000,
          cache_read_input_tokens: 400,
          cache_creation_input_tokens: 200,
        },
      },
    ]);

    expect(series).toEqual([
      {
        date: "2026-12-01",
        cache_hit_rate: 40,
        cache_read_input_tokens: 400,
        cache_creation_input_tokens: 200,
        prompt_tokens: 1000,
      },
    ]);
  });

  it("buckets duplicate dates with weighted aggregation and sorts chronologically", () => {
    const series = buildDailyCacheHitRateSeries([
      {
        date: "2026-12-02",
        metrics: { prompt_tokens: 0, cache_read_input_tokens: 0, cache_creation_input_tokens: 0 },
      },
      {
        date: "2026-12-01",
        metrics: { prompt_tokens: 1000, cache_read_input_tokens: 950, cache_creation_input_tokens: 100 },
      },
      {
        date: "2026-12-01",
        metrics: { prompt_tokens: 9000, cache_read_input_tokens: 4500, cache_creation_input_tokens: 300 },
      },
    ]);

    const expectedFirstBucket = {
      date: "2026-12-01",
      cache_hit_rate: 54.5,
      cache_read_input_tokens: 5450,
      cache_creation_input_tokens: 400,
      prompt_tokens: 10000,
    };
    const expectedSecondBucket = {
      date: "2026-12-02",
      cache_hit_rate: null,
      cache_read_input_tokens: 0,
      cache_creation_input_tokens: 0,
      prompt_tokens: 0,
    };
    expect(series).toHaveLength(2);
    expect(series[0]).toEqual(expectedFirstBucket);
    expect(series[1]).toEqual(expectedSecondBucket);
  });

  it("formats hit rates and axis ticks with No data for null values", () => {
    expect(formatCacheHitRate(54.5)).toBe("54.5%");
    expect(formatCacheHitRate(0)).toBe("0.0%");
    expect(formatCacheHitRate(null)).toBe("No data");
    expect(formatCacheHitRate(undefined)).toBe("No data");
    expect(formatCacheHitRateTick(50)).toBe("50%");
    expect(formatCacheHitRateTick(54.5)).toBe("54.5%");
  });
});
