import { describe, expect, it } from "vitest";

import {
  cacheHitRatio,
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
});
