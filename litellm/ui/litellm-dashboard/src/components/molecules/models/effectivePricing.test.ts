import { describe, expect, it } from "vitest";

import { effectivePrices, formatRate } from "./effectivePricing";

describe("effectivePrices", () => {
  it("lists every set price with its source and skips unset prices and non-price fields", () => {
    const modelInfo = {
      id: "abc",
      max_tokens: 1000,
      pricing_overrides: ["input_cost_per_token"],
      output_cost_per_token: 0.000015,
      input_cost_per_token: 0.000009,
      cache_read_input_token_cost: 0.00000025,
      input_cost_per_token_above_272k_tokens: 0.000005,
      output_cost_per_image: 0.04,
      cache_creation_input_token_cost: null,
      tiered_pricing: null,
    };
    const prices = effectivePrices(modelInfo);

    expect(prices).toEqual([
      { field: "input_cost_per_token", rate: 0.000009, perMillionTokens: true, source: "custom" },
      { field: "input_cost_per_token_above_272k_tokens", rate: 0.000005, perMillionTokens: true, source: "costMap" },
      { field: "output_cost_per_image", rate: 0.04, perMillionTokens: false, source: "costMap" },
      { field: "output_cost_per_token", rate: 0.000015, perMillionTokens: true, source: "costMap" },
      { field: "cache_read_input_token_cost", rate: 0.00000025, perMillionTokens: true, source: "costMap" },
    ]);
  });

  it("returns no rows for a model without model info", () => {
    expect(effectivePrices(undefined)).toEqual([]);
  });
});

describe("formatRate", () => {
  it("shows token prices per million tokens without float noise", () => {
    expect(formatRate({ rate: 0.0000025, perMillionTokens: true })).toBe("2.5");
    expect(formatRate({ rate: 0.00001125, perMillionTokens: true })).toBe("11.25");
  });

  it("shows other prices as they are", () => {
    expect(formatRate({ rate: 0.04, perMillionTokens: false })).toBe("0.04");
  });
});
