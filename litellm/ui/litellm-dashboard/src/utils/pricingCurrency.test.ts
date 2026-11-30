import { describe, expect, it } from "vitest";
import {
  asRecord,
  isPositiveUsdRate,
  pricesInSourceCurrency,
  readPricingSource,
  type PricingSource,
} from "./pricingCurrency";

const halfRateSource: PricingSource = {
  currency: "EUR",
  usd_per_currency_unit: "2",
  litellm_params: { input_cost_per_token: 0.0000015 },
  model_info: {},
  revision: "r1",
};

describe("pricesInSourceCurrency", () => {
  it("shows a recorded price exactly as it was entered", () => {
    const shown = pricesInSourceCurrency(
      { input_cost_per_token: 0.000003 },
      halfRateSource.litellm_params,
      halfRateSource,
    );

    expect(shown).toEqual({ input_cost_per_token: 0.0000015 });
  });

  it("converts only the rates of an off-peak block and keeps its schedule, weekdays included", () => {
    const offPeak = {
      hours_utc: "00:00-06:00",
      weekday_timezone: "Europe/Budapest",
      windows: [{ hours_utc: "00:00-23:59", weekdays: [6, 7] }],
      input_cost_per_token: 0.000004,
    };

    expect(pricesInSourceCurrency({ off_peak_pricing: offPeak }, {}, halfRateSource)).toEqual({
      off_peak_pricing: { ...offPeak, input_cost_per_token: 0.000002 },
    });
  });

  it("converts the rates of each tier and keeps its token and result ranges", () => {
    const tiers = [{ range: [0, 128000], max_results_range: [0, 10], input_cost_per_token: 0.000004 }];

    expect(pricesInSourceCurrency({ tiered_pricing: tiers }, {}, halfRateSource)).toEqual({
      tiered_pricing: [{ range: [0, 128000], max_results_range: [0, 10], input_cost_per_token: 0.000002 }],
    });
  });

  it("converts search context sizes and clip rates and leaves other settings alone", () => {
    expect(
      pricesInSourceCurrency(
        {
          search_context_cost_per_query: { search_context_size_low: 0.02, note: 3 },
          output_cost_per_video_clip: { "5s": { "720p": 0.5 } },
          max_tokens: 4096,
        },
        {},
        halfRateSource,
      ),
    ).toEqual({
      search_context_cost_per_query: { search_context_size_low: 0.01, note: 3 },
      output_cost_per_video_clip: { "5s": { "720p": 0.25 } },
      max_tokens: 4096,
    });
  });

  it("leaves every value as it is for a deployment priced in USD", () => {
    const section = { input_cost_per_token: 0.000004, tiered_pricing: [] };

    expect(pricesInSourceCurrency(section, {}, null)).toBe(section);
  });

  it("leaves malformed price tables and non-numeric prices as they are and converts a single search price", () => {
    const malformed = {
      tiered_pricing: "per request",
      off_peak_pricing: 3,
      output_cost_per_video_clip: "flat",
      input_cost_per_token: "abc",
      search_context_cost_per_query: 0.02,
    };

    const shown = pricesInSourceCurrency(malformed, {}, halfRateSource);

    expect(shown).toEqual({ ...malformed, search_context_cost_per_query: 0.01 });
  });
});

describe("asRecord", () => {
  it.each([null, undefined, "text", 3, ["a"]])("reads %j as an empty section", (value) => {
    expect(asRecord(value)).toEqual({});
  });

  it("copies the fields of an object", () => {
    const section = { input_cost_per_token: 0.000001 };

    expect(asRecord(section)).toEqual(section);
    expect(asRecord(section)).not.toBe(section);
  });
});

describe("readPricingSource", () => {
  it.each([null, undefined, "text", 3])("reads no currency record from model info %j", (modelInfo) => {
    expect(readPricingSource(modelInfo)).toBeNull();
  });

  it("reads the currency record of a model info object", () => {
    expect(readPricingSource({ id: "m1", pricing_source: halfRateSource })).toEqual(halfRateSource);
  });
});

describe("isPositiveUsdRate", () => {
  it.each([null, undefined, "", "  ", "0", "-1", "abc", "Infinity"])("refuses %j as a USD rate", (rate) => {
    expect(isPositiveUsdRate(rate)).toBe(false);
  });

  it.each(["1.2", " 0.003 ", 1e-300, "1e300"])("accepts %j as a USD rate", (rate) => {
    expect(isPositiveUsdRate(rate)).toBe(true);
  });
});
