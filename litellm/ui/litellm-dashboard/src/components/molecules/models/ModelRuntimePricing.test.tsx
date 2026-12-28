import React from "react";
import { describe, it, expect } from "vitest";
import { render, screen, within } from "@testing-library/react";
import type { RuntimePricing } from "@/components/model_dashboard/types";
import {
  ModelRuntimePricing,
  formatRuntimePrice,
  headlineFirst,
  pricingCardModel,
  runtimePricingSummary,
} from "./ModelRuntimePricing";

const deploymentPriced: RuntimePricing = {
  billed_from: "deployment",
  cost_map_key: null,
  inherits_from: "openai/gpt-4o-mini",
  base_model: null,
  pricing_provider: null,
  request_dependent: false,
  provider_cost_beats_custom_price: false,
  custom_priced: true,
  prices: [
    { field: "cache_read_input_token_cost", value: 0.000000075, source: "cost_map" },
    { field: "input_cost_per_token", value: 0.001, source: "litellm_params" },
    { field: "output_cost_per_token", value: 0.002, source: "model_info" },
  ],
  ptu: null,
};

const ptuConfig = {
  ptu_count: 15,
  cost_per_ptu_per_hour: 2,
  ptu_effective_from: "2026-07-01T00:00:00Z",
  ptu_effective_to: null,
};

const costMapPriced: RuntimePricing = {
  ...deploymentPriced,
  billed_from: "cost_map",
  cost_map_key: "gpt-4o",
  custom_priced: false,
  inherits_from: null,
  base_model: "gpt-4o",
  prices: [{ field: "input_cost_per_token", value: 0.0000025, source: "cost_map" }],
};

const rowFor = (field: string) => screen.getByRole("row", { name: new RegExp(`^${field} `) });

describe("ModelRuntimePricing", () => {
  it("shows each price with the source that set it", () => {
    render(<ModelRuntimePricing pricing={deploymentPriced} />);
    expect(within(rowFor("input_cost_per_token")).getByText("$1000 / 1M tokens")).toBeInTheDocument();
    expect(within(rowFor("input_cost_per_token")).getByText("litellm_params")).toBeInTheDocument();
    expect(within(rowFor("output_cost_per_token")).getByText("$2000 / 1M tokens")).toBeInTheDocument();
    expect(within(rowFor("output_cost_per_token")).getByText("model_info")).toBeInTheDocument();
    expect(
      within(rowFor("cache_read_input_token_cost")).getByText("Cost map (openai/gpt-4o-mini)"),
    ).toBeInTheDocument();
  });

  it("names the cost map row and base_model that bill a model without its own prices", () => {
    render(<ModelRuntimePricing pricing={costMapPriced} />);
    expect(screen.getByText("Billed from the cost map row gpt-4o.")).toBeInTheDocument();
    expect(screen.getByText("base_model: gpt-4o")).toBeInTheDocument();
    expect(within(rowFor("input_cost_per_token")).getByText("Cost map (gpt-4o)")).toBeInTheDocument();
  });

  it("warns that the billing row can change per response when nothing pins it", () => {
    render(<ModelRuntimePricing pricing={{ ...costMapPriced, base_model: null, request_dependent: true }} />);
    expect(screen.getByText(/The row can change with the model, region, or service tier/)).toBeInTheDocument();
  });

  it("says a provider returned total is billed over the model's own prices only when the proxy reports it", () => {
    const notice = /that total is billed instead of these prices/;
    const { rerender } = render(<ModelRuntimePricing pricing={deploymentPriced} />);
    expect(screen.queryByText(notice)).not.toBeInTheDocument();
    rerender(<ModelRuntimePricing pricing={{ ...deploymentPriced, provider_cost_beats_custom_price: true }} />);
    expect(screen.getByText(notice)).toBeInTheDocument();
  });

  it("names the setting that bills these prices instead only on a model with its own prices", () => {
    const setting = /custom_pricing_overrides_provider_returned_cost/;
    const { rerender } = render(
      <ModelRuntimePricing pricing={{ ...costMapPriced, provider_cost_beats_custom_price: true }} />,
    );
    expect(screen.getByText(/that total is billed instead of these prices/)).toBeInTheDocument();
    expect(screen.queryByText(setting)).not.toBeInTheDocument();
    rerender(<ModelRuntimePricing pricing={{ ...deploymentPriced, provider_cost_beats_custom_price: true }} />);
    expect(screen.getByText(setting)).toBeInTheDocument();
    rerender(
      <ModelRuntimePricing
        pricing={{ ...costMapPriced, provider_cost_beats_custom_price: true, custom_priced: true }}
      />,
    );
    expect(screen.getByText(setting)).toBeInTheDocument();
  });

  it("says a model with no resolved price bills from the response or at $0", () => {
    render(
      <ModelRuntimePricing pricing={{ ...costMapPriced, billed_from: "unresolved", cost_map_key: null, prices: [] }} />,
    );
    expect(screen.getByText(/No price for this model can be resolved before a call/)).toBeInTheDocument();
  });
});

describe("formatRuntimePrice", () => {
  it("shows per-token rates per million without float noise and other prices as stored", () => {
    expect(formatRuntimePrice({ field: "input_cost_per_token", value: 0.00000015 })).toBe("$0.15 / 1M tokens");
    expect(formatRuntimePrice({ field: "cache_read_input_token_cost", value: 0.00000025 })).toBe("$0.25 / 1M tokens");
    expect(formatRuntimePrice({ field: "output_cost_per_reasoning_token", value: 0.000002 })).toBe("$2 / 1M tokens");
    expect(formatRuntimePrice({ field: "input_cost_per_character", value: 0.000001 })).toBe("$1 / 1M characters");
    expect(formatRuntimePrice({ field: "output_cost_per_second", value: 0.1 })).toBe("$0.1");
    expect(formatRuntimePrice({ field: "input_cost_per_image_above_128k_tokens", value: 0.002 })).toBe("$0.002");
    expect(formatRuntimePrice({ field: "computer_use_input_cost_per_1k_tokens", value: 0.003 })).toBe("$0.003");
    expect(formatRuntimePrice({ field: "tiered_pricing", value: [{ range: [0, 1] }] })).toBe('[{"range":[0,1]}]');
  });
});

const noRates = { input_cost: null, output_cost: null, input_cost_per_second: null, output_cost_per_second: null };

describe("runtimePricingSummary", () => {
  it("leaves out a rate the billing row does not carry", () => {
    expect(
      runtimePricingSummary({
        ...deploymentPriced,
        prices: [{ field: "input_cost_per_token", value: 0.001, source: "litellm_params" }],
      }),
    ).toEqual({ ...noRates, input_cost: "1000" });
  });

  it("carries the input per-second rate of a model billed per second of audio", () => {
    expect(
      runtimePricingSummary({
        ...deploymentPriced,
        prices: [{ field: "input_cost_per_second", value: 0.000075, source: "litellm_params" }],
      }),
    ).toMatchObject({ input_cost_per_second: 0.000075, output_cost_per_second: null });
  });
});

describe("pricingCardModel", () => {
  const tiers = [{ resolution: "1080p", cost: 0.4 }];
  const model = { input_cost: "2.5", output_cost: "10", output_cost_per_second_tiers: tiers };

  it("names the custom priced fields and keeps the per-resolution prices", () => {
    expect(pricingCardModel(deploymentPriced, model)).toMatchObject({
      input_cost: "1000",
      output_cost_per_second_tiers: tiers,
      model_info: { pricing_overrides: ["input_cost_per_token", "output_cost_per_token"] },
    });
  });

  it("reports no custom prices for a model billed from the cost map", () => {
    expect(pricingCardModel(costMapPriced, model).model_info?.pricing_overrides).toEqual([]);
  });

  it("keeps the mode that decides which per-second rate is billed", () => {
    const transcription = { ...model, model_info: { mode: "audio_transcription" } };
    expect(pricingCardModel(costMapPriced, transcription).model_info?.mode).toBe("audio_transcription");
  });

  it("shows no prices or source for a deployment billing a flat PTU cost", () => {
    const flat = { ...costMapPriced, ptu: { ...ptuConfig, bills_flat_cost: true } };
    expect(pricingCardModel(flat, model)).toEqual(noRates);
  });
});

describe("headlineFirst", () => {
  it("lists input rates, then output rates, then the rest by name", () => {
    const fields = [
      "cache_read_input_token_cost",
      "output_cost_per_token",
      "input_cost_per_token_above_272k_tokens",
      "input_cost_per_token",
    ];
    const prices = fields.map((field) => ({ field, value: 1, source: "cost_map" as const }));
    expect(headlineFirst(prices).map((price) => price.field)).toEqual([
      "input_cost_per_token",
      "input_cost_per_token_above_272k_tokens",
      "output_cost_per_token",
      "cache_read_input_token_cost",
    ]);
  });

  it("shows the PTU rate in place of per-token prices when the model bills a flat PTU cost", () => {
    const ptu = { ...ptuConfig, bills_flat_cost: true };
    render(<ModelRuntimePricing pricing={{ ...deploymentPriced, ptu }} />);
    expect(screen.getByText(/bills a flat hourly cost for its provisioned throughput/)).toBeInTheDocument();
    expect(within(rowFor("ptu_count")).getByText("15")).toBeInTheDocument();
    expect(within(rowFor("cost_per_ptu_per_hour")).getByText("$2 per PTU per hour")).toBeInTheDocument();
    expect(screen.queryByText("input_cost_per_token")).not.toBeInTheDocument();
  });

  it("keeps per-token prices beside PTU fields that do not bill", () => {
    const ptu = { ...ptuConfig, bills_flat_cost: false };
    render(<ModelRuntimePricing pricing={{ ...deploymentPriced, ptu }} />);
    expect(screen.getByText(/sets PTU fields, but they do not bill/)).toBeInTheDocument();
    expect(within(rowFor("ptu_count")).getByText("15")).toBeInTheDocument();
    expect(within(rowFor("input_cost_per_token")).getByText("$1000 / 1M tokens")).toBeInTheDocument();
  });

  it("drops the per-token summary for a model that bills a flat PTU cost", () => {
    const ptu = { ...ptuConfig, bills_flat_cost: true };
    expect(runtimePricingSummary({ ...deploymentPriced, ptu })).toEqual(noRates);
  });
});
