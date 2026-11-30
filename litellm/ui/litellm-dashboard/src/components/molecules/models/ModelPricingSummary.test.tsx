import React from "react";
import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import { ModelPricingSummary } from "./ModelPricingSummary";

const tokenPriced = { input_cost: "1.50", output_cost: "2.00" };

describe("ModelPricingSummary", () => {
  it("shows per-million-token rates for a token priced model", () => {
    render(<ModelPricingSummary model={tokenPriced} />);
    expect(screen.getByText("Input: $1.50/1M tokens")).toBeInTheDocument();
    expect(screen.getByText("Output: $2.00/1M tokens")).toBeInTheDocument();
  });

  it("hides $0.00 token rates and shows per-second tiers for a per-second priced model", () => {
    render(
      <ModelPricingSummary
        model={{
          input_cost: "0.00",
          output_cost: "0.00",
          output_cost_per_second: 0.1,
          output_cost_per_second_tiers: [
            { resolution: "1080p", cost: 0.12 },
            { resolution: "4k", cost: 0.3 },
          ],
        }}
      />,
    );
    expect(screen.getByText("Output: $0.10/s")).toBeInTheDocument();
    expect(screen.getByText("Output (1080p): $0.12/s")).toBeInTheDocument();
    expect(screen.getByText("Output (4k): $0.30/s")).toBeInTheDocument();
    expect(screen.queryByText(/1M tokens/)).not.toBeInTheDocument();
  });

  it("keeps a positive token rate next to the per-second rate", () => {
    render(
      <ModelPricingSummary
        model={{
          input_cost: "0.60",
          output_cost: "0.00",
          output_cost_per_second: 0.015,
        }}
      />,
    );
    expect(screen.getByText("Input: $0.60/1M tokens")).toBeInTheDocument();
    expect(screen.getByText("Output: $0.015/s")).toBeInTheDocument();
    expect(screen.queryByText("Output: $0.00/1M tokens")).not.toBeInTheDocument();
  });

  it("renders a dash when the model has no pricing at all", () => {
    render(<ModelPricingSummary model={{ input_cost: null, output_cost: null }} />);
    expect(screen.getByText("-")).toBeInTheDocument();
    expect(screen.queryByText(/\$/)).not.toBeInTheDocument();
  });

  it("names the fields a deployment prices itself", () => {
    render(
      <ModelPricingSummary
        model={{
          ...tokenPriced,
          model_info: { pricing_overrides: ["input_cost_per_token", "output_cost_per_token"] },
        }}
      />,
    );
    expect(screen.getByText("Custom pricing")).toBeInTheDocument();
    expect(
      screen.getByText("Overrides the model cost map for input_cost_per_token, output_cost_per_token"),
    ).toBeInTheDocument();
  });

  it("says the price follows the cost map when nothing is overridden", () => {
    render(<ModelPricingSummary model={{ ...tokenPriced, model_info: { pricing_overrides: [] } }} />);
    expect(screen.getByText("Follows the model cost map")).toBeInTheDocument();
    expect(screen.queryByText("Custom pricing")).not.toBeInTheDocument();
  });

  it("shows the prices and rate the admin entered next to the USD prices", () => {
    render(
      <ModelPricingSummary
        model={{
          input_cost: "2.16",
          output_cost: "10.80",
          model_info: {
            pricing_source: {
              currency: "EUR",
              usd_per_currency_unit: "1.2",
              litellm_params: { input_cost_per_token: 0.0000018, output_cost_per_token: 0.000009 },
              model_info: {},
              revision: "r1",
            },
          },
        }}
      />,
    );
    expect(screen.getByText("Input: $2.16/1M tokens")).toBeInTheDocument();
    expect(
      screen.getByText("Entered as EUR 1.80 / 1M input, 9.00 / 1M output, at 1.2 USD per EUR"),
    ).toBeInTheDocument();
  });

  it("names the entered currency and rate when no token price was entered in it", () => {
    render(
      <ModelPricingSummary
        model={{
          ...tokenPriced,
          model_info: {
            pricing_source: {
              currency: "HUF",
              usd_per_currency_unit: "0.0027",
              litellm_params: { input_cost_per_second: 1 },
              model_info: {},
              revision: "r1",
            },
          },
        }}
      />,
    );
    expect(screen.getByText("Entered in HUF, at 0.0027 USD per HUF")).toBeInTheDocument();
  });

  it("shows no entered currency for a deployment priced only in USD", () => {
    render(<ModelPricingSummary model={{ ...tokenPriced, model_info: { pricing_overrides: [] } }} />);
    expect(screen.queryByText(/Entered/)).not.toBeInTheDocument();
  });

  it("says nothing about the source when the proxy did not report it", () => {
    render(<ModelPricingSummary model={{ ...tokenPriced, model_info: {} }} />);
    expect(screen.queryByText(/cost map/)).not.toBeInTheDocument();
    expect(screen.queryByText("Custom pricing")).not.toBeInTheDocument();
  });
});
