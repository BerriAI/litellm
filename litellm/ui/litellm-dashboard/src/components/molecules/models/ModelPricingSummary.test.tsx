import React from "react";
import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import { ModelPricingSummary } from "./ModelPricingSummary";

const tokenPriced = { input_cost: "1.50", output_cost: "2.00" };

describe("ModelPricingSummary", () => {
  it("includes cache rates per million, including an explicit zero", () => {
    render(
      <ModelPricingSummary
        model={{
          ...tokenPriced,
          model_info: { cache_read_input_token_cost: 0, cache_creation_input_token_cost: 0.000000125 },
        }}
      />,
    );
    expect(screen.getByText("Cache read: $0/1M tokens")).toBeInTheDocument();
    expect(screen.getByText("Cache write: $0.125/1M tokens")).toBeInTheDocument();
  });

  it("shows video input tiers even without a flat output rate", () => {
    render(
      <ModelPricingSummary
        model={{
          input_cost: "0.00",
          output_cost: "0.00",
          output_cost_per_second_tiers: [{ resolution: "720p_with_video_input", cost: 0.04 }],
        }}
      />,
    );
    expect(screen.getByText("Output (720p with video input): $0.04/s")).toBeInTheDocument();
    expect(screen.queryByText(/1M tokens/)).not.toBeInTheDocument();
  });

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

  it("shows the input per-second rate for a model priced only per second of input", () => {
    render(<ModelPricingSummary model={{ input_cost: null, output_cost: null, input_cost_per_second: 0.000075 }} />);
    expect(screen.getByText("Input: $0.000075/s")).toBeInTheDocument();
    expect(screen.queryByText("-")).not.toBeInTheDocument();
  });

  it("shows only the output per-second rate of a transcription model, the one it is billed", () => {
    const pricedBothWays = {
      input_cost: null,
      output_cost: null,
      input_cost_per_second: 0.0001,
      output_cost_per_second: 0.0002,
    };
    const { rerender } = render(
      <ModelPricingSummary model={{ ...pricedBothWays, model_info: { mode: "audio_transcription" } }} />,
    );
    expect(screen.getByText("Output: $0.0002/s")).toBeInTheDocument();
    expect(screen.queryByText("Input: $0.0001/s")).not.toBeInTheDocument();

    rerender(<ModelPricingSummary model={{ ...pricedBothWays, model_info: { mode: "realtime" } }} />);
    expect(screen.getByText("Input: $0.0001/s")).toBeInTheDocument();
    expect(screen.getByText("Output: $0.0002/s")).toBeInTheDocument();
  });

  it("shows one input price for a model with both a token price and an input per-second rate", () => {
    render(<ModelPricingSummary model={{ input_cost: "2.50", output_cost: "10.00", input_cost_per_second: 0.0001 }} />);
    expect(screen.getByText("Input: $2.50/1M tokens")).toBeInTheDocument();
    expect(screen.queryByText("Input: $0.0001/s")).not.toBeInTheDocument();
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

  it("says nothing about the source when the proxy did not report it", () => {
    render(<ModelPricingSummary model={{ ...tokenPriced, model_info: {} }} />);
    expect(screen.queryByText(/cost map/)).not.toBeInTheDocument();
    expect(screen.queryByText("Custom pricing")).not.toBeInTheDocument();
  });
});
